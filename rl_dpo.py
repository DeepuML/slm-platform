"""RLAIF step 2: DPO on the 125M SFT model using rl/pairs_train.jsonl (plain PyTorch, no TRL).

  modal run rl_dpo.py::train                       # ~2-3 min on an A10G
  modal run rl_dpo.py::train --beta 0.1 --epochs 3 --lr 5e-7

Loss: -log sigmoid(beta * ((pi_c - ref_c) - (pi_r - ref_r))), log-probs summed over answer tokens only.
Reference log-probs are precomputed once (frozen SFT model), so training holds a single model in memory.
Reports held-out reward accuracy (implicit reward of chosen > rejected) on pairs_test.jsonl before/after.
"""

from __future__ import annotations

import modal

import config

app = modal.App("slm-rl-dpo")
volume = modal.Volume.from_name(config.VOLUME_NAME, create_if_missing=True)
VOLUMES = {config.DATA_ROOT: volume}
RL = f"{config.DATA_ROOT}/rl"
TOK_PATH = f"{config.DATA_ROOT}/tokenizer_sredhat/tokenizer.json"
POLICY = f"{config.CKPT_DIR}/sft/run1/best"
OUT = f"{config.CKPT_DIR}/rl/dpo"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.5.1", "transformers==4.46.3", "numpy==1.26.4", "safetensors", "tokenizers")
    .add_local_python_source("config")
)


@app.function(image=image, volumes=VOLUMES, gpu="A10G", timeout=60 * 40)
def run_dpo(beta: float = 0.1, lr: float = 5e-7, epochs: int = 3, micro_bs: int = 4, accum: int = 4,
            tag: str = "run1", seed: int = 1337, max_len: int = 1024, alpha: float = 0.0, data: str = "v1",
            base: str = POLICY) -> dict:
    import copy
    import json
    import random
    import time

    import torch
    import torch.nn.functional as F
    from transformers import LlamaForCausalLM, PreTrainedTokenizerFast

    volume.reload()
    t0 = time.time()
    random.seed(seed)
    torch.manual_seed(seed)
    tok = PreTrainedTokenizerFast(tokenizer_file=TOK_PATH, bos_token="<|bos|>", eos_token="<|eos|>",
                                  pad_token="<|pad|>", unk_token="<|unk|>")
    rd = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    train = rd(f"{RL}/pairs_train.jsonl" if data == "v1" else f"{RL}/{data}/pairs_train.jsonl")
    test = rd(f"{RL}/pairs_test.jsonl")          # always the same 50 held-out v1 pairs

    def enc(prompt, ans, finished=True):
        p = tok(prompt, add_special_tokens=False).input_ids
        a = tok(ans, add_special_tokens=False).input_ids + ([1] if finished else [])
        a = a[: max(8, max_len - len(p))]
        p = p[: max_len - len(a)]
        return p + a, len(p)

    def build(rows):
        out = []
        for r in rows:
            c, pc = enc(r["prompt"], r["chosen"], True)
            j, pj = enc(r["prompt"], r["rejected"], r.get("rejected_finished", True))
            out.append((c, pc, j, pj))
        return out

    Dtr, Dte = build(train), build(test)

    def batch_logp(model, seqs):
        """seqs: list of (ids, prompt_len) -> summed answer-token log-prob per sequence."""
        L = max(len(s) for s, _ in seqs)
        x = torch.full((len(seqs), L), 2, dtype=torch.long)
        m = torch.zeros((len(seqs), L), dtype=torch.bool)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for i, (s, p) in enumerate(seqs):
            x[i, :len(s)] = torch.tensor(s)
            att[i, :len(s)] = 1
            m[i, p:len(s)] = True
        x, m, att = x.cuda(), m.cuda(), att.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(input_ids=x, attention_mask=att).logits
        lp = torch.log_softmax(lg[:, :-1].float(), -1).gather(-1, x[:, 1:, None]).squeeze(-1)
        return (lp * m[:, 1:]).sum(1)

    model = LlamaForCausalLM.from_pretrained(base, torch_dtype=torch.float32).cuda()
    model.config.use_cache = False

    @torch.no_grad()
    def ref_logps(D):
        model.eval()
        out = []
        for i in range(0, len(D), 8):
            ch = D[i:i + 8]
            c = batch_logp(model, [(a, b) for a, b, _, _ in ch]).tolist()
            j = batch_logp(model, [(a, b) for _, _, a, b in ch]).tolist()
            out += list(zip(c, j))
        return out

    Rtr, Rte = ref_logps(Dtr), ref_logps(Dte)

    @torch.no_grad()
    def evaluate():
        model.eval()
        acc, marg, n = 0, 0.0, len(Dte)
        for i in range(0, n, 8):
            ch = Dte[i:i + 8]
            c = batch_logp(model, [(a, b) for a, b, _, _ in ch])
            j = batch_logp(model, [(a, b) for _, _, a, b in ch])
            for k in range(len(ch)):
                r = beta * ((c[k] - Rte[i + k][0]) - (j[k] - Rte[i + k][1])).item()
                acc += r > 1e-9
                marg += r
        return {"reward_acc": round(acc / n, 3), "reward_margin": round(marg / n, 4)}

    before = evaluate()
    print("before", before, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0, betas=(0.9, 0.95))
    eff = micro_bs * accum
    total = (len(Dtr) // eff) * epochs
    warm = max(1, int(0.1 * total))
    step, log = 0, []
    for ep in range(epochs):
        idx = list(range(len(Dtr)))
        random.shuffle(idx)
        model.train()
        for s in range(0, len(idx) - eff + 1, eff):
            lr_now = lr * min(1.0, (step + 1) / warm) * (0.5 * (1 + __import__("math").cos(3.14159 * step / total)) * 0.9 + 0.1)
            for g in opt.param_groups:
                g["lr"] = lr_now
            tl, ta, tm = 0.0, 0.0, 0.0
            for a in range(accum):
                mb = idx[s + a * micro_bs: s + (a + 1) * micro_bs]
                c = batch_logp(model, [(Dtr[i][0], Dtr[i][1]) for i in mb])
                j = batch_logp(model, [(Dtr[i][2], Dtr[i][3]) for i in mb])
                rc = torch.tensor([Rtr[i][0] for i in mb]).cuda()
                rj = torch.tensor([Rtr[i][1] for i in mb]).cuda()
                z = beta * ((c - rc) - (j - rj))
                loss = -F.logsigmoid(z).mean()
                if alpha > 0:      # RPO: length-normalised NLL on the chosen answer keeps it likely (limits drift)
                    nt = torch.tensor([len(Dtr[i][0]) - Dtr[i][1] for i in mb], dtype=torch.float32).cuda()
                    loss = loss + alpha * (-(c / nt)).mean()
                (loss / accum).backward()
                tl += loss.item() / accum
                ta += (z > 0).float().mean().item() / accum
                tm += z.mean().item() / accum
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            log.append({"step": step, "loss": round(tl, 4), "acc": round(ta, 3), "margin": round(tm, 4)})
            if step % 5 == 0 or step == total:
                print(log[-1], flush=True)
        print(f"epoch {ep + 1}: {evaluate()}", flush=True)
    after = evaluate()
    import os
    d = f"{OUT}/{tag}"
    os.makedirs(d, exist_ok=True)
    model.config.use_cache = True
    model.save_pretrained(d, safe_serialization=True)
    res = {"tag": tag, "alpha": alpha, "data": data, "beta": beta, "lr": lr, "epochs": epochs, "n_train": len(Dtr), "n_test": len(Dte),
           "before": before, "after": after, "seconds": round(time.time() - t0), "out": d}
    json.dump({"summary": res, "log": log}, open(f"{d}/dpo_log.json", "w"))
    volume.commit()
    return res


@app.local_entrypoint()
def train(beta: float = 0.1, lr: float = 5e-7, epochs: int = 3, tag: str = "run1", alpha: float = 0.0,
          data: str = "v1", base: str = POLICY):
    import json
    print(json.dumps(run_dpo.remote(beta=beta, lr=lr, epochs=epochs, tag=tag, alpha=alpha, data=data, base=base), indent=1))

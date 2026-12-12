"""RLAIF step 4: reward model (SFT backbone + scalar head), Bradley-Terry loss on the preference pairs.

  modal run rl_rm.py::train --data v1            # ~2 min
  modal run rl_rm.py::train --data v1+v2 --tag rm2

Held-out accuracy is on the same 50 v1 test pairs as DPO. Saves rm.pt (+ mu/sd of scores for reward normalisation).
"""
from __future__ import annotations

import modal

import config

app = modal.App("slm-rl-rm")
volume = modal.Volume.from_name(config.VOLUME_NAME, create_if_missing=True)
RL = f"{config.DATA_ROOT}/rl"
TOK_PATH = f"{config.DATA_ROOT}/tokenizer_sredhat/tokenizer.json"
SFT_CKPT = f"{config.CKPT_DIR}/sft/run1/best"
OUT = f"{config.CKPT_DIR}/rl/rm"
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.5.1", "transformers==4.46.3", "numpy==1.26.4", "safetensors", "tokenizers")
         .add_local_python_source("config", "rl_common"))


@app.function(image=image, volumes={config.DATA_ROOT: volume}, gpu="A10G", timeout=60 * 40)
def run_rm(data: str = "v1", tag: str = "rm1", lr: float = 1e-5, epochs: int = 2, bs: int = 8, seed: int = 1337) -> dict:
    import json, os, random, time
    import torch, torch.nn.functional as F
    from transformers import LlamaForCausalLM, PreTrainedTokenizerFast
    import rl_common as C

    volume.reload()
    t0 = time.time()
    random.seed(seed); torch.manual_seed(seed)
    tok = PreTrainedTokenizerFast(tokenizer_file=TOK_PATH, bos_token="<|bos|>", eos_token="<|eos|>",
                                  pad_token="<|pad|>", unk_token="<|unk|>")
    rd = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    train = []
    for d in data.split("+"):
        train += rd(f"{RL}/pairs_train.jsonl" if d == "v1" else f"{RL}/{d}/pairs_train.jsonl")
    test = rd(f"{RL}/pairs_test.jsonl")
    mk = lambda rows: [(C.encode(tok, r["prompt"], r["chosen"])[0],
                        C.encode(tok, r["prompt"], r["rejected"], r.get("rejected_finished", True))[0]) for r in rows]
    Dtr, Dte = mk(train), mk(test)
    bb = LlamaForCausalLM.from_pretrained(SFT_CKPT, torch_dtype=torch.float32).model
    rm = C.RewardModel(bb, bb.config.hidden_size).cuda()
    opt = torch.optim.AdamW(rm.parameters(), lr=lr, weight_decay=0.01)
    total = (len(Dtr) // bs) * epochs
    step = 0

    def score(seqs):
        x, att = C.pad_batch(seqs)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return rm(x.cuda(), att.cuda()).float()

    @torch.no_grad()
    def evaluate(D):
        rm.eval(); acc = 0; mg = 0.0
        for i in range(0, len(D), 16):
            ch = D[i:i + 16]
            c, j = score([a for a, _ in ch]), score([b for _, b in ch])
            acc += (c > j).sum().item(); mg += (c - j).sum().item()
        return {"acc": round(acc / len(D), 3), "margin": round(mg / len(D), 3)}

    print("before", evaluate(Dte), flush=True)
    for ep in range(epochs):
        idx = list(range(len(Dtr))); random.shuffle(idx); rm.train()
        for s in range(0, len(idx) - bs + 1, bs):
            for g in opt.param_groups:
                g["lr"] = lr * min(1.0, (step + 1) / 10) * (1 - 0.9 * step / max(1, total))
            mb = [Dtr[i] for i in idx[s:s + bs]]
            c, j = score([a for a, _ in mb]), score([b for _, b in mb])
            loss = -F.logsigmoid(c - j).mean() + 0.01 * (c.pow(2) + j.pow(2)).mean()
            loss.backward(); torch.nn.utils.clip_grad_norm_(rm.parameters(), 1.0)
            opt.step(); opt.zero_grad(set_to_none=True); step += 1
            if step % 20 == 0:
                print({"step": step, "loss": round(loss.item(), 4)}, flush=True)
        print(f"epoch {ep + 1}: test {evaluate(Dte)}", flush=True)
    tr_eval = evaluate(Dtr[:200])
    # score statistics for normalisation (over all chosen+rejected in train)
    with torch.no_grad():
        rm.eval(); allsc = []
        for i in range(0, len(Dtr), 16):
            ch = Dtr[i:i + 16]
            allsc += score([a for a, _ in ch]).tolist() + score([b for _, b in ch]).tolist()
    mu = sum(allsc) / len(allsc); sd = (sum((x - mu) ** 2 for x in allsc) / len(allsc)) ** 0.5
    d = f"{OUT}/{tag}"; os.makedirs(d, exist_ok=True)
    torch.save({"state": rm.state_dict(), "mu": mu, "sd": sd}, f"{d}/rm.pt")
    res = {"tag": tag, "data": data, "n_train": len(Dtr), "test": evaluate(Dte), "train_acc_200": tr_eval,
           "mu": round(mu, 3), "sd": round(sd, 3), "seconds": round(time.time() - t0)}
    json.dump(res, open(f"{d}/rm_log.json", "w")); volume.commit()
    return res


@app.local_entrypoint()
def train(data: str = "v1", tag: str = "rm1", lr: float = 1e-5, epochs: int = 2):
    print(json.dumps(run_rm.remote(data=data, tag=tag, lr=lr, epochs=epochs), indent=1)) if (json := __import__("json")) else None

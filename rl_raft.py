"""RAFT / rejection-sampling fine-tuning: SFT on the best-of-N sample per prompt, ranked by the reward model + programmatic reward.

  modal run rl_raft.py::train --rm-tag rm2 --data v2 --tag raft1
Candidates come from rl/<data>/candidates.jsonl (sampled on-policy from the SFT model). Loss on answer tokens only.
"""
from __future__ import annotations

import modal

import config

app = modal.App("slm-rl-raft")
volume = modal.Volume.from_name(config.VOLUME_NAME, create_if_missing=True)
RL = f"{config.DATA_ROOT}/rl"
TOK_PATH = f"{config.DATA_ROOT}/tokenizer_sredhat/tokenizer.json"
SFT_CKPT = f"{config.CKPT_DIR}/sft/run1/best"
OUT = f"{config.CKPT_DIR}/rl/raft"
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.5.1", "transformers==4.46.3", "numpy==1.26.4", "safetensors", "tokenizers")
         .add_local_python_source("config", "rl_common"))


@app.function(image=image, volumes={config.DATA_ROOT: volume}, gpu="A10G", timeout=60 * 40)
def run_raft(rm_tag: str = "rm2", data: str = "v2", lr: float = 5e-6, epochs: int = 2, bs: int = 16, prog_w: float = 0.5,
             tag: str = "raft1", seed: int = 1337, top_frac: float = 1.0) -> dict:
    import json, os, random, time
    import torch
    from transformers import LlamaForCausalLM, PreTrainedTokenizerFast
    import rl_common as C

    volume.reload()
    t0 = time.time(); random.seed(seed); torch.manual_seed(seed)
    tok = PreTrainedTokenizerFast(tokenizer_file=TOK_PATH, bos_token="<|bos|>", eos_token="<|eos|>",
                                  pad_token="<|pad|>", unk_token="<|unk|>")
    rows = [json.loads(l) for l in open(f"{RL}/{data}/candidates.jsonl", encoding="utf-8") if l.strip()]
    rm, mu, sd = C.load_rm(f"{config.CKPT_DIR}/rl/rm/{rm_tag}", SFT_CKPT)
    rm = rm.cuda().eval()
    picks = []
    with torch.no_grad():
        for r in rows:
            cs = [c for c in r["cands"] if c["finished"] and c["text"].strip()]
            if not cs:
                continue
            seqs = [C.encode(tok, r["prompt"], c["text"])[0] for c in cs]
            x, att = C.pad_batch(seqs)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                sc = ((rm(x.cuda(), att.cuda()).float() - mu) / sd).tolist()
            sc = [s + prog_w * C.prog_reward(r["task"], r["passage"], c["text"]) / 3.0 for s, c in zip(sc, cs)]
            b = max(range(len(cs)), key=lambda i: sc[i])
            picks.append((sc[b], C.encode(tok, r["prompt"], cs[b]["text"])))
    picks.sort(key=lambda p: -p[0])
    picks = picks[: int(len(picks) * top_frac)]
    data_ = [p[1] for p in picks]
    del rm; torch.cuda.empty_cache()
    print(f"RAFT examples={len(data_)} (from {len(rows)} prompts)", flush=True)

    model = LlamaForCausalLM.from_pretrained(SFT_CKPT, torch_dtype=torch.float32).cuda()
    model.config.use_cache = False
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    total = (len(data_) // bs) * epochs; step = 0
    for ep in range(epochs):
        idx = list(range(len(data_))); random.shuffle(idx); model.train()
        for s in range(0, len(idx) - bs + 1, bs):
            mb = [data_[i] for i in idx[s:s + bs]]
            x, att = C.pad_batch([a for a, _ in mb])
            y = x.clone(); y[att == 0] = -100
            for i, (_, p) in enumerate(mb):
                y[i, :p] = -100
            for g in opt.param_groups:
                g["lr"] = lr * min(1.0, (step + 1) / 10) * (1 - 0.9 * step / max(1, total))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(input_ids=x.cuda(), attention_mask=att.cuda()).logits
            loss = torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, lg.size(-1)).float(), y[:, 1:].reshape(-1).cuda(),
                                                     ignore_index=-100)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); opt.zero_grad(set_to_none=True); step += 1
            if step % 20 == 0:
                print({"step": step, "loss": round(loss.item(), 4)}, flush=True)
    d = f"{OUT}/{tag}"; os.makedirs(d, exist_ok=True)
    model.config.use_cache = True; model.save_pretrained(d, safe_serialization=True)
    res = {"tag": tag, "n_examples": len(data_), "lr": lr, "epochs": epochs, "seconds": round(time.time() - t0), "out": d}
    json.dump(res, open(f"{d}/raft_log.json", "w")); volume.commit()
    return res


@app.local_entrypoint()
def train(rm_tag: str = "rm2", data: str = "v2", lr: float = 5e-6, epochs: int = 2, tag: str = "raft1", top_frac: float = 1.0):
    import json
    print(json.dumps(run_raft.remote(rm_tag=rm_tag, data=data, lr=lr, epochs=epochs, tag=tag, top_frac=top_frac), indent=1))

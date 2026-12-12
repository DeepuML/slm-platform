"""Phase 2: full fine-tuning of the 125M base on the tokenized Q&A set (single GPU, loss on answers only).

  modal run sft_train.py::bench                  # 50-step benchmark -> steps/s, memory (for Gate 2)
  modal run sft_train.py::train                  # full run, best checkpoint by val loss
  modal run sft_train.py::train --base /data/checkpoints/continued_epoch11

Reads /data/sft_free/tokenized/{train,val,eval}_{x,y}.npy produced by sft_free.py::tokenize.
Y already has -100 on prompt/padding tokens; padding id is 2.
"""

from __future__ import annotations

import modal

import config

app = modal.App("slm-sft-train")
volume = modal.Volume.from_name(config.VOLUME_NAME, create_if_missing=True)
VOLUMES = {config.DATA_ROOT: volume}
TOK_DIR = f"{config.DATA_ROOT}/sft_free/tokenized"
OUT_ROOT = f"{config.CKPT_DIR}/sft"
DEFAULT_BASE = f"{config.CKPT_DIR}/continued_epoch11"
GPU = "A10G"
GPU_USD_PER_HR = 1.10

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.5.1", "transformers==4.46.3", "numpy==1.26.4", "safetensors")
    .add_local_python_source("config")
)


@app.function(image=image, volumes=VOLUMES, gpu=GPU, timeout=60 * 60 * 3)
def run_sft(base: str = DEFAULT_BASE, tag: str = "run1", epochs: int = 3, lr: float = 2e-5,
            micro_bs: int = 16, accum: int = 2, warmup_frac: float = 0.04, wd: float = 0.01,
            max_steps: int = 0, seed: int = 1337) -> dict:
    import json
    import math
    import os
    import time

    import numpy as np
    import torch
    from transformers import LlamaForCausalLM

    volume.reload()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device("cuda")
    PAD = 2
    Xtr, Ytr = np.load(f"{TOK_DIR}/train_x.npy"), np.load(f"{TOK_DIR}/train_y.npy")
    Xva, Yva = np.load(f"{TOK_DIR}/val_x.npy"), np.load(f"{TOK_DIR}/val_y.npy")
    n = len(Xtr)
    bs = micro_bs * accum
    steps_per_epoch = n // bs
    total = steps_per_epoch * epochs
    if max_steps:
        total = min(total, max_steps)
    warm = max(1, int(total * warmup_frac))
    print(f"train={n} val={len(Xva)} eff_batch={bs} steps/epoch={steps_per_epoch} total_steps={total}")

    model = LlamaForCausalLM.from_pretrained(base, torch_dtype=torch.float32).to(dev)
    decay = [p for p in model.parameters() if p.dim() >= 2]
    nodecay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": wd}, {"params": nodecay, "weight_decay": 0.0}],
                            lr=lr, betas=(0.9, 0.95), fused=True)

    def batch(X, Y, idx):
        x, y = X[idx].astype(np.int64), Y[idx].astype(np.int64)
        L = int((x != PAD).sum(1).max())                     # trim padding to the longest in batch
        x, y = torch.from_numpy(x[:, :L]).to(dev), torch.from_numpy(y[:, :L]).to(dev)
        return x, y, (x != PAD).long()

    @torch.no_grad()
    def evaluate(X, Y):
        model.eval()
        tot, cnt = 0.0, 0
        for s in range(0, len(X), 64):
            idx = np.arange(s, min(s + 64, len(X)))
            x, y, m = batch(X, Y, idx)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=x, attention_mask=m).logits
            loss = torch.nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, logits.size(-1)).float(), y[:, 1:].reshape(-1),
                ignore_index=-100, reduction="sum")
            tot += loss.item()
            cnt += int((y[:, 1:] != -100).sum())
        model.train()
        return tot / cnt

    v0 = evaluate(Xva, Yva)
    print(f"BASELINE val answer-loss={v0:.4f} ppl={math.exp(v0):.2f}")
    out_dir = f"{OUT_ROOT}/{tag}"
    os.makedirs(out_dir, exist_ok=True)
    hist = [{"step": 0, "val_loss": v0}]
    best, step, t0 = v0, 0, time.time()
    model.train()
    for ep in range(epochs):
        order = rng.permutation(n)
        for b in range(steps_per_epoch):
            if step >= total:
                break
            lr_now = lr * (step + 1) / warm if step < warm else \
                lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm))))
            for g in opt.param_groups:
                g["lr"] = lr_now
            idx_all = order[b * bs:(b + 1) * bs]
            lsum = 0.0
            ntok = sum(int((Ytr[i][1:] != -100).sum()) for i in idx_all)   # normalise by answer tokens
            for a in range(accum):
                x, y, m = batch(Xtr, Ytr, idx_all[a * micro_bs:(a + 1) * micro_bs])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(input_ids=x, attention_mask=m).logits
                loss = torch.nn.functional.cross_entropy(
                    logits[:, :-1].reshape(-1, logits.size(-1)).float(), y[:, 1:].reshape(-1),
                    ignore_index=-100, reduction="sum") / ntok
                loss.backward()
                lsum += loss.item()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 20 == 0:
                print(json.dumps({"step": step, "epoch": ep, "loss": round(lsum, 4), "lr": lr_now,
                                  "grad_norm": round(float(gn), 3),
                                  "steps_per_s": round(step / (time.time() - t0), 3)}), flush=True)
        if step >= total and max_steps:
            break
        v = evaluate(Xva, Yva)
        hist.append({"step": step, "epoch": ep + 1, "val_loss": v})
        print(f"EVAL epoch={ep + 1} step={step} val answer-loss={v:.4f} ppl={math.exp(v):.2f}", flush=True)
        if v < best:                                   # keep the best checkpoint, never overwrite it with worse
            best = v
            model.save_pretrained(f"{out_dir}/best", safe_serialization=True)
            print("saved best", flush=True)
            volume.commit()
    secs = time.time() - t0
    mem = torch.cuda.max_memory_allocated() / 2 ** 30
    st = {"tag": tag, "base": base, "steps": step, "seconds": round(secs), "steps_per_s": round(step / secs, 3),
          "peak_mem_gb": round(mem, 1), "baseline_val_loss": v0, "best_val_loss": best,
          "est_usd": round(secs / 3600 * GPU_USD_PER_HR, 3), "history": hist,
          "train_examples": n, "epochs": epochs, "lr": lr, "eff_batch": bs}
    with open(f"{out_dir}/summary.json", "w") as fh:
        json.dump(st, fh, indent=2)
    volume.commit()
    print("SUMMARY", json.dumps({k: v for k, v in st.items() if k != "history"}))
    return st


@app.local_entrypoint()
def bench(base: str = DEFAULT_BASE):
    run_sft.remote(base=base, tag="bench", max_steps=50)


@app.local_entrypoint()
def train(base: str = DEFAULT_BASE, tag: str = "run1", epochs: int = 3, lr: float = 2e-5):
    run_sft.remote(base=base, tag=tag, epochs=epochs, lr=lr)

"""Phase 5: continue pretraining the HF checkpoint for N epochs over the packed token windows.

Launched by torchrun from modal_app.py. Env: MAX_STEPS (0 = full epoch), RUN_TAG.
"""

from __future__ import annotations

import glob
import json
import math
import os
import shutil
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import LlamaForCausalLM

import config

T, C = config.TRAIN, config.CONT
SEQ = config.SEQ_LEN
MODEL_DIR = os.environ.get("MODEL_DIR", "/root/hf_model")
MAX_STEPS = int(os.environ.get("MAX_STEPS", "0"))
RUN_TAG = os.environ.get("RUN_TAG", "full")
CKPT = f"{config.CKPT_DIR}/ckpt_{RUN_TAG}.pt"
METRICS = f"{config.CKPT_DIR}/metrics_{RUN_TAG}.jsonl"


class Windows:
    """Random access over all uint16 shard files as one array of 1024-token windows."""

    def __init__(self, folder: str):
        self.files = sorted(glob.glob(f"{folder}/*.bin"))
        self.maps = [np.memmap(f, dtype=np.uint16, mode="r").reshape(-1, SEQ) for f in self.files]
        self.cum = np.cumsum([0] + [len(m) for m in self.maps])
        self.n = int(self.cum[-1])

    def get(self, idxs: np.ndarray) -> torch.Tensor:
        out = np.empty((len(idxs), SEQ), dtype=np.int64)
        for k, i in enumerate(idxs):
            f = int(np.searchsorted(self.cum, i, side="right") - 1)
            out[k] = self.maps[f][i - self.cum[f]]
        return torch.from_numpy(out)


def lr_at(step: int, total: int) -> float:
    if step < C.warmup_steps:
        return C.lr * (step + 1) / C.warmup_steps
    prog = (step - C.warmup_steps) / max(1, total - C.warmup_steps)
    return C.min_lr + 0.5 * (C.lr - C.min_lr) * (1 + math.cos(math.pi * min(1.0, prog)))


@torch.no_grad()
def evaluate(model, val: Windows, rank: int, world: int, dev) -> float:
    model.eval()
    idxs = np.arange(rank, val.n, world)
    tot = torch.zeros(2, device=dev, dtype=torch.float64)
    for s in range(0, len(idxs), T.micro_batch_size):
        x = val.get(idxs[s:s + T.micro_batch_size]).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=x, labels=x).loss
        n = x.shape[0] * (SEQ - 1)
        tot += torch.tensor([loss.item() * n, n], device=dev, dtype=torch.float64)
    dist.all_reduce(tot)
    model.train()
    return (tot[0] / tot[1]).item()


def main():
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    torch.manual_seed(T.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    tok_root = os.environ.get("TOKENS_ROOT", config.TOKENS_DIR)
    train, val = Windows(f"{tok_root}/train"), Windows(f"{tok_root}/val")
    seqs_per_step = T.global_batch_tokens // SEQ                 # 512
    per_rank = seqs_per_step // world
    accum = per_rank // T.micro_batch_size
    assert accum * T.micro_batch_size * world == seqs_per_step, "batch does not divide evenly"
    steps_per_epoch = train.n // seqs_per_step
    total = steps_per_epoch * C.epochs
    if MAX_STEPS:
        total = min(total, MAX_STEPS)
    rng = np.random.default_rng(T.seed)
    order = np.concatenate([rng.permutation(train.n)[: steps_per_epoch * seqs_per_step]
                            for _ in range(C.epochs)])

    model = LlamaForCausalLM.from_pretrained(MODEL_DIR, torch_dtype=torch.float32,
                                             attn_implementation="sdpa").to(dev)
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": T.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=C.lr, betas=(T.beta1, T.beta2), fused=True)

    start = 0
    if os.path.exists(CKPT):
        ck = torch.load(CKPT, map_location=dev)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start = ck["step"]
        if rank == 0:
            print(f"RESUMED from step {start}", flush=True)
    ddp = DDP(model, device_ids=[local])

    if rank == 0:
        os.makedirs(config.CKPT_DIR, exist_ok=True)
        print(f"world={world} accum={accum} windows={train.n:,} steps/epoch={steps_per_epoch} "
              f"total_steps={total} tokens/step={T.global_batch_tokens:,}", flush=True)
    if start == 0:
        v0 = evaluate(ddp, val, rank, world, dev)
        if rank == 0:
            print(f"BASELINE val_loss={v0:.4f} ppl={math.exp(v0):.2f}", flush=True)
            with open(METRICS, "a") as fh:
                fh.write(json.dumps({"step": 0, "val_loss": v0}) + "\n")

    ddp.train()
    t0, tok_since = time.time(), 0
    for step in range(start, total):
        lr = lr_at(step, total)
        for g in opt.param_groups:
            g["lr"] = lr
        base = step * seqs_per_step + rank * per_rank
        loss_acc = torch.zeros((), device=dev)
        for a in range(accum):
            lo = base + a * T.micro_batch_size
            x = train.get(order[lo:lo + T.micro_batch_size]).to(dev, non_blocking=True)
            if a < accum - 1:
                with ddp.no_sync():
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss = ddp(input_ids=x, labels=x).loss / accum
                    loss.backward()
            else:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = ddp(input_ids=x, labels=x).loss / accum
                loss.backward()
            loss_acc += loss.detach()
        gn = torch.nn.utils.clip_grad_norm_(ddp.parameters(), T.grad_clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        tok_since += T.global_batch_tokens
        s1 = step + 1

        if s1 % T.log_every_steps == 0 or s1 == total:
            dist.all_reduce(loss_acc, op=dist.ReduceOp.AVG)
            if rank == 0:
                dt = time.time() - t0
                rec = {"step": s1, "loss": loss_acc.item(), "lr": lr, "grad_norm": float(gn),
                       "tok_per_s": tok_since / dt, "tokens_seen": s1 * T.global_batch_tokens}
                print(json.dumps(rec), flush=True)
                with open(METRICS, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                t0, tok_since = time.time(), 0
        if s1 % T.eval_every_steps == 0 and s1 != total:
            v = evaluate(ddp, val, rank, world, dev)
            if rank == 0:
                print(f"EVAL step={s1} val_loss={v:.4f} ppl={math.exp(v):.2f}", flush=True)
                with open(METRICS, "a") as fh:
                    fh.write(json.dumps({"step": s1, "val_loss": v}) + "\n")
        if s1 % T.ckpt_every_steps == 0 and s1 != total and rank == 0:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": s1}, CKPT + ".tmp")
            os.replace(CKPT + ".tmp", CKPT)
            print(f"checkpoint saved @ {s1}", flush=True)

    vf = evaluate(ddp, val, rank, world, dev)
    if rank == 0:
        out = f"{config.CONT.out_dir}_{RUN_TAG}"
        os.makedirs(out, exist_ok=True)
        model.save_pretrained(out, safe_serialization=True)
        for f in glob.glob(f"{MODEL_DIR}/*token*"):
            shutil.copy(f, out)
        summary = {"final_val_loss": vf, "final_val_ppl": math.exp(vf), "steps": total,
                   "tokens_this_run": total * T.global_batch_tokens, "start_from": C.hf_model}
        with open(f"{out}/train_summary.json", "w") as fh:
            json.dump(summary, fh, indent=2)
        print("FINAL", json.dumps(summary), flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

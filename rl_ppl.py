"""Perplexity of pretrained vs SFT vs RL checkpoints.

  modal run rl_ppl.py --tags "dpo/v2_b0.3_lr2"             # answer-token ppl on the SFT eval/val sets
  modal run rl_ppl.py --tags "dpo/v2_b0.3_lr2" --general   # plus ppl on ordinary text (pretraining val split)

Answer ppl counts only the answer tokens. General ppl counts every token of the same val split as the README table.
"""
import modal, config

app = modal.App("slm-rl-ppl")
volume = modal.Volume.from_name(config.VOLUME_NAME, create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.5.1", "transformers==4.46.3", "numpy==1.26.4", "safetensors")
         .add_local_python_source("config"))
TOK = f"{config.DATA_ROOT}/sft_free/tokenized"
VAL = f"{config.DATA_ROOT}/tokens_sredhat/val"
CK = config.CKPT_DIR


@app.function(image=image, volumes={config.DATA_ROOT: volume}, gpu="A10G", timeout=3600)
def ppl(paths: list, general: bool = False) -> dict:
    import glob, math, os, numpy as np, torch
    from transformers import LlamaForCausalLM
    volume.reload()

    def score(m, x, y, mask):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            lg = m(input_ids=x, attention_mask=mask).logits
            return (torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, lg.size(-1)).float(),
                    y[:, 1:].reshape(-1), ignore_index=-100, reduction="sum").item(),
                    int((y[:, 1:] != -100).sum()))

    out = {}
    for name, p in paths:
        m = LlamaForCausalLM.from_pretrained(p, torch_dtype=torch.float32).cuda().eval()
        res = {}
        for split in ("eval", "val"):
            X, Y = np.load(f"{TOK}/{split}_x.npy"), np.load(f"{TOK}/{split}_y.npy")
            tot = res.setdefault(f"answer-{split}", [0.0, 0])
            for s in range(0, len(X), 32):
                x = torch.from_numpy(X[s:s + 32].astype(np.int64)).cuda()
                y = torch.from_numpy(Y[s:s + 32].astype(np.int64)).cuda()
                L = int((x != 2).sum(1).max()); x, y = x[:, :L], y[:, :L]
                l, n = score(m, x, y, (x != 2).long())
                tot[0] += l; tot[1] += n
        if general:
            for f in sorted(glob.glob(f"{VAL}/*.bin")):
                src = os.path.basename(f).rsplit("-", 1)[0]
                arr = np.fromfile(f, dtype=np.uint16).reshape(-1, config.SEQ_LEN)
                for s in range(0, len(arr), 32):
                    x = torch.from_numpy(arr[s:s + 32].astype(np.int64)).cuda()
                    l, n = score(m, x, x, None)
                    for k in (f"text-{src}", "text-ALL"):
                        tot = res.setdefault(k, [0.0, 0])
                        tot[0] += l; tot[1] += n
        for k, (l, n) in res.items():
            out[f"{name} {k}"] = {"loss": round(l / n, 4), "ppl": round(math.exp(l / n), 3), "tokens": n}
            print(f"{name} {k}: ppl={math.exp(l / n):.3f} tokens={n:,}", flush=True)
        del m; torch.cuda.empty_cache()
    return out


@app.local_entrypoint()
def main(tags: str = "", general: bool = False):
    import json, os
    paths = [("pretrained", f"{CK}/continued_epoch11"), ("sft", f"{CK}/sft/run1/best")]
    paths += [(t, f"{CK}/rl/{t}") for t in tags.split(",") if t]
    out = ppl.remote(paths, general)
    for k, v in out.items():
        print(f"{k:44} loss={v['loss']}  ppl={v['ppl']}  tokens={v['tokens']:,}")
    os.makedirs("reports", exist_ok=True)
    json.dump(out, open("reports/perplexity.json", "w"), indent=1)
    print("saved reports/perplexity.json")

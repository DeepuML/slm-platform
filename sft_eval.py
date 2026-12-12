"""Phase 2 evaluation: base (epoch-11 pretrained) vs fine-tuned, same prompts, same judge.

  modal run sft_eval.py::evaluate_models

1. Teacher-forced answer-loss/perplexity on the whole eval set (1,016 examples).
2. Greedy generation for 100 held-out eval questions (20 per task) from BOTH models.
3. Judge with Phi-3.5-mini (a different family from the Qwen generator that wrote the data).
   unanswerable: pass if the answer says the passage does not state it.
   others: pass if supported AND answers the question AND quality >= 4.
Caveat: eval documents are held out from fine-tuning but the base was pretrained on this corpus.
"""

from __future__ import annotations

import modal

import config
import sft_data as base_data

app = modal.App("slm-sft-eval")
volume = modal.Volume.from_name(config.VOLUME_NAME, create_if_missing=True)
hf_cache = modal.Volume.from_name("slm-hf-cache", create_if_missing=True)
VOLUMES = {config.DATA_ROOT: volume, "/hf_cache": hf_cache}

SFT = f"{config.DATA_ROOT}/sft_free"
TOK_PATH = f"{config.DATA_ROOT}/tokenizer_sredhat/tokenizer.json"
BASE = f"{config.CKPT_DIR}/continued_epoch11"
FT = f"{config.CKPT_DIR}/sft/run1/best"
JUDGE_MODEL = "microsoft/Phi-3.5-mini-instruct"
TASKS = ("qa", "extract", "summarize", "rewrite", "unanswerable")
TEMPLATE = "### Passage:\n{passage}\n\n### Question:\n{instruction}\n\n### Answer:\n"

image = (   # same spec as sft_free.py so Modal reuses the cached image
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm", "sentence-transformers", "datasketch==1.6.5", "tokenizers", "numpy")
    .env({"HF_HOME": "/hf_cache"})
    .add_local_python_source("config", "sft_data")
)

UNANS_JUDGE_NOTE = None
SAYS_NOT_STATED = __import__("re").compile(
    r"(does not|doesn't|do not|not)\s+(explicitly\s+)?(state|provide|mention|specify|say|contain|"
    r"include|address|indicate|describe|discuss|identify|report|disclose|give)"
    r"|no information|not (stated|mentioned|specified|provided)")


def _parse_obj(text):
    import json
    a, b = text.find("{"), text.rfind("}")
    if a < 0 or b <= a:
        return None
    try:
        return json.loads(text[a:b + 1], strict=False)
    except Exception:
        return None


def _f1(pred: str, ref: str) -> float:
    import re
    from collections import Counter
    p, r = re.findall(r"\w+", pred.lower()), re.findall(r"\w+", ref.lower())
    if not p or not r:
        return 0.0
    common = sum((Counter(p) & Counter(r)).values())
    if common == 0:
        return 0.0
    pr, rc = common / len(p), common / len(r)
    return 2 * pr * rc / (pr + rc)


@app.function(image=image, volumes=VOLUMES, gpu="A10G", timeout=60 * 60)
def evaluate_models(per_task: int = 20, seed: int = 7, max_new: int = 160) -> dict:
    import gc
    import json
    import math
    import random
    import time
    from collections import defaultdict

    import numpy as np
    import torch
    from transformers import LlamaForCausalLM, PreTrainedTokenizerFast

    volume.reload()
    t0 = time.time()
    tok = PreTrainedTokenizerFast(tokenizer_file=TOK_PATH, bos_token="<|bos|>", eos_token="<|eos|>",
                                  pad_token="<|pad|>", unk_token="<|unk|>")
    tok.padding_side = "left"
    rows = [json.loads(l) for l in open(f"{SFT}/final_eval.jsonl", encoding="utf-8") if l.strip()]
    rng, by = random.Random(seed), defaultdict(list)
    for r in rows:
        by[r["task"]].append(r)
    sel = []
    for t in TASKS:
        rng.shuffle(by[t])
        sel += by[t][:per_task]
    prompts = [TEMPLATE.format(passage=r["passage"], instruction=r["instruction"]) for r in sel]

    X, Y = np.load(f"{SFT}/tokenized/eval_x.npy"), np.load(f"{SFT}/tokenized/eval_y.npy")

    def loss_and_gen(path):
        m = LlamaForCausalLM.from_pretrained(path, torch_dtype=torch.float32).cuda().eval()
        tot, cnt = 0.0, 0
        with torch.no_grad():
            for s in range(0, len(X), 32):
                x = torch.from_numpy(X[s:s + 32].astype(np.int64)).cuda()
                y = torch.from_numpy(Y[s:s + 32].astype(np.int64)).cuda()
                L = int((x != 2).sum(1).max())
                x, y = x[:, :L], y[:, :L]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = m(input_ids=x, attention_mask=(x != 2).long()).logits
                tot += torch.nn.functional.cross_entropy(
                    lg[:, :-1].reshape(-1, lg.size(-1)).float(), y[:, 1:].reshape(-1),
                    ignore_index=-100, reduction="sum").item()
                cnt += int((y[:, 1:] != -100).sum())
        outs = []
        with torch.no_grad():
            for i in range(0, len(prompts), 10):
                enc = tok(prompts[i:i + 10], return_tensors="pt", padding=True,
                          add_special_tokens=False).to("cuda")
                mx = max(8, min(max_new, 1020 - enc.input_ids.shape[1]))
                o = m.generate(**enc, max_new_tokens=mx, do_sample=False, eos_token_id=1, pad_token_id=2)
                for row in o[:, enc.input_ids.shape[1]:]:
                    ids = row.tolist()
                    fin = 1 in ids
                    if fin:
                        ids = ids[:ids.index(1)]
                    outs.append((tok.decode(ids, skip_special_tokens=True).strip(), fin))
        del m
        gc.collect()
        torch.cuda.empty_cache()
        return tot / cnt, outs

    res = {}
    for name, path in (("base", BASE), ("finetuned", FT)):
        l, outs = loss_and_gen(path)
        res[name] = {"eval_loss": l, "eval_ppl": math.exp(l), "outs": outs}
        print(f"{name}: eval answer-loss={l:.4f} ppl={math.exp(l):.2f}", flush=True)

    # ---- judge with Phi-3.5-mini
    from vllm import LLM, SamplingParams
    llm = LLM(model=JUDGE_MODEL, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.85)
    ctok = llm.get_tokenizer()
    jobs = []     # (model, idx)
    texts = []
    for name in ("base", "finetuned"):
        for i, (ans, fin) in enumerate(res[name]["outs"]):
            if sel[i]["task"] == "unanswerable" or not ans:
                continue
            msg = base_data.JUDGE_PROMPT.format(passage=sel[i]["passage"],
                                                instruction=sel[i]["instruction"], response=ans)
            texts.append(ctok.apply_chat_template([{"role": "user", "content": msg}],
                                                  tokenize=False, add_generation_prompt=True))
            jobs.append((name, i))
    outs = llm.generate(texts, SamplingParams(temperature=0.0, max_tokens=120))
    verdict = {}
    for (name, i), o in zip(jobs, outs):
        j = _parse_obj(o.outputs[0].text) or {}
        verdict[(name, i)] = bool(j.get("supported")) and bool(j.get("answers_question")) and \
            isinstance(j.get("quality"), (int, float)) and j["quality"] >= 4

    summary = {}
    for name in ("base", "finetuned"):
        per = defaultdict(lambda: {"n": 0, "pass": 0, "f1": 0.0, "finished": 0, "words": 0})
        for i, (ans, fin) in enumerate(res[name]["outs"]):
            t = sel[i]["task"]
            if t == "unanswerable":
                ok = bool(ans) and bool(SAYS_NOT_STATED.search(ans.lower()))
            else:
                ok = verdict.get((name, i), False)
            d = per[t]
            d["n"] += 1
            d["pass"] += int(ok)
            d["f1"] += _f1(ans, sel[i]["response"])
            d["finished"] += int(fin)
            d["words"] += len(ans.split())
        tot = {"n": 0, "pass": 0, "f1": 0.0, "finished": 0, "words": 0}
        for t in TASKS:
            for k in tot:
                tot[k] += per[t][k]
        per["ALL"] = tot
        summary[name] = {t: {"n": d["n"], "pass_rate": round(d["pass"] / d["n"], 3),
                             "ref_f1": round(d["f1"] / d["n"], 3),
                             "finished_rate": round(d["finished"] / d["n"], 3),
                             "mean_words": round(d["words"] / d["n"], 1)} for t, d in per.items()}
        summary[name]["eval_loss"] = round(res[name]["eval_loss"], 4)
        summary[name]["eval_ppl"] = round(res[name]["eval_ppl"], 3)
    samples = []
    for i in range(len(sel)):
        samples.append({"task": sel[i]["task"], "source": sel[i]["source"],
                        "instruction": sel[i]["instruction"], "reference": sel[i]["response"],
                        "base": res["base"]["outs"][i][0], "finetuned": res["finetuned"]["outs"][i][0],
                        "base_pass": verdict.get(("base", i)), "ft_pass": verdict.get(("finetuned", i))})
    out = {"summary": summary, "samples": samples, "n_questions": len(sel),
           "seconds": round(time.time() - t0)}
    with open(f"{SFT}/eval_results.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    volume.commit()
    return out


@app.local_entrypoint()
def run():
    import json
    out = evaluate_models.remote()
    s = out["summary"]
    print(f"\nEVAL on {out['n_questions']} held-out questions ({out['seconds']}s)")
    print(f"{'':14}{'base pass':>10}{'ft pass':>9}{'base F1':>9}{'ft F1':>8}{'ft finished':>13}")
    for t in ("qa", "extract", "summarize", "rewrite", "unanswerable", "ALL"):
        b, f = s["base"][t], s["finetuned"][t]
        print(f"{t:14}{b['pass_rate']:>10}{f['pass_rate']:>9}{b['ref_f1']:>9}{f['ref_f1']:>8}{f['finished_rate']:>13}")
    print("eval answer-loss/ppl  base:", s["base"]["eval_loss"], s["base"]["eval_ppl"],
          " finetuned:", s["finetuned"]["eval_loss"], s["finetuned"]["eval_ppl"])
    import os
    os.makedirs("reports", exist_ok=True)
    with open("reports/eval_results.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("saved reports/eval_results.json")

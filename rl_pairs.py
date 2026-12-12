"""RLAIF step 1: build ~500 (prompt, chosen, rejected) preference triplets for the 125M SFT model. Free, open models only.

  modal run rl_pairs.py::sample      # A10G: SFT model writes 4 candidate answers per prompt
  modal run rl_pairs.py::judge       # L40S: Qwen2.5-7B-Instruct scores + pairwise-verifies, filters, dedups, splits
  modal run rl_pairs.py::audit       # L40S: Phi-3.5-mini (different family) re-checks 100 pairs
  modal run rl_pairs.py::all         # sample -> judge -> audit, then download to ./rl/

Design: candidates are ON-POLICY (sampled from the SFT model itself, T=0.9), so DPO/PPO correct its real mistakes.
Prompts come from final_val.jsonl: held out from SFT updates, disjoint from the final_eval.jsonl set used for evaluation.
A pair is kept only if (a) combined score gap >= GAP, (b) a pairwise LLM comparison picks `chosen` in BOTH A/B orders,
(c) chosen is a finished answer, (d) chosen/rejected/prompts are not near-duplicates.
"""

from __future__ import annotations

import modal

import config

app = modal.App("slm-rl-pairs")
volume = modal.Volume.from_name(config.VOLUME_NAME, create_if_missing=True)
hf_cache = modal.Volume.from_name("slm-hf-cache", create_if_missing=True)
VOLUMES = {config.DATA_ROOT: volume, "/hf_cache": hf_cache}

SFT = f"{config.DATA_ROOT}/sft_free"
RL = f"{config.DATA_ROOT}/rl"
TOK_PATH = f"{config.DATA_ROOT}/tokenizer_sredhat/tokenizer.json"
POLICY = f"{config.CKPT_DIR}/sft/run1/best"
JUDGE = "Qwen/Qwen2.5-7B-Instruct"
AUDITOR = "microsoft/Phi-3.5-mini-instruct"
TEMPLATE = "### Passage:\n{passage}\n\n### Question:\n{instruction}\n\n### Answer:\n"
QUOTA = {"qa": 280, "extract": 200, "summarize": 160, "rewrite": 80, "unanswerable": 80}   # 800 prompts -> ~500 pairs
N_CAND, TEMP, TOP_P, MAX_NEW = 4, 0.9, 0.95, 128
GAP = 2.0
TARGET = 500

image = (   # same spec as sft_free.py / sft_eval.py so Modal reuses the cached image
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm", "sentence-transformers", "datasketch==1.6.5", "tokenizers", "numpy")
    .env({"HF_HOME": "/hf_cache"})
    .add_local_python_source("config", "sft_data")
)

POINT_PROMPT = """You are a strict grader. Given a PASSAGE, a QUESTION, a REFERENCE answer and a CANDIDATE answer, score the CANDIDATE from 1 to 10.
10 = correct, fully supported by the passage, complete, concise. Penalise: claims not in the passage, invented names/numbers, ignoring the question,
rambling or repetition, cut-off text. If the passage cannot answer the question, the correct answer says the passage does not state it.
The reference may be phrased differently; judge meaning, not wording.
Return only JSON: {{"score": <1-10>, "reason": "<12 words"}}

PASSAGE:
{passage}

QUESTION:
{instruction}

REFERENCE:
{reference}

CANDIDATE:
{candidate}"""

PAIR_PROMPT = """You are a strict grader. Given a PASSAGE, a QUESTION and a REFERENCE answer, decide which response, A or B, is the better answer:
more correct, better supported by the passage, more complete and concise, no invented facts, no rambling. If the passage cannot answer the question,
the better answer says so. Return only JSON: {{"winner": "A"}} or {{"winner": "B"}}.

PASSAGE:
{passage}

QUESTION:
{instruction}

REFERENCE:
{reference}

RESPONSE A:
{a}

RESPONSE B:
{b}"""


def _jl_read(path):
    import json
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def _jl_write(path, rows):
    import json
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _json_obj(text):
    import json
    a, b = text.find("{"), text.rfind("}")
    if a < 0 or b <= a:
        return {}
    try:
        return json.loads(text[a:b + 1], strict=False)
    except Exception:
        return {}


def _f1(pred, ref):
    import re
    from collections import Counter
    p, r = re.findall(r"\w+", pred.lower()), re.findall(r"\w+", ref.lower())
    c = sum((Counter(p) & Counter(r)).values())
    if not p or not r or not c:
        return 0.0
    pr, rc = c / len(p), c / len(r)
    return 2 * pr * rc / (pr + rc)


def _jaccard(a, b):
    import re
    x, y = set(re.findall(r"\w+", a.lower())), set(re.findall(r"\w+", b.lower()))
    return len(x & y) / max(1, len(x | y))


def _chat(llm, msgs, **sp):
    from vllm import SamplingParams
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template([{"role": "user", "content": m}], tokenize=False, add_generation_prompt=True)
               for m in msgs]
    outs = llm.generate(prompts, SamplingParams(**sp))
    return [o.outputs[0].text for o in outs]



_ABSTAIN = __import__("re").compile(
    r"(does not|doesn't|do not|not)\s+(explicitly\s+)?(state|provide|mention|specify|say|contain|"
    r"include|address|indicate|describe|discuss|identify|report|disclose|give)"
    r"|no information|not (stated|mentioned|specified|provided)")


def _prog_reward(r, c):
    """Verifiable, hard-to-game extras. extract/summarize: fraction of answer words that occur in the passage
    (penalises invented content). unanswerable: +3 if the answer abstains, -3 if it does not (all such prompts
    are unanswerable by construction). Everything else: 0."""
    import re
    txt = c["text"]
    if r["task"] == "unanswerable":
        return 3.0 if _ABSTAIN.search(txt.lower()) else -3.0
    if r["task"] in ("extract", "summarize"):
        w = re.findall(r"\w+", txt.lower())
        if not w:
            return -3.0
        vocab = set(re.findall(r"\w+", r["passage"].lower()))
        return 3.0 * (sum(x in vocab for x in w) / len(w)) - 1.5
    return 0.0

# ------------------------------------------------------------------ 1. sample candidates
@app.function(image=image, volumes=VOLUMES, gpu="A10G", timeout=60 * 40)
def sample_candidates(seed: int = 21, limit: int = 0, split: str = "val", quota_json: str = "", n_cand: int = N_CAND,
                      tag: str = "v1", policy: str = POLICY, exclude_tags: str = "") -> dict:
    import random
    import time
    from collections import defaultdict

    import torch
    from transformers import LlamaForCausalLM, PreTrainedTokenizerFast

    volume.reload()
    t0 = time.time()
    torch.manual_seed(seed)
    rng = random.Random(seed)
    import json as _j
    quota = _j.loads(quota_json) if quota_json else QUOTA
    rows = _jl_read(f"{SFT}/final_{split}.jsonl")
    eval_keys = {(r["passage"][:200], r["instruction"]) for r in _jl_read(f"{SFT}/final_eval.jsonl")}
    for et in [x for x in exclude_tags.split(",") if x]:
        eval_keys |= {(r["passage"][:200], r["instruction"]) for r in _jl_read(f"{RL}/{et}/candidates.jsonl")}
    by = defaultdict(list)
    for r in rows:
        if (r["passage"][:200], r["instruction"]) not in eval_keys:      # never touch the eval set
            by[r["task"]].append(r)
    sel = []
    for t, q in quota.items():
        rng.shuffle(by[t])
        sel += by[t][:q]
    if limit:
        rng.shuffle(sel)
        sel = sel[:limit]
    print(f"prompts={len(sel)}", {t: sum(r['task'] == t for r in sel) for t in quota}, flush=True)

    tok = PreTrainedTokenizerFast(tokenizer_file=TOK_PATH, bos_token="<|bos|>", eos_token="<|eos|>",
                                  pad_token="<|pad|>", unk_token="<|unk|>")
    tok.padding_side = "left"
    model = LlamaForCausalLM.from_pretrained(policy, torch_dtype=torch.bfloat16).cuda().eval()
    out = []
    BS = max(4, 96 // n_cand)
    for s in range(0, len(sel), BS):
        chunk = sel[s:s + BS]
        prompts = [TEMPLATE.format(passage=r["passage"], instruction=r["instruction"]) for r in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        mx = max(8, min(MAX_NEW, 1020 - enc.input_ids.shape[1]))
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=mx, do_sample=True, temperature=TEMP, top_p=TOP_P,
                               num_return_sequences=n_cand, eos_token_id=1, pad_token_id=2)
        g = g[:, enc.input_ids.shape[1]:].tolist()
        for i, r in enumerate(chunk):
            cands = []
            for ids in g[i * n_cand:(i + 1) * n_cand]:
                fin = 1 in ids
                if fin:
                    ids = ids[:ids.index(1)]
                cands.append({"text": tok.decode(ids, skip_special_tokens=True).strip(), "finished": fin})
            out.append({"id": f"rl-{s + i:04d}", "task": r["task"], "source": r["source"], "passage": r["passage"],
                        "instruction": r["instruction"], "reference": r["response"],
                        "prompt": prompts[i], "cands": cands})
        print(f"  {min(s + BS, len(sel))}/{len(sel)}  {time.time() - t0:.0f}s", flush=True)
    import os
    od = RL if tag == "v1" else f"{RL}/{tag}"
    os.makedirs(od, exist_ok=True)
    _jl_write(f"{od}/candidates.jsonl", out)
    volume.commit()
    return {"prompts": len(out), "seconds": round(time.time() - t0)}


# ------------------------------------------------------------------ 2. judge, filter, dedup, split
@app.function(image=image, volumes=VOLUMES, gpu="L40S", timeout=60 * 60)
def judge_pairs(seed: int = 5, tag: str = "v1", target: int = TARGET, test_n: int = 50, prog: bool = False) -> dict:
    import random
    import time
    from collections import Counter

    from vllm import LLM

    volume.reload()
    t0 = time.time()
    od = RL if tag == "v1" else f"{RL}/{tag}"
    rows = _jl_read(f"{od}/candidates.jsonl")
    llm = LLM(model=JUDGE, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.90,
              enable_prefix_caching=True)

    # pointwise scores (dedupe identical candidates within a prompt first)
    jobs, msgs = [], []
    for ri, r in enumerate(rows):
        seen = {}
        for ci, c in enumerate(r["cands"]):
            key = c["text"].strip().lower()
            if not key or key in seen:
                c["dup_of"] = seen.get(key)
                continue
            seen[key] = ci
            jobs.append((ri, ci))
            msgs.append(POINT_PROMPT.format(passage=r["passage"], instruction=r["instruction"],
                                            reference=r["reference"], candidate=c["text"]))
    outs = _chat(llm, msgs, temperature=0.0, max_tokens=80)
    for (ri, ci), o in zip(jobs, outs):
        s = _json_obj(o).get("score")
        rows[ri]["cands"][ci]["judge"] = float(s) if isinstance(s, (int, float)) and 1 <= s <= 10 else None
    print(f"pointwise done {len(jobs)} {time.time() - t0:.0f}s", flush=True)

    # combined score = judge + 3*F1(ref) - 3 if the answer never finished (cut-off / rambling)
    drops = Counter()
    cand_pairs = []
    for r in rows:
        sc = []
        for ci, c in enumerate(r["cands"]):
            if c.get("judge") is None:
                continue
            c["f1"] = _f1(c["text"], r["reference"])
            c["score"] = c["judge"] + 3 * c["f1"] - (0 if c["finished"] else 3)
            if prog:
                c["score"] += _prog_reward(r, c)
            sc.append((c["score"], ci))
        if len(sc) < 2:
            drops["too_few_scored"] += 1
            continue
        sc.sort()
        (lo, lo_i), (hi, hi_i) = sc[0], sc[-1]
        ch, rj = r["cands"][hi_i], r["cands"][lo_i]
        if hi - lo < GAP:
            drops["gap_too_small"] += 1
        elif not ch["finished"]:
            drops["chosen_unfinished"] += 1
        elif _jaccard(ch["text"], rj["text"]) > 0.9:
            drops["near_identical"] += 1
        else:
            cand_pairs.append((r, ch, rj))

    # pairwise verification in both orders: keep only if `chosen` wins both
    m1 = [PAIR_PROMPT.format(passage=r["passage"], instruction=r["instruction"], reference=r["reference"],
                             a=ch["text"], b=rj["text"]) for r, ch, rj in cand_pairs]
    m2 = [PAIR_PROMPT.format(passage=r["passage"], instruction=r["instruction"], reference=r["reference"],
                             a=rj["text"], b=ch["text"]) for r, ch, rj in cand_pairs]
    w1 = [_json_obj(o).get("winner") for o in _chat(llm, m1, temperature=0.0, max_tokens=20)]
    w2 = [_json_obj(o).get("winner") for o in _chat(llm, m2, temperature=0.0, max_tokens=20)]
    kept, seen_prompts = [], set()
    for (r, ch, rj), a, b in zip(cand_pairs, w1, w2):
        if not (a == "A" and b == "B"):
            drops["pairwise_disagree"] += 1
            continue
        key = (r["passage"][:200], r["instruction"].strip().lower())
        if key in seen_prompts:
            drops["dup_prompt"] += 1
            continue
        seen_prompts.add(key)
        kept.append({"id": r["id"], "task": r["task"], "source": r["source"], "prompt": r["prompt"],
                     "passage": r["passage"], "instruction": r["instruction"], "reference": r["reference"],
                     "chosen": ch["text"], "rejected": rj["text"], "rejected_finished": rj["finished"],
                     "chosen_score": round(ch["score"], 2), "rejected_score": round(rj["score"], 2),
                     "chosen_judge": ch["judge"], "rejected_judge": rj["judge"]})
    rng = random.Random(seed)
    rng.shuffle(kept)
    kept = kept[:target]
    test = kept[:test_n]
    train = kept[test_n:]
    _jl_write(f"{od}/pairs_all.jsonl", kept)
    _jl_write(f"{od}/pairs_train.jsonl", train)
    if test_n:
        _jl_write(f"{od}/pairs_test.jsonl", test)
    st = {"prompts": len(rows), "kept": len(kept), "train": len(train), "test": len(test), "drops": dict(drops),
          "by_task": dict(Counter(k["task"] for k in kept)),
          "mean_chosen_score": round(sum(k["chosen_score"] for k in kept) / max(1, len(kept)), 2),
          "mean_rejected_score": round(sum(k["rejected_score"] for k in kept) / max(1, len(kept)), 2),
          "rejected_unfinished": sum(not k["rejected_finished"] for k in kept),
          "mean_chosen_words": round(sum(len(k["chosen"].split()) for k in kept) / max(1, len(kept)), 1),
          "mean_rejected_words": round(sum(len(k["rejected"].split()) for k in kept) / max(1, len(kept)), 1),
          "seconds": round(time.time() - t0)}
    import json
    open(f"{od}/pairs_stats.json", "w").write(json.dumps(st, indent=1))
    volume.commit()
    return st


# ------------------------------------------------------------------ 3. audit with a different model family
@app.function(image=image, volumes=VOLUMES, gpu="L40S", timeout=60 * 30)
def audit_pairs(n: int = 100, seed: int = 3, tag: str = "v1") -> dict:
    import random

    from vllm import LLM

    volume.reload()
    od = RL if tag == "v1" else f"{RL}/{tag}"
    rows = _jl_read(f"{od}/pairs_all.jsonl")
    random.Random(seed).shuffle(rows)
    rows = rows[:n]
    llm = LLM(model=AUDITOR, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.85)
    m1 = [PAIR_PROMPT.format(passage=r["passage"], instruction=r["instruction"], reference=r["reference"],
                             a=r["chosen"], b=r["rejected"]) for r in rows]
    m2 = [PAIR_PROMPT.format(passage=r["passage"], instruction=r["instruction"], reference=r["reference"],
                             a=r["rejected"], b=r["chosen"]) for r in rows]
    w1 = [_json_obj(o).get("winner") for o in _chat(llm, m1, temperature=0.0, max_tokens=20)]
    w2 = [_json_obj(o).get("winner") for o in _chat(llm, m2, temperature=0.0, max_tokens=20)]
    both = sum(a == "A" and b == "B" for a, b in zip(w1, w2))
    either = sum(a == "A" or b == "B" for a, b in zip(w1, w2))
    res = {"n": len(rows), "auditor_agrees_both_orders": round(both / len(rows), 3),
           "auditor_agrees_either_order": round(either / len(rows), 3)}
    import json
    open(f"{od}/audit.json", "w").write(json.dumps(res, indent=1))
    volume.commit()
    return res


# ------------------------------------------------------------------ entrypoints
@app.local_entrypoint()
def sample(limit: int = 0):
    print(sample_candidates.remote(limit=limit))


@app.local_entrypoint()
def judge():
    import json
    print(json.dumps(judge_pairs.remote(), indent=1))


@app.local_entrypoint()
def audit():
    print(audit_pairs.remote())


@app.local_entrypoint()
def all(limit: int = 0):
    import json
    print(sample_candidates.remote(limit=limit))
    print(json.dumps(judge_pairs.remote(), indent=1))
    print(audit_pairs.remote())


V2_QUOTA = {"qa": 900, "extract": 900, "summarize": 700, "rewrite": 250, "unanswerable": 250}


@app.local_entrypoint()
def v2(limit: int = 0):
    """Bigger, targeted dataset from the train split: 8 candidates/prompt, programmatic rewards, v1 test set kept."""
    import json
    print(sample_candidates.remote(limit=limit, split="train", quota_json=json.dumps(V2_QUOTA), n_cand=8, tag="v2"))
    print(json.dumps(judge_pairs.remote(tag="v2", target=100000, test_n=0, prog=True), indent=1))
    print(audit_pairs.remote(tag="v2"))


R2_QUOTA = {"qa": 500, "extract": 500, "summarize": 400, "rewrite": 150, "unanswerable": 150}


@app.local_entrypoint()
def r2(policy: str = "/data/checkpoints/rl/dpo/v2_b0.3_lr2", tag: str = "r2"):
    """Round 2: sample from the round-1 DPO model on prompts NOT used in v2, re-judge, ready for DPO with base=policy."""
    import json
    print(sample_candidates.remote(seed=22, split="train", quota_json=json.dumps(R2_QUOTA), n_cand=8, tag=tag,
                                   policy=policy, exclude_tags="v2"))
    print(json.dumps(judge_pairs.remote(tag=tag, target=100000, test_n=0, prog=True), indent=1))


LIVE_QUOTA = {"qa": 250, "extract": 150, "summarize": 120, "rewrite": 40, "unanswerable": 40}


@app.local_entrypoint()
def live(seed: int = 31, tag: str = "live"):
    """Lecture-sized dataset (~600 prompts -> ~300 clean pairs): sample from the SFT model, judge with Qwen. No audit (saves ~3 min).
    Prompts come from the train split minus the v2/r2 prompts, so the 50 held-out test pairs are untouched."""
    import json
    print(sample_candidates.remote(seed=seed, split="train", quota_json=json.dumps(LIVE_QUOTA), n_cand=4, tag=tag,
                                   exclude_tags="v2,r2"))
    st = judge_pairs.remote(tag=tag, target=100000, test_n=0, prog=True)
    print({k: st[k] for k in ("prompts", "kept", "by_task", "seconds")})

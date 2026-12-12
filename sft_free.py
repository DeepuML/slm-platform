"""Zero-paid-API SFT dataset builder: open-weights models served with vLLM on Modal.

Reuses prompts and rule filters from sft_data.py (which used paid Gemini).

  sample    re-sample passages WITH doc ids; split by document (train/val/eval)
  pilot     generate + judge ~200 pairs, print measured throughput and samples
  generate  generate raw pairs at scale (resumable, chunk checkpoints on the volume)
  judge     rule filters + LLM judge (different model family from the generator)
  finalize  dedup (exact, MinHash, embedding), decontaminate eval, task quotas, split
  tokenize  plain-text template, loss on answer tokens only

Generator: Qwen/Qwen2.5-7B-Instruct (Apache-2.0).  Judge: microsoft/Phi-3.5-mini-instruct (MIT).
"""

from __future__ import annotations

import modal

import config
import sft_data as base

app = modal.App("slm-sft-free")
volume = modal.Volume.from_name(config.VOLUME_NAME, create_if_missing=True)
hf_cache = modal.Volume.from_name("slm-hf-cache", create_if_missing=True)
VOLUMES = {config.DATA_ROOT: volume, "/hf_cache": hf_cache}

SFT_DIR = f"{config.DATA_ROOT}/sft_free"
TOK_PATH = f"{config.DATA_ROOT}/tokenizer_sredhat/tokenizer.json"   # same as the base model's
GEN_MODEL = "Qwen/Qwen2.5-7B-Instruct"
JUDGE_MODEL = "microsoft/Phi-3.5-mini-instruct"
GPU = "L40S"
GPU_USD_PER_HR = 1.95

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm", "sentence-transformers", "datasketch==1.6.5", "tokenizers", "numpy")
    .env({"HF_HOME": "/hf_cache"})
    .add_local_python_source("config", "sft_data")
)

TASK_MIX = {"qa": 0.45, "extract": 0.20, "summarize": 0.15, "rewrite": 0.10, "unanswerable": 0.10}
SOURCE_MIX = {"case-law": 0.40, "sec": 0.40, "fineweb-edu": 0.20}
TOK_RANGE = (300, 600)
# Passage-level task assignment over-weights "unanswerable" (judge keeps ~45% of them); the FINAL
# selection in finalize_all still enforces the exact TASK_MIX quotas.
PASSAGE_TASK_MIX = {"qa": 0.42, "extract": 0.20, "summarize": 0.15, "rewrite": 0.10, "unanswerable": 0.13}
HARD_FRACTION = 0.30
PAIRS_PER_PASSAGE = 3

# Hand-written seeds (Self-Instruct style few-shot): style only, different passage.
SEEDS = {
    "qa": [("According to the passage, when must the Borrower deliver audited financial statements?",
            "The passage says the Borrower must deliver audited financial statements within 120 days after the end of each fiscal year."),
           ("Why did the court reverse the summary judgment?",
            "The court reversed because it found a genuine dispute of material fact about whether the notice was timely.")],
    "extract": [("List the parties and the purchase price stated in the passage as JSON with keys parties and price.",
                 '{"parties": ["Acme Corp.", "Beta LLC"], "price": "$4.2 million"}'),
                ("Extract the effective date and the governing law named in the passage.",
                 "Effective date: March 1, 2019. Governing law: the State of Delaware.")],
    "summarize": [("Summarize the passage in one sentence.",
                   "The company reported higher revenue but warned that rising interest costs could reduce next year's earnings."),
                  ("Give the key holding of the passage in two bullet points.",
                   "- The statute of limitations began when the injury was discovered.\n- The claim was therefore timely.")],
    "rewrite": [("Rewrite this sentence from the passage in plain English: \"The Lessee shall indemnify and hold harmless the Lessor from any claims arising hereunder.\"",
                 "The tenant must cover the landlord's losses if anyone makes a claim related to this lease.")],
    "unanswerable": [("What was the total damages award in the case?",
                      "The passage does not state the damages award. It only describes the court's reasoning on liability.")],
}
HARD_NOTE = ("\nMake at least two of the items harder: require combining information from several "
             "sentences, comparing two things, or applying a condition or exception in the passage.")
JSON_NOTE = ('\nOutput ONLY a JSON array, no other text, e.g. '
             '[{{"instruction": "...", "response": "..."}}]. Exactly {n} items.')


# ---------------------------------------------------------------- helpers
def _jl_read(path):
    import json
    with open(path, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def _jl_write(path, rows):
    import json
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def _parse_pairs(text):
    import json
    a, b = text.find("["), text.rfind("]")
    if a < 0 or b <= a:
        return None
    try:
        arr = json.loads(text[a:b + 1], strict=False)
    except Exception:
        return None
    if not isinstance(arr, list):
        return None
    out = []
    for x in arr:
        if not isinstance(x, dict):
            continue
        ins, rsp = x.get("instruction"), x.get("response")
        if isinstance(rsp, (dict, list)):          # extraction tasks often answer with a JSON object
            rsp = json.dumps(rsp, ensure_ascii=False)
        if isinstance(ins, str) and isinstance(rsp, str) and ins.strip() and rsp.strip():
            out.append({"instruction": ins, "response": rsp})
    return out or None


def _parse_obj(text):
    import json
    a, b = text.find("{"), text.rfind("}")
    if a < 0 or b <= a:
        return None
    try:
        return json.loads(text[a:b + 1], strict=False)
    except Exception:
        return None


def _gen_prompt(row):
    import random
    n = PAIRS_PER_PASSAGE
    seeds = SEEDS[row["task"]]
    shots = "\n".join(f"- instruction: {q}\n  response: {a}" for q, a in seeds)
    p = (base.TASK_PROMPTS[row["task"]].format(n=n)
         + f"\n\nStyle examples (about a different passage):\n{shots}"
         + (HARD_NOTE if row.get("hard") else "")
         + JSON_NOTE.format(n=n)
         + f"\n\nPASSAGE:\n{row['passage']}")
    return [{"role": "system", "content": base.GEN_SYSTEM}, {"role": "user", "content": p}]


def _load_llm(model):
    from vllm import LLM
    return LLM(model=model, dtype="bfloat16", max_model_len=4096,
               gpu_memory_utilization=0.90, enable_prefix_caching=True)


def _chat(llm, msgs_list, **sp):
    from vllm import SamplingParams
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs_list]
    outs = llm.generate(prompts, SamplingParams(**sp))
    tin = sum(len(o.prompt_token_ids) for o in outs)
    tout = sum(len(o.outputs[0].token_ids) for o in outs)
    return [o.outputs[0].text for o in outs], tin, tout


# ----------------------------------------------------------------- sample
@app.function(image=image, volumes=VOLUMES, timeout=60 * 40, memory=16384)
def sample_v2(n_passages: int = 7000, seed: int = 11) -> dict:
    import glob
    import hashlib
    import os
    import random
    import re
    from collections import Counter

    from tokenizers import Tokenizer

    volume.reload()
    tok = Tokenizer.from_file(TOK_PATH)
    rng = random.Random(seed)
    sent_split = re.compile(r"(?<=[.!?])\s+")
    out, seen = [], set()
    for src, frac in SOURCE_MIX.items():
        want = int(n_passages * frac)
        files = sorted(glob.glob(f"{config.CORPUS_DIR}/{src}/*.txt"))
        per_file = want // len(files) + 1
        got = 0
        for fp in files:
            cands = []
            with open(fp, encoding="utf-8") as fh:
                for i, line in enumerate(fh):
                    if rng.random() < (0.25 if src == "sec" else 0.04):
                        cands.append((i, line.rstrip("\n")))
            rng.shuffle(cands)
            taken = 0
            for i, doc in cands:
                sents = sent_split.split(doc)
                if len(sents) < 6:
                    continue
                start = rng.randrange(0, max(1, len(sents) - 4))
                target = rng.randint(1100, 2300)
                buf, j = "", start
                while j < len(sents) and len(buf) < target:
                    buf += sents[j] + " "
                    j += 1
                buf = buf.strip()
                nt = len(tok.encode(buf).ids)
                if not (TOK_RANGE[0] <= nt <= TOK_RANGE[1]):
                    continue
                key = buf[:200]
                if key in seen:
                    continue
                seen.add(key)
                doc_id = f"{src}/{os.path.basename(fp)}:{i}"       # ONE passage per document
                h = int(hashlib.md5(doc_id.encode()).hexdigest(), 16) % 100
                out.append({"doc_id": doc_id, "source": src, "passage": buf, "n_tokens": nt,
                            "split": "eval" if h < 6 else "val" if h < 12 else "train",
                            "hard": int(hashlib.md5(("h" + doc_id).encode()).hexdigest(), 16) % 100
                                    < HARD_FRACTION * 100})
                taken += 1
                got += 1
                if taken >= per_file or got >= want:
                    break
            if got >= want:
                break
    # exact task quotas, shuffled
    tasks = []
    for t, f in PASSAGE_TASK_MIX.items():
        tasks += [t] * round(len(out) * f)
    tasks = (tasks + ["qa"] * len(out))[: len(out)]
    rng.shuffle(tasks)
    rng.shuffle(out)
    for k, (r, t) in enumerate(zip(out, tasks)):
        r["id"] = f"{r['source']}-{k:05d}"
        r["task"] = t
    _jl_write(f"{SFT_DIR}/passages.jsonl", out)
    volume.commit()
    st = {"n": len(out), "source": dict(Counter(r["source"] for r in out)),
          "task": dict(Counter(r["task"] for r in out)),
          "split": dict(Counter(r["split"] for r in out)),
          "hard": sum(r["hard"] for r in out),
          "tokens_total": sum(r["n_tokens"] for r in out)}
    print(st)
    return st


@app.local_entrypoint()
def sample(n_passages: int = 7000):
    sample_v2.remote(n_passages)


# --------------------------------------------------------------- generate
@app.function(image=image, volumes=VOLUMES, gpu=GPU, timeout=60 * 60 * 3)
def generate_all(limit: int = 0, tag: str = "raw", chunk: int = 500) -> dict:
    import os
    import time

    volume.reload()
    rows = _jl_read(f"{SFT_DIR}/passages.jsonl")
    if limit:
        rows = rows[:limit]
    t0 = time.time()
    llm = _load_llm(GEN_MODEL)
    hf_cache.commit()
    t_load = time.time() - t0
    tin = tout = n_pairs = n_fail = 0
    t_gen = 0.0
    for k in range(0, len(rows), chunk):
        path = f"{SFT_DIR}/{tag}/gen_{k // chunk:04d}.jsonl"
        if os.path.exists(path):
            continue                                     # resume
        part = rows[k:k + chunk]
        pending, results, last_raw = list(range(len(part))), {}, {}
        t1 = time.time()
        for attempt in range(3):
            if not pending:
                break
            texts, i, o = _chat(llm, [_gen_prompt(part[j]) for j in pending],
                                temperature=0.8 if attempt == 0 else 0.6, top_p=0.95, max_tokens=1300)
            tin += i
            tout += o
            nxt = []
            for j, tx in zip(pending, texts):
                last_raw[j] = tx
                ps = _parse_pairs(tx)
                if ps:
                    results[j] = ps[:PAIRS_PER_PASSAGE]
                else:
                    nxt.append(j)
            pending = nxt
        for j in pending[:4]:                            # show why JSON parsing failed
            print(f"FAILED task={part[j]['task']} id={part[j]['id']} raw={last_raw.get(j, '')[:500]!r}")
        t_gen += time.time() - t1
        n_fail += len(pending)
        out = []
        for j, ps in results.items():
            r = part[j]
            for p in ps:
                out.append({"id": r["id"], "doc_id": r["doc_id"], "source": r["source"],
                            "task": r["task"], "split": r["split"], "hard": r["hard"],
                            "passage": r["passage"], "instruction": p["instruction"].strip(),
                            "response": p["response"].strip()})
        _jl_write(path, out)
        volume.commit()
        n_pairs += len(out)
        print(f"chunk {k // chunk}: {len(out)} pairs, {len(pending)} passages failed JSON")
    total = time.time() - t0
    st = {"passages": len(rows), "raw_pairs": n_pairs, "json_failed_passages": n_fail,
          "tok_in": tin, "tok_out": tout, "load_s": round(t_load), "gen_s": round(t_gen),
          "total_s": round(total), "out_tok_per_s": round(tout / max(t_gen, 1)),
          "in_tok_per_s": round(tin / max(t_gen, 1)),
          "est_usd": round(total / 3600 * GPU_USD_PER_HR, 2)}
    print("GENERATE", st)
    return st


@app.local_entrypoint()
def generate(limit: int = 0, tag: str = "raw"):
    generate_all.remote(limit, tag)


# ------------------------------------------------------------------ judge
UNANS_JUDGE = """Read the PASSAGE and the QUESTION. Decide whether the question can be answered
using ONLY information stated in the passage. Return JSON only:
{{"answerable": true|false, "reason": "<10 words"}}

PASSAGE:
{passage}

QUESTION:
{instruction}"""
SAYS_NOT_STATED = __import__("re").compile(
    r"(does not|doesn't|do not|not)\s+(explicitly\s+)?(state|provide|mention|specify|say|contain|"
    r"include|address|indicate|describe|discuss|identify|report|disclose|give)"
    r"|no information|not (stated|mentioned|specified|provided)")


def _overlap_ok(p) -> bool:
    import re
    if p["task"] in ("unanswerable", "rewrite"):
        return True
    words = [w for w in re.findall(r"[a-z]{4,}", p["response"].lower())]
    if not words:
        return False
    psg = set(re.findall(r"[a-z]{4,}", p["passage"].lower())) | set(
        re.findall(r"[a-z]{4,}", p["instruction"].lower()))
    return sum(w in psg for w in words) / len(words) >= 0.5


@app.function(image=image, volumes=VOLUMES, gpu=GPU, timeout=60 * 60 * 2)
def judge_all(tag: str = "raw", min_quality: int = 4) -> dict:
    import glob
    import time
    from collections import Counter

    volume.reload()
    pairs = []
    for fp in sorted(glob.glob(f"{SFT_DIR}/{tag}/gen_*.jsonl")):
        pairs += _jl_read(fp)
    drops, pre = Counter(), []
    for p in pairs:
        r = base._rule_ok(p) or (None if _overlap_ok(p) else "low_overlap")
        if r:
            drops[r] += 1
        else:
            pre.append(p)
    print(f"rule filters: {len(pairs)} -> {len(pre)} drops={dict(drops)}")
    t0 = time.time()
    llm = _load_llm(JUDGE_MODEL)
    hf_cache.commit()
    t1 = time.time()
    def _judge_msg(p):
        if p["task"] == "unanswerable":
            return UNANS_JUDGE.format(passage=p["passage"], instruction=p["instruction"])
        return base.JUDGE_PROMPT.format(passage=p["passage"], instruction=p["instruction"],
                                        response=p["response"])

    msgs = [[{"role": "user", "content": _judge_msg(p)}] for p in pre]
    texts, tin, tout = _chat(llm, msgs, temperature=0.0, max_tokens=120)
    t_judge = time.time() - t1
    kept, rejected = [], []
    for p, tx in zip(pre, texts):
        j = _parse_obj(tx) or {}
        if p["task"] == "unanswerable":
            # keep only if the judge says the question is NOT answerable from the passage
            # AND the response actually says the passage does not state it
            ok = j.get("answerable") is False and bool(SAYS_NOT_STATED.search(p["response"].lower()))
            if ok:
                j = {**j, "supported": True, "answers_question": True, "quality": 5}
        else:
            ok = bool(j.get("supported")) and bool(j.get("answers_question")) and \
                isinstance(j.get("quality"), (int, float)) and j["quality"] >= min_quality
        (kept if ok else rejected).append({**p, "judge": j})
        if not ok:
            drops["judge"] += 1
    _jl_write(f"{SFT_DIR}/{tag}/judged.jsonl", kept)
    _jl_write(f"{SFT_DIR}/{tag}/rejected.jsonl", rejected)
    volume.commit()
    st = {"generated": len(pairs), "after_rules": len(pre), "judge_kept": len(kept),
          "accept_rate_of_generated": round(len(kept) / max(1, len(pairs)), 3),
          "drops": dict(drops), "tok_in": tin, "tok_out": tout, "judge_s": round(t_judge),
          "in_tok_per_s": round(tin / max(t_judge, 1)),
          "est_usd": round((time.time() - t0) / 3600 * GPU_USD_PER_HR, 2),
          "kept_by_task": dict(Counter(p["task"] for p in kept)),
          "samples_kept": [{k: p[k] for k in ("task", "source", "instruction", "response", "judge")}
                           for p in kept[:6]],
          "samples_rejected": [{k: p[k] for k in ("task", "source", "instruction", "response", "judge")}
                               for p in rejected[:6]]}
    return st


@app.local_entrypoint()
def judge(tag: str = "raw"):
    import json
    st = judge_all.remote(tag)
    print(json.dumps(st, indent=1)[:6000])


@app.local_entrypoint()
def pilot(n: int = 90, tag: str = "pilot2"):
    """~n passages x 3 = ~200 pairs. Prints measured throughput, acceptance and samples."""
    import json
    g = generate_all.remote(n, tag)
    print("GENERATE", json.dumps(g))
    j = judge_all.remote(tag)
    print("JUDGE", json.dumps({k: v for k, v in j.items() if not k.startswith("samples")}))
    for name in ("samples_kept", "samples_rejected"):
        print(f"--- {name}")
        for s in j[name]:
            print(json.dumps(s, ensure_ascii=False))


# --------------------------------------------------------------- finalize
def _dedup_pairs(pairs, drops):
    """Dedup on instruction + response. sft_data._dedup keys on the instruction alone, which wrongly
    drops valid pairs whose instruction is generic ("Summarize the passage in one sentence.")."""
    import re

    from datasketch import MinHash, MinHashLSH

    norm = lambda s: re.sub(r"[^a-z0-9 ]", "", s.lower())
    seen, kept = set(), []
    lsh = MinHashLSH(threshold=0.8, num_perm=64)
    for k, p in enumerate(pairs):
        t = norm(p["instruction"] + " " + p["response"])
        if t in seen:
            drops["dup_exact"] += 1
            continue
        toks = t.split()
        m = MinHash(num_perm=64)
        for i in range(max(1, len(toks) - 2)):
            m.update(" ".join(toks[i:i + 3]).encode())
        if lsh.query(m) and p["task"] != "rewrite":
            drops["dup_near"] += 1
            continue
        lsh.insert(str(k), m)
        seen.add(t)
        kept.append(p)
    return kept


@app.function(image=image, volumes=VOLUMES, timeout=60 * 40, memory=16384, cpu=8.0)
def finalize_all(tag: str = "raw", target: int = 10000) -> dict:
    import json
    import random
    from collections import Counter, defaultdict

    import numpy as np
    from sentence_transformers import SentenceTransformer

    volume.reload()
    good = _jl_read(f"{SFT_DIR}/{tag}/judged.jsonl")
    drops = Counter()
    print("judged-kept:", len(good))
    good = _dedup_pairs(good, drops)                      # exact + MinHash on instruction+response
    print("after exact/minhash dedup:", len(good), dict(drops))
    model = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
    E = model.encode([p["instruction"] + " " + p["response"][:300] for p in good], batch_size=128,
                     normalize_embeddings=True, show_progress_bar=False)
    order = sorted(range(len(good)), key=lambda i: -good[i]["judge"].get("quality", 0))
    kept_idx = []
    kept_E = np.empty((len(order), E.shape[1]), dtype=np.float32)
    for i in order:
        n = len(kept_idx)
        if n and float((kept_E[:n] @ E[i]).max()) > 0.93 and good[i]["task"] != "rewrite":
            drops["dup_semantic"] += 1
            continue
        kept_E[n] = E[i]
        kept_idx.append(i)
    good = [good[i] for i in kept_idx]
    Eg = E[kept_idx]
    print("after semantic dedup:", len(good))
    # decontaminate: drop train/val pairs semantically near an eval question
    ev = [i for i, p in enumerate(good) if p["split"] == "eval"]
    if ev:
        EE = Eg[ev]
        keep = []
        for i, p in enumerate(good):
            if p["split"] != "eval" and float((EE @ Eg[i]).max()) > 0.93:
                drops["decontam_eval"] += 1
                continue
            keep.append(p)
        good = keep
    split = defaultdict(list)
    for p in good:
        split[p["split"]].append(p)
    # task quotas on train
    rng = random.Random(5)
    train, shortfall = [], {}
    by_task = defaultdict(list)
    for p in split["train"]:
        by_task[p["task"]].append(p)
    for t, f in TASK_MIX.items():
        pool = sorted(by_task[t], key=lambda p: -p["judge"].get("quality", 0))
        quota = int(target * f)
        train += pool[:quota]
        if len(pool) < quota:
            shortfall[t] = quota - len(pool)
    rng.shuffle(train)
    split["train"] = train
    stats = {}
    for k in ("train", "val", "eval"):
        rows = split[k]
        _jl_write(f"{SFT_DIR}/final_{k}.jsonl", rows)
        stats[k] = {"n": len(rows), "task": dict(Counter(r["task"] for r in rows)),
                    "source": dict(Counter(r["source"] for r in rows))}
    stats["drops"] = dict(drops)
    stats["train_shortfall_vs_quota"] = shortfall
    with open(f"{SFT_DIR}/finalize_stats.json", "w") as fh:
        json.dump(stats, fh, indent=2)
    volume.commit()
    print(json.dumps(stats, indent=1))
    return stats


@app.local_entrypoint()
def finalize(tag: str = "raw", target: int = 10000):
    finalize_all.remote(tag, target)


# --------------------------------------------------------------- tokenize
def _fix_response(r) -> str:
    """Summaries the generator returned as a JSON array of strings become '- ' bullet lines."""
    import json
    t = r["response"].strip()
    if r["task"] == "summarize" and t.startswith("["):
        try:
            v = json.loads(t, strict=False)
        except Exception:
            return t
        if isinstance(v, list) and v and all(isinstance(x, str) for x in v):
            return "\n".join("- " + x.strip() for x in v)
    return t


TEMPLATE_PROMPT = "### Passage:\n{passage}\n\n### Question:\n{instruction}\n\n### Answer:\n"


@app.function(image=image, volumes=VOLUMES, timeout=60 * 20)
def tokenize_free() -> dict:
    """Plain-text template (no new special tokens), EOS appended, loss on answer tokens only."""
    import json

    import numpy as np
    from tokenizers import Tokenizer

    volume.reload()
    tok = Tokenizer.from_file(TOK_PATH)
    eos, pad = tok.token_to_id("<|eos|>"), tok.token_to_id("<|pad|>")
    assert (eos, pad) == (1, 2), (eos, pad)
    L = config.SEQ_LEN
    stats = {}
    import os
    os.makedirs(f"{SFT_DIR}/tokenized", exist_ok=True)
    for split in ("train", "val", "eval"):
        rows = _jl_read(f"{SFT_DIR}/final_{split}.jsonl")
        X = np.full((len(rows), L), pad, dtype=np.uint16)
        Y = np.full((len(rows), L), -100, dtype=np.int32)
        lens, dropped, k = [], 0, 0
        for r in rows:
            p = tok.encode(TEMPLATE_PROMPT.format(passage=r["passage"], instruction=r["instruction"])).ids
            a = tok.encode(_fix_response(r)).ids + [eos]
            if len(p) + len(a) > L:
                dropped += 1
                continue
            seq = p + a
            X[k, :len(seq)] = seq
            Y[k, len(p):len(seq)] = a
            lens.append(len(seq))
            k += 1
        np.save(f"{SFT_DIR}/tokenized/{split}_x.npy", X[:k])
        np.save(f"{SFT_DIR}/tokenized/{split}_y.npy", Y[:k])
        stats[split] = {"examples": k, "dropped_too_long": dropped, "total_tokens": int(sum(lens)),
                        "loss_tokens": int((Y[:k] != -100).sum()),
                        "mean_len": round(float(np.mean(lens)), 1) if lens else 0,
                        "p95_len": int(np.percentile(lens, 95)) if lens else 0,
                        "max_len": max(lens) if lens else 0}
        print(split, stats[split])
    with open(f"{SFT_DIR}/tokenized/stats.json", "w") as fh:
        json.dump({"template": TEMPLATE_PROMPT + "{response}<|eos|>", "seq_len": L, **stats}, fh, indent=2)
    volume.commit()
    return stats


@app.local_entrypoint()
def tokenize():
    tokenize_free.remote()


# ------------------------------------------------------------- fine-tune
@app.function(image=image, volumes=VOLUMES, gpu=GPU, timeout=60 * 90)
def finetune(base_model: str = f"{config.CKPT_DIR}/continued_epoch11", out_name: str = "sft_epoch11",
             epochs: int = 3, lr: float = 2e-5, micro: int = 16, accum: int = 2,
             eval_every: int = 156, patience: int = 3, n_gen: int = 100, seed: int = 1337,
             max_steps: int = 0) -> dict:
    """Full fine-tune on one GPU. Loss on answer tokens only (labels are -100 elsewhere)."""
    import copy
    import glob
    import json
    import math
    import os
    import random
    import shutil
    import time

    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, LlamaForCausalLM

    volume.reload()
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    T = f"{SFT_DIR}/tokenized"
    dev = "cuda"
    PAD = 2
    Xtr, Ytr = np.load(f"{T}/train_x.npy"), np.load(f"{T}/train_y.npy")
    Xva, Yva = np.load(f"{T}/val_x.npy"), np.load(f"{T}/val_y.npy")
    Xev, Yev = np.load(f"{T}/eval_x.npy"), np.load(f"{T}/eval_y.npy")
    model = LlamaForCausalLM.from_pretrained(base_model, torch_dtype=torch.float32).to(dev)
    tok = AutoTokenizer.from_pretrained(base_model)
    tok.padding_side = "left"

    def batch(X, Y, idx):
        x = torch.from_numpy(X[idx].astype(np.int64))
        y = torch.from_numpy(Y[idx].astype(np.int64))
        m = x != PAD
        L = int(m.sum(1).max())
        return x[:, :L].to(dev), y[:, :L].to(dev), m[:, :L].to(dev)

    @torch.no_grad()
    def evaluate(X, Y):
        model.eval()
        order = np.argsort((X != PAD).sum(1))
        tot, n = 0.0, 0
        for s in range(0, len(X), 32):
            x, y, m = batch(X, Y, order[s:s + 32])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(input_ids=x, attention_mask=m).logits
            tot += F.cross_entropy(lg[:, :-1].float().reshape(-1, lg.size(-1)), y[:, 1:].reshape(-1),
                                   ignore_index=-100, reduction="sum").item()
            n += int((y[:, 1:] != -100).sum())
        model.train()
        return tot / n

    eval_rows = _jl_read(f"{SFT_DIR}/final_eval.jsonl")
    pick = random.Random(0).sample(range(len(eval_rows)), min(n_gen, len(eval_rows)))

    def generate():
        model.eval()
        outs = []
        prompts = [TEMPLATE_PROMPT.format(passage=eval_rows[i]["passage"],
                                          instruction=eval_rows[i]["instruction"]) for i in pick]
        for s in range(0, len(prompts), 20):
            enc = tok(prompts[s:s + 20], return_tensors="pt", padding=True,
                      add_special_tokens=False).to(dev)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                o = model.generate(**enc, max_new_tokens=160, do_sample=False, eos_token_id=1,
                                   pad_token_id=PAD)
            outs += [tok.decode(r, skip_special_tokens=True).strip() for r in o[:, enc.input_ids.shape[1]:]]
        model.train()
        return outs

    # ---- before fine-tuning
    pre = {"val_loss": evaluate(Xva, Yva), "eval_loss": evaluate(Xev, Yev)}
    print("BEFORE", pre, flush=True)
    gen_before = generate()

    steps_per_epoch = len(Xtr) // (micro * accum)
    total = max_steps or steps_per_epoch * epochs
    warm = max(1, int(0.03 * total))
    dec = [p for p in model.parameters() if p.dim() >= 2]
    nodec = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": dec, "weight_decay": 0.01}, {"params": nodec, "weight_decay": 0.0}],
                            lr=lr, betas=(0.9, 0.95), fused=True)

    def lr_at(s):
        if s < warm:
            return lr * (s + 1) / warm
        p = (s - warm) / max(1, total - warm)
        return 0.1 * lr + 0.5 * 0.9 * lr * (1 + math.cos(math.pi * min(1.0, p)))

    rng = np.random.default_rng(seed)
    orders = [rng.permutation(len(Xtr)) for _ in range(epochs + 1)]
    best, best_state, bad, hist, log = float("inf"), None, 0, [], []
    t0 = time.time()
    tokens_seen = 0
    print(f"steps/epoch={steps_per_epoch} total={total} warmup={warm}", flush=True)
    model.train()
    for step in range(total):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        ep, off = divmod(step, steps_per_epoch)
        base_i = off * micro * accum
        lsum, ntok = 0.0, 0
        n_tgt = 0
        chunks = []
        for a in range(accum):
            idx = orders[ep][base_i + a * micro: base_i + (a + 1) * micro]
            chunks.append(batch(Xtr, Ytr, idx))
            n_tgt += int((chunks[-1][1][:, 1:] != -100).sum())
        for x, y, m in chunks:                            # token-weighted loss over the whole batch
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(input_ids=x, attention_mask=m).logits
            loss = F.cross_entropy(lg[:, :-1].float().reshape(-1, lg.size(-1)), y[:, 1:].reshape(-1),
                                   ignore_index=-100, reduction="sum") / n_tgt
            loss.backward()
            lsum += loss.item()
            tokens_seen += int(m.sum())
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if (step + 1) % 20 == 0:
            rec = {"step": step + 1, "epoch": round((step + 1) / steps_per_epoch, 2), "loss": round(lsum, 4),
                   "lr": lr_at(step), "grad_norm": round(float(gn), 3),
                   "tok_per_s": round(tokens_seen / (time.time() - t0))}
            print(json.dumps(rec), flush=True)
            log.append(rec)
        if (step + 1) % eval_every == 0 or step + 1 == total:
            v = evaluate(Xva, Yva)
            hist.append({"step": step + 1, "val_loss": v})
            print(f"EVAL step={step + 1} val_loss={v:.4f}", flush=True)
            if v < best:
                best, bad = v, 0
                best_state = {k: t.detach().to("cpu", copy=True) for k, t in model.state_dict().items()}
                best_step = step + 1
            else:
                bad += 1
                if bad >= patience:
                    print("early stop", flush=True)
                    break
    train_s = time.time() - t0
    model.load_state_dict(best_state)
    post = {"val_loss": evaluate(Xva, Yva), "eval_loss": evaluate(Xev, Yev), "best_step": best_step}
    print("AFTER", post, flush=True)
    gen_after = generate()

    out = f"{config.CKPT_DIR}/{out_name}"
    os.makedirs(out, exist_ok=True)
    model.config.bos_token_id, model.config.eos_token_id, model.config.pad_token_id = 0, 1, 2
    model.save_pretrained(out, safe_serialization=True)
    for f in glob.glob(f"{base_model}/*token*") + glob.glob(f"{base_model}/special_tokens_map.json"):
        shutil.copy(f, out)
    rows = [{"i": i, "task": eval_rows[i]["task"], "passage": eval_rows[i]["passage"],
             "instruction": eval_rows[i]["instruction"], "reference": eval_rows[i]["response"],
             "base": b, "sft": a} for i, b, a in zip(pick, gen_before, gen_after)]
    _jl_write(f"{SFT_DIR}/eval_generations.jsonl", rows)
    summary = {"before": pre, "after": post, "val_history": hist, "train_seconds": round(train_s),
               "tokens_trained": tokens_seen, "steps_run": step + 1, "lr": lr, "epochs": epochs,
               "est_usd": round(train_s / 3600 * GPU_USD_PER_HR, 2), "base_model": base_model}
    with open(f"{out}/sft_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    _jl_write(f"{SFT_DIR}/sft_train_log.jsonl", log)
    volume.commit()
    print("SFT_SUMMARY", json.dumps(summary), flush=True)
    return summary


@app.function(image=image, volumes=VOLUMES, gpu=GPU, timeout=60 * 30)
def judge_generations() -> dict:
    """Judge base vs fine-tuned answers on the same eval prompts (Phi-3.5-mini, temperature 0)."""
    from collections import defaultdict

    volume.reload()
    rows = _jl_read(f"{SFT_DIR}/eval_generations.jsonl")
    llm = _load_llm(JUDGE_MODEL)
    res = {"base": defaultdict(lambda: [0, 0]), "sft": defaultdict(lambda: [0, 0])}
    for who in ("base", "sft"):
        todo = [r for r in rows if r["task"] != "unanswerable"]
        msgs = [[{"role": "user", "content": base.JUDGE_PROMPT.format(
            passage=r["passage"], instruction=r["instruction"], response=r[who] or "(empty)")}] for r in todo]
        texts, _, _ = _chat(llm, msgs, temperature=0.0, max_tokens=120)
        for r, tx in zip(todo, texts):
            j = _parse_obj(tx) or {}
            ok = bool(j.get("supported")) and bool(j.get("answers_question")) and \
                isinstance(j.get("quality"), (int, float)) and j["quality"] >= 4
            res[who][r["task"]][0] += int(ok)
            res[who][r["task"]][1] += 1
        for r in rows:
            if r["task"] == "unanswerable":               # correct = says the passage does not state it
                res[who]["unanswerable"][0] += int(bool(SAYS_NOT_STATED.search(r[who].lower())))
                res[who]["unanswerable"][1] += 1
    out = {who: {t: {"correct": c, "n": n, "rate": round(c / n, 3)} for t, (c, n) in d.items()}
           for who, d in res.items()}
    for who in out:
        c = sum(v["correct"] for v in out[who].values())
        n = sum(v["n"] for v in out[who].values())
        out[who]["ALL"] = {"correct": c, "n": n, "rate": round(c / max(1, n), 3)}
    print("JUDGE_GEN", out)
    return out


@app.local_entrypoint()
def sft(max_steps: int = 0, epochs: int = 3):
    import json
    s = finetune.remote(max_steps=max_steps, epochs=epochs)
    print("SFT_SUMMARY", json.dumps(s))
    if not max_steps:
        print("JUDGE_GEN", json.dumps(judge_generations.remote()))

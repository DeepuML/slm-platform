"""Phase 1 (fine-tuning): build, judge, dedup and tokenize the Q&A SFT dataset.

Stages (each a Modal local_entrypoint, run in order):
  sample    sample passages from the decontaminated corpus on the volume
  generate  Gemini 2.5 Flash writes grounded Q&A per passage (parallel workers)
  judge     Gemini judges each pair against its passage; rule filters; dedup
  tokenize  render chat template with the HF tokenizer, mask loss to assistant
"""

from __future__ import annotations

import modal

import config

app = modal.App("slm-sft-data")
volume = modal.Volume.from_name(config.VOLUME_NAME, create_if_missing=True)
VOLUMES = {config.DATA_ROOT: volume}

SFT_DIR = f"{config.DATA_ROOT}/sft"
HF_TOK_REPO = "thesreedath/slm-125m-base"
GEMINI_MODEL = "gemini-2.5-flash"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("google-genai>=1.30.0", "datasketch==1.6.5", "numpy==1.26.4",
                 "transformers==4.46.3", "huggingface_hub==0.34.4")
    .add_local_python_source("config")
)
gemini_secret = modal.Secret.from_name("gemini-key")

# Target mix of task types (sums to 1.0).
TASK_MIX = {"qa": 0.45, "extract": 0.20, "summarize": 0.15,
            "rewrite": 0.10, "unanswerable": 0.10}
SOURCE_MIX = {"case-law": 0.40, "sec": 0.40, "fineweb-edu": 0.20}
PASSAGE_CHARS = (900, 2200)  # ~225-550 tokens, leaves room for the answer in 1024

TASK_PROMPTS = {
    "qa": ("Write {n} DIVERSE question-answer pairs about this passage. Vary the question "
           "type (who/what/when/how much/why/which/conditions/obligations/comparisons). "
           "Every answer must be fully supported by the passage, stated in 1-4 sentences."),
    "extract": ("Write {n} extraction/classification tasks about this passage. The "
                "instruction asks to pull out specific facts (parties, amounts, dates, "
                "obligations, holding, clause type) or to classify something, optionally "
                "as JSON. The answer must contain only information present in the passage."),
    "summarize": ("Write {n} summarization tasks about this passage (e.g. one-sentence "
                  "summary, 3 bullet points, key risks, key holding). Vary the requested "
                  "format. Answers must only use information in the passage."),
    "rewrite": ("Write {n} rewriting tasks about this passage, such as rewriting a "
                "sentence or the whole excerpt in plain English, or for a non-lawyer. "
                "Put the exact text to rewrite inside the instruction. The rewrite must "
                "preserve meaning and add no new facts."),
    "unanswerable": ("Write {n} questions that sound relevant to this passage but CANNOT be "
                     "answered from it (the information is genuinely absent). The answer "
                     "must politely say the passage does not state this, and may briefly say "
                     "what the passage does cover."),
}

GEN_SYSTEM = (
    "You create high-quality supervised fine-tuning data for a small legal/financial "
    "language model. You are given a passage. Output JSON only. Each item has "
    "'instruction' (a self-contained user request; the passage itself will be shown to the "
    "model as context, so do not say 'in the text above' ambiguously, say 'according to the "
    "passage') and 'response'. Never invent facts that are not in the passage. Do not give "
    "legal advice. Keep every response under 120 words.")

JUDGE_PROMPT = """You are a strict reviewer of fine-tuning data. Given a PASSAGE, a user
INSTRUCTION and a RESPONSE, decide whether the response is correct.
Criteria: (1) every claim in the response is supported by the passage (for 'unanswerable'
tasks the response must correctly say the passage does not contain the answer, and it
really must not); (2) it answers what was asked; (3) it is clear and well-formed.
Return JSON: {{"supported": true|false, "answers_question": true|false, "quality": 1-5,
"reason": "<10 words"}}.

PASSAGE:
{passage}

INSTRUCTION:
{instruction}

RESPONSE:
{response}"""


def _pick_task(rng) -> str:
    return rng.choices(list(TASK_MIX), weights=list(TASK_MIX.values()))[0]


# ----------------------------------------------------------------- sample
@app.function(image=image, volumes=VOLUMES, timeout=60 * 30, memory=8192)
def sample_passages(n_passages: int = 5600, seed: int = 7) -> dict:
    import glob
    import json
    import os
    import random
    import re

    rng = random.Random(seed)
    volume.reload()
    out = []
    seen = set()
    sent_split = re.compile(r"(?<=[.!?])\s+")
    for src, frac in SOURCE_MIX.items():
        want = int(n_passages * frac)
        files = sorted(glob.glob(f"{config.CORPUS_DIR}/{src}/*.txt"))
        per_file = want // len(files) + 1
        got = 0
        for fp in files:
            lines = []
            with open(fp, encoding="utf-8") as fh:
                for i, line in enumerate(fh):
                    if rng.random() < (0.2 if src == "sec" else 0.03):  # thinning
                        lines.append(line.rstrip("\n"))
            rng.shuffle(lines)
            taken = 0
            for doc in lines:
                sents = sent_split.split(doc)
                if len(sents) < 6:
                    continue
                start = rng.randrange(0, max(1, len(sents) - 4))
                target = rng.randint(*PASSAGE_CHARS)
                buf, j = "", start
                while j < len(sents) and len(buf) < target:
                    buf += sents[j] + " "
                    j += 1
                buf = buf.strip()
                if len(buf) < PASSAGE_CHARS[0]:
                    continue
                key = buf[:200]
                if key in seen:
                    continue
                seen.add(key)
                out.append({"id": f"{src}-{len(out):05d}", "source": src,
                            "task": _pick_task(rng), "passage": buf})
                taken += 1
                got += 1
                if taken >= per_file or got >= want:
                    break
            if got >= want:
                break
    rng.shuffle(out)
    os.makedirs(SFT_DIR, exist_ok=True)
    with open(f"{SFT_DIR}/passages.jsonl", "w", encoding="utf-8") as fh:
        for r in out:
            fh.write(json.dumps(r) + "\n")
    volume.commit()
    from collections import Counter
    stats = {"n": len(out), "sources": Counter(r["source"] for r in out),
             "tasks": Counter(r["task"] for r in out)}
    print(stats)
    return {k: (dict(v) if hasattr(v, "items") else v) for k, v in stats.items()}


@app.local_entrypoint()
def sample(n_passages: int = 5600):
    sample_passages.remote(n_passages)


# --------------------------------------------------------------- generate
def _gemini_client():
    import os

    from google import genai
    return genai.Client(api_key=os.environ["GEMINI_API_KEY"])


def _call_json(client, prompt: str, system: str | None, schema, max_out: int = 2048,
               temperature: float = 0.9):
    """One Gemini call, JSON out, thinking disabled. Returns (parsed, in_tok, out_tok)."""
    import json
    import time

    from google.genai import types

    cfg = types.GenerateContentConfig(
        system_instruction=system, temperature=temperature, max_output_tokens=max_out,
        response_mime_type="application/json", response_schema=schema,
        thinking_config=types.ThinkingConfig(thinking_budget=0))
    for attempt in range(6):
        try:
            r = client.models.generate_content(model=GEMINI_MODEL, contents=prompt, config=cfg)
            um = r.usage_metadata
            return (json.loads(r.text), um.prompt_token_count or 0,
                    um.candidates_token_count or 0)
        except Exception as e:  # rate limit / transient / bad JSON
            time.sleep(min(30, 2 ** attempt))
            last = e
    print("gemini failed:", repr(last)[:200])
    return None, 0, 0


@app.function(image=image, volumes=VOLUMES, secrets=[gemini_secret], timeout=60 * 40)
def generate_batch(rows: list[dict], pairs_per_passage: int = 3, threads: int = 16) -> dict:
    from concurrent.futures import ThreadPoolExecutor

    client = _gemini_client()
    schema = {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
        "instruction": {"type": "STRING"}, "response": {"type": "STRING"}},
        "required": ["instruction", "response"]}}

    def work(row):
        n = 2 if row["task"] in ("rewrite", "unanswerable") else pairs_per_passage
        prompt = (TASK_PROMPTS[row["task"]].format(n=n) +
                  f"\n\nPASSAGE:\n{row['passage']}")
        res, i, o = _call_json(client, prompt, GEN_SYSTEM, schema)
        pairs = []
        for p in (res or []):
            if isinstance(p, dict) and p.get("instruction") and p.get("response"):
                pairs.append({"id": row["id"], "source": row["source"], "task": row["task"],
                              "passage": row["passage"],
                              "instruction": p["instruction"].strip(),
                              "response": p["response"].strip()})
        return pairs, i, o

    out, tin, tout = [], 0, 0
    with ThreadPoolExecutor(threads) as ex:
        for pairs, i, o in ex.map(work, rows):
            out += pairs
            tin += i
            tout += o
    print(f"generated {len(out)} pairs from {len(rows)} passages tok_in={tin} tok_out={tout}")
    return {"pairs": out, "tok_in": tin, "tok_out": tout}


@app.local_entrypoint()
def generate(limit: int = 0, per_worker: int = 60, out: str = "raw_pairs"):
    import json
    rows = _read_volume_jsonl("passages.jsonl")
    if limit:
        rows = rows[:limit]
    chunks = [rows[i:i + per_worker] for i in range(0, len(rows), per_worker)]
    print(f"{len(rows)} passages -> {len(chunks)} parallel workers")
    pairs, tin, tout = [], 0, 0
    for r in generate_batch.map(chunks):
        pairs += r["pairs"]
        tin += r["tok_in"]
        tout += r["tok_out"]
    cost = tin / 1e6 * 0.30 + tout / 1e6 * 2.50
    print(f"RAW pairs={len(pairs)} in={tin:,} out={tout:,} est_cost=${cost:.2f}")
    _write_volume_jsonl.remote(f"{out}.jsonl", pairs)


# ------------------------------------------------------------------ judge
@app.function(image=image, volumes=VOLUMES, secrets=[gemini_secret], timeout=60 * 40)
def judge_batch(pairs: list[dict], threads: int = 24) -> dict:
    from concurrent.futures import ThreadPoolExecutor

    client = _gemini_client()
    schema = {"type": "OBJECT", "properties": {
        "supported": {"type": "BOOLEAN"}, "answers_question": {"type": "BOOLEAN"},
        "quality": {"type": "INTEGER"}, "reason": {"type": "STRING"}},
        "required": ["supported", "answers_question", "quality"]}

    def work(p):
        prompt = JUDGE_PROMPT.format(passage=p["passage"], instruction=p["instruction"],
                                     response=p["response"])
        res, i, o = _call_json(client, prompt, None, schema, max_out=256, temperature=0.0)
        return {**p, "judge": res}, i, o

    out, tin, tout = [], 0, 0
    with ThreadPoolExecutor(threads) as ex:
        for p, i, o in ex.map(work, pairs):
            out.append(p)
            tin += i
            tout += o
    return {"pairs": out, "tok_in": tin, "tok_out": tout}


def _rule_ok(p: dict) -> str | None:
    """Cheap format/length filters. Returns a drop reason or None."""
    ins, rsp = p["instruction"], p["response"]
    if len(ins) < 15:
        return "short_instruction"
    if len(rsp) < 15:
        return "short_response"
    if len(rsp.split()) > 160:
        return "long_response"
    if rsp.rstrip()[-1] not in ".!?)]}\"'%`" and not rsp.rstrip().endswith(("}", "]")):
        return "truncated"
    low = rsp.lower()
    if "as an ai" in low or "the text above" in low:
        return "boilerplate"
    return None


@app.local_entrypoint()
def judge(inp: str = "raw_pairs", per_worker: int = 400, min_quality: int = 4,
          final_train: int = 10000, val: int = 500, evalset: int = 300):
    import json
    import random
    from collections import Counter

    pairs = _read_volume_jsonl(f"{inp}.jsonl")
    drops = Counter()
    pre = []
    for p in pairs:
        r = _rule_ok(p)
        if r:
            drops[r] += 1
        else:
            pre.append(p)
    print(f"rule filters: {len(pairs)} -> {len(pre)}  drops={dict(drops)}")

    # LLM judge, parallel
    chunks = [pre[i:i + per_worker] for i in range(0, len(pre), per_worker)]
    judged, tin, tout = [], 0, 0
    for r in judge_batch.map(chunks):
        judged += r["pairs"]
        tin += r["tok_in"]
        tout += r["tok_out"]
    print(f"judge cost ~${tin/1e6*0.30 + tout/1e6*2.50:.2f}")
    good = []
    for p in judged:
        j = p.get("judge") or {}
        if j.get("supported") and j.get("answers_question") and j.get("quality", 0) >= min_quality:
            good.append(p)
        else:
            drops["judge"] += 1
    print(f"judge: {len(judged)} -> {len(good)}")

    # dedup (exact + near-dup on instruction and on response)
    good = _dedup(good, drops)
    print(f"after dedup: {len(good)}  total drops={dict(drops)}")

    # split BY PASSAGE so train/val/eval never share a passage
    random.Random(3).shuffle(good)
    ids = sorted({p["id"] for p in good})
    random.Random(3).shuffle(ids)
    n_ids = len(ids)
    eval_ids = set(ids[: int(n_ids * evalset / max(1, len(good)))])
    val_ids = set(ids[len(eval_ids): len(eval_ids) + int(n_ids * val / max(1, len(good)))])
    split = {"train": [], "val": [], "eval": []}
    for p in good:
        k = "eval" if p["id"] in eval_ids else "val" if p["id"] in val_ids else "train"
        split[k].append(p)
    split["train"] = split["train"][:final_train]
    for k, v in split.items():
        print(f"{k}: {len(v)}  tasks={dict(Counter(x['task'] for x in v))} "
              f"sources={dict(Counter(x['source'] for x in v))}")
        _write_volume_jsonl.remote(f"final_{k}.jsonl", v)


def _dedup(pairs: list[dict], drops) -> list[dict]:
    import re

    from datasketch import MinHash, MinHashLSH

    norm = lambda s: re.sub(r"[^a-z0-9 ]", "", s.lower())
    seen_q, kept = set(), []
    lsh = MinHashLSH(threshold=0.7, num_perm=64)
    for k, p in enumerate(pairs):
        q = norm(p["instruction"])
        if q in seen_q:
            drops["dup_exact"] += 1
            continue
        toks = q.split()
        sh = {" ".join(toks[i:i + 3]) for i in range(max(1, len(toks) - 2))}
        m = MinHash(num_perm=64)
        for s in sh:
            m.update(s.encode())
        if lsh.query(m) and p["task"] != "rewrite":  # rewrite instrs embed unique text
            drops["dup_near"] += 1
            continue
        lsh.insert(str(k), m)
        seen_q.add(q)
        kept.append(p)
    return kept


# --------------------------------------------------------------- tokenize
@app.function(image=image, volumes=VOLUMES, timeout=60 * 20)
def tokenize_sft() -> dict:
    """Render chat format with the HF tokenizer; loss only on assistant tokens."""
    import json
    import os

    import numpy as np
    from huggingface_hub import hf_hub_download
    from transformers import PreTrainedTokenizerFast

    volume.reload()
    path = hf_hub_download(HF_TOK_REPO, "tokenizer.json", local_dir="/root/hf_tok")
    tok = PreTrainedTokenizerFast(tokenizer_file=path)
    ids = {n: tok.convert_tokens_to_ids(f"<|{n}|>")
           for n in ("bos", "eos", "pad", "user", "assistant", "system")}
    print("special ids:", ids)
    assert ids["bos"] == 0 and ids["eos"] == 1 and ids["pad"] == 2
    SYS = ("You are a careful legal and financial assistant. Answer using only the "
           "provided passage.")
    L = config.SEQ_LEN
    stats = {}
    for split in ("train", "val", "eval"):
        rows = _read_jsonl_local(f"{SFT_DIR}/final_{split}.jsonl")
        X = np.full((len(rows), L), ids["pad"], dtype=np.uint16)
        Y = np.full((len(rows), L), -100, dtype=np.int32)
        lens, dropped = [], 0
        k = 0
        for r in rows:
            ctx = f"Passage:\n{r['passage']}\n\nInstruction: {r['instruction']}"
            p_ids = ([ids["bos"], ids["system"]] + tok.encode(SYS, add_special_tokens=False)
                     + [ids["user"]] + tok.encode(ctx, add_special_tokens=False)
                     + [ids["assistant"]])
            a_ids = tok.encode(r["response"], add_special_tokens=False) + [ids["eos"]]
            seq = p_ids + a_ids
            if len(seq) > L:
                dropped += 1
                continue
            X[k, :len(seq)] = seq
            Y[k, len(p_ids):len(seq)] = a_ids
            lens.append(len(seq))
            k += 1
        X, Y = X[:k], Y[:k]
        np.save(f"{SFT_DIR}/{split}_x.npy", X)
        np.save(f"{SFT_DIR}/{split}_y.npy", Y)
        stats[split] = {"examples": k, "dropped_too_long": dropped,
                        "total_tokens": int(sum(lens)),
                        "loss_tokens": int((Y != -100).sum()),
                        "mean_len": float(np.mean(lens)), "max_len": int(max(lens))}
        print(split, stats[split])
    with open(f"{SFT_DIR}/tokenize_stats.json", "w") as fh:
        json.dump({"special_ids": ids, "seq_len": L, **stats}, fh, indent=2)
    volume.commit()
    return stats


@app.local_entrypoint()
def tokenize():
    tokenize_sft.remote()


# ----------------------------------------------------------------- helpers
def _read_jsonl_local(path: str) -> list[dict]:
    import json
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


@app.function(image=image, volumes=VOLUMES)
def _read_vol(name: str) -> list[dict]:
    volume.reload()
    return _read_jsonl_local(f"{SFT_DIR}/{name}")


@app.function(image=image, volumes=VOLUMES)
def _write_volume_jsonl(name: str, rows: list[dict]) -> int:
    import json
    import os
    os.makedirs(SFT_DIR, exist_ok=True)
    with open(f"{SFT_DIR}/{name}", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    volume.commit()
    print(f"wrote {len(rows)} rows -> {SFT_DIR}/{name}")
    return len(rows)


def _read_volume_jsonl(name: str) -> list[dict]:
    return _read_vol.remote(name)

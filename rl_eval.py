"""RLAIF step 3: compare SFT vs DPO (and later PPO) checkpoints on the same 100 held-out eval questions.

  modal run rl_eval.py::compare --tags "dpo/run1,dpo/lr2e-6,dpo/lr5e-6"

Same questions as sft_eval.py (20 per task, seed 7, from final_eval.jsonl; never used for pairs/training).
Judge = Phi-3.5-mini, which did NOT build the preference labels (Qwen did), so this is not grading its own homework.
  * pass rate (same criteria as sft_eval.py)
  * win rate vs SFT: pairwise judged in both orders; win = wins both, loss = loses both, else tie
  * finished rate, mean words, F1 vs reference
"""

from __future__ import annotations

import modal

import config
import sft_data as base_data

app = modal.App("slm-rl-eval")
volume = modal.Volume.from_name(config.VOLUME_NAME, create_if_missing=True)
hf_cache = modal.Volume.from_name("slm-hf-cache", create_if_missing=True)
VOLUMES = {config.DATA_ROOT: volume, "/hf_cache": hf_cache}

SFT_DIR = f"{config.DATA_ROOT}/sft_free"
TOK_PATH = f"{config.DATA_ROOT}/tokenizer_sredhat/tokenizer.json"
SFT_CKPT = f"{config.CKPT_DIR}/sft/run1/best"
RL_CKPT = f"{config.CKPT_DIR}/rl"
JUDGE_MODEL = "microsoft/Phi-3.5-mini-instruct"
TASKS = ("qa", "extract", "summarize", "rewrite", "unanswerable")
TEMPLATE = "### Passage:\n{passage}\n\n### Question:\n{instruction}\n\n### Answer:\n"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm", "sentence-transformers", "datasketch==1.6.5", "tokenizers", "numpy")
    .env({"HF_HOME": "/hf_cache"})
    .add_local_python_source("config", "sft_data", "rl_common")
)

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

SAYS_NOT_STATED = __import__("re").compile(
    r"(does not|doesn't|do not|not)\s+(explicitly\s+)?(state|provide|mention|specify|say|contain|"
    r"include|address|indicate|describe|discuss|identify|report|disclose|give)"
    r"|no information|not (stated|mentioned|specified|provided)")


def _obj(text):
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


@app.function(image=image, volumes=VOLUMES, gpu="A10G", timeout=60 * 60)
def compare_models(tags: str = "dpo/run1", per_task: int = 20, seed: int = 7, max_new: int = 160,
                   judge: str = JUDGE_MODEL, out_name: str = "compare_results") -> dict:
    import gc
    import json
    import random
    import time
    from collections import defaultdict

    import torch
    from transformers import LlamaForCausalLM, PreTrainedTokenizerFast

    volume.reload()
    t0 = time.time()
    models = {"sft": SFT_CKPT}
    bon = {}
    for t in [x.strip() for x in tags.split(",") if x.strip()]:
        if t.startswith("bon"):                      # best-of-N from the SFT model ranked by a reward model: "bon8@rm2"
            n_, rmt = t[3:].split("@")
            bon[t] = (int(n_), rmt)
            models[t] = SFT_CKPT
        else:
            models[t] = f"{RL_CKPT}/{t}"
    tok = PreTrainedTokenizerFast(tokenizer_file=TOK_PATH, bos_token="<|bos|>", eos_token="<|eos|>",
                                  pad_token="<|pad|>", unk_token="<|unk|>")
    tok.padding_side = "left"
    rows = [json.loads(l) for l in open(f"{SFT_DIR}/final_eval.jsonl", encoding="utf-8") if l.strip()]
    rng, by = random.Random(seed), defaultdict(list)
    for r in rows:
        by[r["task"]].append(r)
    sel = []
    for t in TASKS:
        rng.shuffle(by[t])
        sel += by[t][:per_task]
    prompts = [TEMPLATE.format(passage=r["passage"], instruction=r["instruction"]) for r in sel]

    gens = {}
    for name, path in models.items():
        m = LlamaForCausalLM.from_pretrained(path, torch_dtype=torch.float32).cuda().eval()
        outs = []
        if name in bon:
            import rl_common as C
            n_, rmt = bon[name]
            rm, mu, sd = C.load_rm(f"{RL_CKPT}/rm/{rmt}", SFT_CKPT)
            rm = rm.cuda().eval()
            torch.manual_seed(seed)
            for i in range(len(prompts)):
                enc = tok([prompts[i]], return_tensors="pt", add_special_tokens=False).to("cuda")
                mx = max(8, min(max_new, 1020 - enc.input_ids.shape[1]))
                with torch.no_grad():
                    g = m.generate(**enc, max_new_tokens=mx, do_sample=True, temperature=0.8, top_p=0.95,
                                   num_return_sequences=n_, eos_token_id=1, pad_token_id=2)
                cs = []
                for row in g[:, enc.input_ids.shape[1]:].tolist():
                    fin = 1 in row
                    ids = row[:row.index(1)] if fin else row
                    cs.append((tok.decode(ids, skip_special_tokens=True).strip(), fin))
                seqs = [C.encode(tok, prompts[i], a, f)[0] for a, f in cs]
                x_, att_ = C.pad_batch(seqs)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    sc = ((rm(x_.cuda(), att_.cuda()).float() - mu) / sd).tolist()
                sc = [s_ + 0.5 * C.prog_reward(sel[i]["task"], sel[i]["passage"], a) / 3.0 - (0 if f else 1.0)
                      for s_, (a, f) in zip(sc, cs)]
                outs.append(cs[max(range(len(cs)), key=lambda k: sc[k])])
            gens[name] = outs
            del m, rm
            gc.collect(); torch.cuda.empty_cache()
            print(f"generated {name}", flush=True)
            continue
        with torch.no_grad():
            for i in range(0, len(prompts), 10):
                enc = tok(prompts[i:i + 10], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                mx = max(8, min(max_new, 1020 - enc.input_ids.shape[1]))
                o = m.generate(**enc, max_new_tokens=mx, do_sample=False, eos_token_id=1, pad_token_id=2)
                for row in o[:, enc.input_ids.shape[1]:]:
                    ids = row.tolist()
                    fin = 1 in ids
                    if fin:
                        ids = ids[:ids.index(1)]
                    outs.append((tok.decode(ids, skip_special_tokens=True).strip(), fin))
        gens[name] = outs
        del m
        gc.collect()
        torch.cuda.empty_cache()
        print(f"generated {name}", flush=True)

    from vllm import LLM, SamplingParams
    llm = LLM(model=judge, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.85)
    ctok = llm.get_tokenizer()

    def run(msgs, mt):
        ps = [ctok.apply_chat_template([{"role": "user", "content": m}], tokenize=False, add_generation_prompt=True)
              for m in msgs]
        return [o.outputs[0].text for o in llm.generate(ps, SamplingParams(temperature=0.0, max_tokens=mt))]

    # pointwise pass
    jobs, msgs = [], []
    for name in models:
        for i, (ans, _) in enumerate(gens[name]):
            if sel[i]["task"] == "unanswerable" or not ans:
                continue
            jobs.append((name, i))
            msgs.append(base_data.JUDGE_PROMPT.format(passage=sel[i]["passage"], instruction=sel[i]["instruction"],
                                                      response=ans))
    verdict = {}
    for (name, i), o in zip(jobs, run(msgs, 120)):
        j = _obj(o)
        verdict[(name, i)] = bool(j.get("supported")) and bool(j.get("answers_question")) and \
            isinstance(j.get("quality"), (int, float)) and j["quality"] >= 4

    summary = {}
    for name in models:
        per = defaultdict(lambda: {"n": 0, "pass": 0, "f1": 0.0, "fin": 0, "words": 0})
        for i, (ans, fin) in enumerate(gens[name]):
            t = sel[i]["task"]
            ok = (bool(ans) and bool(SAYS_NOT_STATED.search(ans.lower()))) if t == "unanswerable" \
                else verdict.get((name, i), False)
            for k in (t, "ALL"):
                d = per[k]
                d["n"] += 1
                d["pass"] += int(ok)
                d["f1"] += _f1(ans, sel[i]["response"])
                d["fin"] += int(fin)
                d["words"] += len(ans.split())
        summary[name] = {t: {"pass_rate": round(d["pass"] / d["n"], 3), "f1": round(d["f1"] / d["n"], 3),
                             "finished": round(d["fin"] / d["n"], 3), "words": round(d["words"] / d["n"], 1)}
                         for t, d in per.items()}

    # pairwise win rate vs SFT (both orders)
    for name in models:
        if name == "sft":
            continue
        idx = [i for i in range(len(sel)) if gens[name][i][0].strip() != gens["sft"][i][0].strip()]
        m1 = [PAIR_PROMPT.format(passage=sel[i]["passage"], instruction=sel[i]["instruction"],
                                 reference=sel[i]["response"], a=gens[name][i][0], b=gens["sft"][i][0]) for i in idx]
        m2 = [PAIR_PROMPT.format(passage=sel[i]["passage"], instruction=sel[i]["instruction"],
                                 reference=sel[i]["response"], a=gens["sft"][i][0], b=gens[name][i][0]) for i in idx]
        w1 = [_obj(o).get("winner") for o in run(m1, 20)]
        w2 = [_obj(o).get("winner") for o in run(m2, 20)]
        win = sum(a == "A" and b == "B" for a, b in zip(w1, w2))
        loss = sum(a == "B" and b == "A" for a, b in zip(w1, w2))
        n_same = len(sel) - len(idx)
        summary[name]["vs_sft"] = {"identical_answers": n_same, "win": win, "loss": loss,
                                   "tie_or_split": len(idx) - win - loss,
                                   "win_rate_decisive": round(win / max(1, win + loss), 3)}
    out = {"summary": summary, "n_questions": len(sel), "seconds": round(time.time() - t0),
           "samples": [{"task": sel[i]["task"], "instruction": sel[i]["instruction"], "reference": sel[i]["response"],
                        **{n: gens[n][i][0] for n in models}} for i in range(len(sel))]}
    import os
    os.makedirs(f"{config.DATA_ROOT}/rl", exist_ok=True)
    json.dump(out, open(f"{config.DATA_ROOT}/rl/{out_name}.json", "w"), ensure_ascii=False, indent=1)
    volume.commit()
    return out


@app.local_entrypoint()
def compare(tags: str = "dpo/run1", per_task: int = 20, judge: str = JUDGE_MODEL, out_name: str = "compare_results"):
    import json
    import os
    out = compare_models.remote(tags=tags, per_task=per_task, judge=judge, out_name=out_name)
    s = out["summary"]
    print(f"\nEVAL on {out['n_questions']} held-out questions ({out['seconds']}s)")
    print(f"{'model':16}" + "".join(f"{t:>13}" for t in (*TASKS, "ALL")))
    for name, v in s.items():
        print(f"{name:16}" + "".join(f"{v[t]['pass_rate']:>13}" for t in (*TASKS, "ALL")),
              f" fin={v['ALL']['finished']} words={v['ALL']['words']} f1={v['ALL']['f1']}")
    for name, v in s.items():
        if "vs_sft" in v:
            print(name, "vs SFT:", v["vs_sft"])
    os.makedirs("rl", exist_ok=True)
    json.dump(out, open(f"rl/{out_name}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"saved rl/{out_name}.json")

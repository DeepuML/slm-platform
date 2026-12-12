"""SLM Output Visualizer backend: loads the base / fine-tuned 125M models and streams every
generated token with its probability, entropy and top-5 alternatives (Server-Sent Events).

Run:  .venv\\Scripts\\python -m uvicorn main:app --port 8000

Privacy: request bodies (passages, questions) are never logged or stored.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import threading
from pathlib import Path
from typing import Literal

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from transformers import LlamaForCausalLM, PreTrainedTokenizerFast

ROOT = Path(__file__).parent
# Weights are large (~500 MB each) and git-ignored. Point SLM_MODELS_DIR at a folder that holds
# base/ and finetuned/ (default: ./models next to this file).
MODELS_ROOT = Path(os.environ.get("SLM_MODELS_DIR", ROOT / "models"))
MODEL_DIRS = {"base": MODELS_ROOT / "base", "finetuned": MODELS_ROOT / "finetuned"}
LABELS = {
    "base": "Base (epoch-11 pretrained)",
    "finetuned": "Fine-tuned (Q&A, SFT run1 best)",
}
TEMPLATE = "### Passage:\n{passage}\n\n### Question:\n{instruction}\n\n### Answer:\n"
MAX_CTX = 1024
EOS_ID, PAD_ID, BOS_ID = 1, 2, 0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

app = FastAPI(title="SLM Output Visualizer", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_models: dict[str, LlamaForCausalLM] = {}
_load_lock = threading.Lock()
_gen_locks = {name: threading.Lock() for name in MODEL_DIRS}   # one generation per model at a time
_tok: PreTrainedTokenizerFast | None = None


def _available(name: str) -> bool:
    d = MODEL_DIRS[name]
    return (d / "model.safetensors").exists() and (d / "tokenizer.json").exists()


def get_tokenizer() -> PreTrainedTokenizerFast:
    global _tok
    if _tok is None:
        src = next(MODEL_DIRS[n] for n in MODEL_DIRS if _available(n))
        _tok = PreTrainedTokenizerFast(
            tokenizer_file=str(src / "tokenizer.json"), bos_token="<|bos|>", eos_token="<|eos|>",
            pad_token="<|pad|>", unk_token="<|unk|>")
    return _tok


def get_model(name: str) -> LlamaForCausalLM:
    with _load_lock:
        if name not in _models:
            if not _available(name):
                raise HTTPException(503, f"model '{name}' is not installed on this server")
            m = LlamaForCausalLM.from_pretrained(str(MODEL_DIRS[name]), torch_dtype=torch.float32)
            m.config.bos_token_id, m.config.eos_token_id, m.config.pad_token_id = BOS_ID, EOS_ID, PAD_ID
            _models[name] = m.to(DEVICE).eval()
        return _models[name]


class GenRequest(BaseModel):
    model: Literal["base", "finetuned"]
    passage: str = Field(max_length=20000)
    instruction: str = Field(min_length=1, max_length=2000)
    temperature: float = Field(0.0, ge=0.0, le=2.0)       # 0 = greedy
    top_p: float = Field(1.0, gt=0.0, le=1.0)
    max_new_tokens: int = Field(160, ge=1, le=512)
    seed: int | None = None


class CountRequest(BaseModel):
    passage: str = Field(max_length=20000)
    instruction: str = Field(max_length=2000)


def build_prompt(passage: str, instruction: str) -> str:
    return TEMPLATE.format(passage=passage.strip(), instruction=instruction.strip())


def _piece(tok, ids: list[int]) -> str:
    """Text added by the last token (handles multi-byte characters split across tokens)."""
    cur = tok.decode(ids, skip_special_tokens=True)
    prev = tok.decode(ids[:-1], skip_special_tokens=True) if len(ids) > 1 else ""
    if cur.endswith("�"):
        return ""                       # incomplete character: shown with the next token
    return cur[len(prev):] if cur.startswith(prev) else cur


def run_generation(req: GenRequest, stop: threading.Event):
    """Yields event dicts: meta, token*, done | error."""
    tok = get_tokenizer()
    model = get_model(req.model)
    prompt_ids = tok(build_prompt(req.passage, req.instruction), add_special_tokens=False).input_ids
    if len(prompt_ids) >= MAX_CTX - 1:
        yield {"type": "error", "code": "prompt_too_long",
               "message": f"Prompt is {len(prompt_ids)} tokens; the model's context is {MAX_CTX}."}
        return
    budget = min(req.max_new_tokens, MAX_CTX - len(prompt_ids))
    gen = torch.Generator(device="cpu")
    if req.seed is not None:
        gen.manual_seed(req.seed)
    else:
        gen.seed()
    yield {"type": "meta", "model": req.model, "prompt_tokens": len(prompt_ids), "budget": budget,
           "device": DEVICE, "capped": budget < req.max_new_tokens}

    out_ids: list[int] = []
    stop_reason = "length"
    with torch.inference_mode():
        out = model(input_ids=torch.tensor([prompt_ids], device=DEVICE), use_cache=True)
        past, logits = out.past_key_values, out.logits[0, -1]
        for step in range(budget):
            if stop.is_set():
                stop_reason = "cancelled"
                break
            raw = torch.softmax(logits.float(), dim=-1)            # the model's own distribution
            if req.temperature <= 0:
                nxt = int(torch.argmax(raw))
            else:
                p = torch.softmax(logits.float() / req.temperature, dim=-1)
                if req.top_p < 1.0:
                    sp, si = torch.sort(p, descending=True)
                    keep = torch.cumsum(sp, dim=-1) - sp < req.top_p
                    sp = sp * keep
                    p = torch.zeros_like(p).scatter_(0, si, sp)
                    p = p / p.sum()
                nxt = int(torch.multinomial(p.cpu(), 1, generator=gen))
            prob = float(raw[nxt])
            entropy = float(-(raw * torch.log(raw.clamp_min(1e-12))).sum())
            tp, ti = torch.topk(raw, 5)
            top5 = [{"token": tok.decode([int(i)], skip_special_tokens=False), "id": int(i),
                     "prob": float(v)} for v, i in zip(tp, ti)]
            if nxt == EOS_ID:
                stop_reason = "eos"
                yield {"type": "eos", "prob": prob, "entropy": entropy, "top5": top5}
                break
            out_ids.append(nxt)
            yield {"type": "token", "i": step, "id": nxt, "text": _piece(tok, out_ids),
                   "prob": prob, "entropy": entropy, "top5": top5}
            out = model(input_ids=torch.tensor([[nxt]], device=DEVICE), past_key_values=past, use_cache=True)
            past, logits = out.past_key_values, out.logits[0, -1]
    full = tok.decode(out_ids, skip_special_tokens=True).strip()
    yield {"type": "done", "stop_reason": stop_reason, "n_tokens": len(out_ids), "text": full}


@app.get("/api/health")
def health():
    return {"status": "ok", "device": DEVICE, "loaded": sorted(_models)}


@app.get("/api/models")
def models():
    return [{"id": n, "label": LABELS[n], "available": _available(n), "loaded": n in _models}
            for n in MODEL_DIRS]


@app.get("/api/examples")
def examples():
    p = ROOT / "data" / "examples.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


@app.get("/api/eval")
def eval_results():
    p = ROOT / "data" / "eval_results.json"
    if not p.exists():
        raise HTTPException(404, "evaluation results not installed")
    return json.loads(p.read_text(encoding="utf-8"))


@app.post("/api/count")
def count(req: CountRequest):
    n = len(get_tokenizer()(build_prompt(req.passage, req.instruction), add_special_tokens=False).input_ids)
    return {"prompt_tokens": n, "context": MAX_CTX, "remaining": max(0, MAX_CTX - n)}


@app.post("/api/generate")
async def generate(req: GenRequest, request: Request):
    if not _available(req.model):
        raise HTTPException(503, f"model '{req.model}' is not installed on this server")
    loop = asyncio.get_running_loop()
    q: asyncio.Queue = asyncio.Queue()
    stop = threading.Event()

    def worker():
        try:
            with _gen_locks[req.model]:
                for ev in run_generation(req, stop):
                    loop.call_soon_threadsafe(q.put_nowait, ev)
        except HTTPException as e:
            loop.call_soon_threadsafe(q.put_nowait, {"type": "error", "code": "unavailable", "message": e.detail})
        except Exception as e:                      # never leak internals or request text
            loop.call_soon_threadsafe(q.put_nowait, {"type": "error", "code": "internal",
                                                     "message": type(e).__name__})
        finally:
            loop.call_soon_threadsafe(q.put_nowait, None)

    threading.Thread(target=worker, daemon=True).start()

    async def stream():
        try:
            while True:
                ev = await q.get()
                if ev is None:
                    break
                yield f"data: {json.dumps(ev)}\n\n"
        finally:
            stop.set()                              # client left (Stop button) -> end generation

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

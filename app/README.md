# SLM Lens

A web app to try the 125M legal/financial small language model and see how it writes each
answer: per-token probability, the top-5 alternatives, hesitation dips, how much of the answer
is copied from your passage, and a base vs fine-tuned comparison.

Research demo, not legal or financial advice. The model can be wrong, especially on names and numbers.

## Run it

Model weights are not in git (about 500 MB each). Download them from Hugging Face:

```bash
pip install huggingface_hub
python app/download_models.py        # fills app/backend/models/{base,finetuned}
```

Then, in two terminals:

```bash
# 1. model server (http://localhost:8000)
cd app/backend
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m uvicorn main:app --port 8000

# 2. web app (http://localhost:3000)
cd app/frontend
npm install
npm run dev
```

On Windows, `app/start.ps1` starts both. First request loads the models (a few seconds). Both run on CPU by default (~8-20 tokens/s).

## What is in here

| Path | What |
|---|---|
| `backend/main.py` | FastAPI server. Own sampling loop with a KV cache; streams every token with probability, entropy and top-5 over SSE. Stopping the request stops generation. |
| `$SLM_MODELS_DIR` (default `backend/models`) | `base/` and `finetuned/` weights, git-ignored, ~500 MB each |
| `backend/data/examples.json` | 10 held-out examples (2 per task) |
| `backend/data/eval_results.json` | Base vs fine-tuned evaluation on 100 held-out questions |
| `frontend/` | Next.js 16 + React 19 + Tailwind 4 + Framer Motion |
| `frontend/lib/analysis.ts` | Source grounding, number check, word diff |

## Features built (plan phases 0-2, part of 3 and 4)

- Playground with streaming tokens, Stop button, settings (temperature, top-p, max tokens, seed), example gallery, task selector, live context meter (1,024-token limit)
- Token chips tinted by probability (dotted underline under 30%, so color is never the only signal), hover/focus inspector with top-5 alternatives
- Confidence sparkline, stop reason badge, tokens/s, average confidence
- "Where the answer came from": passage spans the answer reuses
- Warning when numbers in the answer do not appear in the passage; "declines to answer" badge
- Compare mode (base vs fine-tuned, streamed side by side) with a word-level diff
- X-ray mode (per-token entropy), dark/light theme, Ctrl+Enter to generate
- Shareable links: `/?ex=qa-0&compare=1&xray=1&run=1`

## Not built yet

Eval browser and dashboard (Phase 3), command palette, export, tests (Phase 5), deployment (Phase 6).
The evaluation data is already served at `/api/eval`.

## Notes

- The "hallucination hint" only checks numbers. It is a hint, not proof.
- Passages are processed in memory and never logged.
- The judge-based pass rates in `eval_results.json` are unreliable: the judge model passed the base model's repetitive gibberish. Do not display them as quality scores.

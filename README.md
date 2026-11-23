# slm: a 125M legal/financial small language model

End-to-end pipeline for a from-scratch 125M-parameter Llama-style language model
trained on US case law, SEC filings and a small web slice, plus the work to
instruction-tune it on a grounded Q&A dataset. Everything runs on
[Modal](https://modal.com); data and checkpoints live on one Modal Volume (`slm-125m`).

- Base model: [`thesreedath/slm-125m-base`](https://huggingface.co/thesreedath/slm-125m-base)
  (12 layers, 768 hidden, 12 heads, 16,384-token byte-level BPE, 1,024 context, ~125.8M params)
- Pretraining corpus: ~2.19B tokens (case-law ~39%, SEC ~39%, FineWeb-Edu ~21%)

## Status

| Stage | State |
|---|---|
| Phases 0-4: clean, dedup, decontaminate, tokenizer, tokenize | done |
| Phase 5: pretraining / continued pretraining (`train.py`) | done (base model published) |
| Fine-tuning data, phase 1 (`sft_data.py`) | passage sampling works; Q&A generation in progress |
| Fine-tuning, phase 2 (actual SFT run) | not started |

## Repository layout

| File | Purpose |
|---|---|
| `config.py` | Single source of truth: model, data mix, budgets, paths, thresholds |
| `cleaning.py` | Deterministic 6-step document cleaning |
| `dedup.py` | Exact/near-duplicate and eval-decontamination helpers |
| `modal_app.py` | Modal app for the data pipeline and pretraining launcher |
| `train.py` | torchrun training script (continued pretraining) |
| `sft_data.py` | Fine-tuning dataset builder: sample, generate, judge, dedup, tokenize |
| `REPLICATION_GUIDE.md` | Step-by-step guide to reproduce Phases 0-4 |
| `implementation_plan.md` | Phase plan with time and cost estimates |
| `Instruction for fine-tuning.md` | Notes and requirements for the fine-tuning work |

## Setup

```bash
pip install modal
modal token new
modal volume create slm-125m
```

Put credentials in `.env.local` (git-ignored, never commit it):

```
MODAL_TOKEN_ID=...
MODAL_TOKEN_SECRET=...
HUGGINGFACE_TOKEN=...
```

Load them before each run: `set -a; source .env.local; set +a`.

## Pretraining data pipeline

```bash
modal run modal_app.py                   # smoke test
modal run modal_app.py::measure          # project token yield
modal run modal_app.py::clean --fineweb-shards 5
modal run modal_app.py::dedup
modal run modal_app.py::tokenizer
modal run modal_app.py::tokenize
```

See `REPLICATION_GUIDE.md` for details and expected output.

## Fine-tuning dataset (`sft_data.py`)

Goal: ~10,000 high-quality, deduplicated chat-format Q&A pairs (plus 500 validation
and 300 held-out eval), grounded in passages from the decontaminated corpus.

1. `sample`: 5,600 passages (~40% case-law, 40% SEC, 20% web), each assigned a task type
   (grounded QA 45%, extraction 20%, summarization 15%, rewriting 10%, unanswerable 10%).
2. `generate`: a teacher LLM writes grounded pairs, in parallel Modal workers.
3. `judge`: rule filters, an LLM-as-judge check against the passage, then exact and
   near-duplicate removal. Train/val/eval are split by passage.
4. `tokenize`: chat template rendered with the **Hugging Face tokenizer** (it differs from
   the tokenizer on the volume); loss is computed on assistant tokens only.

```bash
modal run sft_data.py::sample
modal run sft_data.py::generate --limit 50 --out pilot_raw   # pilot first
modal run sft_data.py::judge
modal run sft_data.py::tokenize
```

The teacher is being switched from Gemini 2.5 Flash (blocked by free-tier quota) to an
open model served with vLLM on Modal.

### Known issue: BOS/EOS ids

The tokenizer maps `<|bos|>`=0, `<|eos|>`=1, `<|pad|>`=2, but the published `config.json`
and `generation_config.json` say bos=1, eos=2. Pretraining packed documents with the
tokenizer's `<|eos|>` (id 1), so fine-tuning uses id 1 as end-of-answer. The config files
should be corrected when the fine-tuned model is published.

## Notes

- Token counts in cleaning/dedup are a chars/4 proxy; only the tokenize phase gives real counts.
- Keep heavy steps fanned out one worker per shard; Modal can preempt long single containers.

Implementation plan and cost for the 125M legal/financial SLM

The guide covers only the CPU data pipeline (Phases 0–4). Pretraining and deployment are marked out of scope, but config.py already assumes 8×H100 and a $40 cap. The plan below includes them, so the total cost covers the whole project.

Phases

Phase: Setup
What happens: Create a Modal account and an HF write token. Write
  .env.local and the 4 files (config.py, cleaning.py, dedup.py,
  modal_app.py). Create the volume slm-125m.
Command: modal token new, modal volume create slm-125m
Time: ~15 min
Cost: $0
────────────────────────────────────────
Phase: 0. Smoke and measure
What happens: Clean 10 docs per source, then project true token yield.
Command: modal run modal_app.py, then ::measure
Time: ~5 min
Cost: ~$0
────────────────────────────────────────
Phase: 1. Stream and clean
What happens: 20 parallel workers (10 case-law, 5 SEC, 5 fineweb),
  writing /data/clean.
Command: ::clean --fineweb-shards 5
Time: a few min
Cost: ~$0.05
────────────────────────────────────────
Phase: 2. Dedup and decontaminate
What happens: MinHash, LSH near-dups, exact dups, and CaseHOLD n-gram
  strip.
Command: ::dedup
Time: ~6 min
Cost: ~$0.05
────────────────────────────────────────
Phase: 3. Tokenizer
What happens: Train a 16,384-token byte-level BPE.
Command: ::tokenizer
Time: ~4 min
Cost: ~$0.02
────────────────────────────────────────
Phase: 4. Tokenize and pack
What happens: 14 workers produce uint16 1024-token windows, split 99/1
  into train and val. Expect about 2.19B train tokens.
Command: ::tokenize
Time: ~10 min
Cost: ~$0.06
────────────────────────────────────────
Phase: 5. Pretraining
What happens: Write train.py (not in the guide). It needs a Llama
  model, bf16, DDP on 8×H100, and checkpoint resume.
Command: new
Time: see below
Cost: the main spend
────────────────────────────────────────
Phase: 6. Eval and deploy
What happens: Check val loss, run a LexGLUE or CaseHOLD sanity check,
  and push to HF.
Command: new
Time: ~1 hr
Cost: ~$1

The pipeline in Phases 0–4 should cost about $0.20 total. The guide reports $0.18 billed.

Phase 5 cost estimate

This is my own estimate, not from the guide. Check current prices on modal.com/pricing.

- Compute per token: about 6 × 125.8M params, plus roughly 15% for attention, which is about 0.87 GFLOPs per token.
- Throughput: I assume ~200 effective TFLOPs per H100. That is a conservative figure for a small model.
- GPU cost: I assume ~$4 per H100-hour.
- Rule of thumb: each 1B tokens costs about 1.2 H100-hours, or about $5.

┌────────────────────────┬────────┬────────────┬──────┬─────────────┐
│        Scenario        │ Tokens │ H100-hours │ Cost │ Wall-clock  │
│                        │  seen  │            │      │  on 8 GPUs  │
├────────────────────────┼────────┼────────────┼──────┼─────────────┤
│ 1 epoch                │ 2.2B   │ ~2.6       │ ~$11 │ ~20 min     │
├────────────────────────┼────────┼────────────┼──────┼─────────────┤
│ Chinchilla-optimal     │        │            │      │             │
│ (about 20 tokens per   │ 2.5B   │ ~3         │ ~$12 │ ~25 min     │
│ param)                 │        │            │      │             │
├────────────────────────┼────────┼────────────┼──────┼─────────────┤
│ 2 epochs (recommended  │ 4.4B   │ ~5.3       │ ~$21 │ ~40 min     │
│ start)                 │        │            │      │             │
├────────────────────────┼────────┼────────────┼──────┼─────────────┤
│ 4 epochs (the config's │ 8.8B   │ ~10.5      │ ~$42 │ ~1.3 hr     │
│  $40 cap)              │        │            │      │             │
└────────────────────────┴────────┴────────────┴──────┴─────────────┘

Small models use 8 GPUs inefficiently, and communication overhead can add 10–30%. Add a 25–30% buffer for failed runs, restarts and debugging. A first test run on 1 GPU for a few minutes is worth the small cost.

Total budget

┌─────────────────────────┬───────┬──────────┬───────┐
│          Item           │  Low  │ Expected │ High  │
├─────────────────────────┼───────┼──────────┼───────┤
│ Phases 0–4 (CPU)        │ $0.20 │ $0.20    │ $0.50 │
├─────────────────────────┼───────┼──────────┼───────┤
│ Phase 5 pretraining     │ $11   │ $21      │ $42   │
├─────────────────────────┼───────┼──────────┼───────┤
│ Debug and test runs     │ $2    │ $5       │ $10   │
├────-────────────────────┼───────┼──────────┼───────┤
│ Phase 6 eval and deploy │ $0.50 │ $1       │ $2    │
├─────────────────────────┼───────┼──────────┼───────┤
│ Volume storage (~5 GB)  │ ~$0   │ ~$0      │ ~$0   │
├─────────────────────────┼───────┼──────────┼───────┤
│ Total                   │ ~$14  │ ~$27     │ ~$55  │
└─────────────────────────┴───────┴──────────┴───────┘

Modal's free tier gives about $30 per month in credits. That roughly covers the expected case, and the $40 cap in config.py is a reasonable limit.

Risks and open items

1. Phase 5 has no code in the guide. I'd write train.py with Llama via transformers, using the TrainConfig values already in config.py.
2. HF_REPO in config.py is a placeholder. It needs your HuggingFace username before Phase 6.
3. requirements.txt and the HF secret: Phase 6 needs a Modal secret named huggingface-token.
4. Token counts in Phases 1–2 are a rough proxy (chars/4). Real counts come in about 8% lower after Phase 4.

Next step

I suggest doing Setup, then Phases 0–4. They cost about $0.20, and I'd show you the output after each one, as the guide says. Then we decide on 2 or 4 epochs for Phase 5 using the real token count.

Should I start with Setup, and do you have your Modal account ready?
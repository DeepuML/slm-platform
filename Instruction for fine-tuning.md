# Fine-Tuning Instructions: slm-125m-base (zero-cost version)

Model: https://huggingface.co/thesreedath/slm-125m-base
Data spec: https://slm-finetuning-data.vercel.app/

This replaces the earlier instruction file. **Nothing here may use a paid API.** Gemini 2.5 Flash is not used. The teacher and judge are free, open-weights models (or free-tier endpoints).

---

## 0. Facts about the base model (verify before building on them)

- About 125M parameters, Llama-style, BF16 safetensors.
- Pretrained for 10 epochs on about 2.19B tokens of a legal and financial corpus: US case law, SEC filings and a web slice. Validation perplexity is 8.36.
- It is a **base completer**. It has no chat template and no special chat tokens.
- The model card says the full pipeline and fine-tuning code are in a linked GitHub repo. **Read that repo first** and reuse its loading, tokenizer and training conventions.

**Tokenizer: do NOT build a new vocabulary.**
The earlier request said to "create the new tokenizer vocabulary". That would break the model, because the embedding matrix was trained against the existing vocabulary. Use the exact tokenizer shipped with the model:

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("thesreedath/slm-125m-base")
```

Before anything else, print and report:

- vocab size, EOS/BOS/PAD token ids, and `model_max_length` / `max_position_embeddings`
- whether `tokenizer.json` is present in the repo's Files tab
- whether the tokenizer already has any special tokens

**Prompt format: use plain-text delimiters, not new special tokens.**
Adding new special tokens means adding embedding rows that were never trained. That is risky for a 125M model with a small SFT set. Use a template made of ordinary text, ending in the model's existing EOS token:

```
### Question:
{question}

### Answer:
{answer}<EOS>
```

Compute the loss **only on the answer tokens** (mask the prompt with `-100`). If you ever do add special tokens, call `model.resize_token_embeddings` and flag it to me first.

---

## 1. Teacher and judge models: free options

Write the generation code behind a single `LLMBackend` interface with a config switch, so I can change providers without touching the pipeline. Implement the options below in this order of preference.

**Option A (recommended, $0): open-weights model served with vLLM on a free GPU**

- Run on a free Kaggle (T4 x2 or P100) or Colab notebook, **or** on Modal using the monthly free credit I already have (check the current credit amount).
- Generator: `Qwen/Qwen2.5-7B-Instruct`. Use the AWQ or GPTQ build on a 16 GB GPU, or the full model on 24 GB or more. Use an equivalent if a newer Qwen or Llama instruct model is available.
- Judge: a **different model family** from the generator, for example `meta-llama/Llama-3.1-8B-Instruct`. This reduces self-preference bias. If only one model fits, use a separate judge prompt at temperature 0.
- Use vLLM's offline batched `LLM.generate` or its OpenAI-compatible server with high concurrency. This is the "as parallel as possible" requirement. Continuous batching gives the throughput.

**Option B ($0, but rate-limited): free hosted API tiers**

- A Google AI Studio key can be created without billing. It has a free tier for Gemini Flash models with low daily limits.
- Groq, Cerebras, OpenRouter (`:free` models) and similar services also have free tiers.
- Free tiers change often. Check the current limits and terms. Use `asyncio` with a semaphore and exponential backoff on 429 errors.
- Good for the judge pass or a small dataset. Slow for 10k or more pairs.

**Do not** send me a bill. If any option would cost money, stop and tell me.

---

## 2. Phase 1: build the dataset and tokenize it

### Step 1.1: inspect the source data

- Locate the cleaned dataset on Modal (volume or storage). List the files, the document count and the sources (case law, SEC filings, web).
- Report the total size in tokens, counted with the **model's** tokenizer.

### Step 1.2: chunk into passages

- Split into passages of 300–600 tokens, on sentence or paragraph boundaries.
- Keep each passage short enough for prompt + answer to fit inside the model's context length.
- Keep `doc_id` and `source` on every passage.
- Hold out **whole documents** for evaluation (about 300–500 pairs' worth). Never generate training pairs from them. This gives clean decontamination.

### Step 1.3: GATE 1 (STOP and report to me before generating anything)

Give me the following, then wait for my "go":

1. **Recommended number of pairs.**
   - Default recommendation: **about 10,000 final pairs**, generated from about 18,000–20,000 raw pairs.
   - Reason: the site says filtering removes 20–50% of raw output, and its calculator defaults to 8,000. A 125M model has little capacity but a narrow domain, so a few thousand to about 15,000 high-quality pairs is the right range.
   - Adjust this after a pilot run (see 1.4) if the numbers say otherwise.
2. **Estimated cost: $0 out of pocket.** Show it as GPU-hours and free-credit usage, not dollars:
   - tokens per raw pair: roughly passage 500 in + 150 out for generation, plus roughly 700 in + 50 out for judging
   - total tokens for the raw target
   - measured throughput (tokens/s) from the pilot
   - GPU-hours = total tokens ÷ throughput
   - whether it fits inside the free GPU quota or Modal credit, and what the paid-equivalent price would be for reference
   - These figures are rough. Replace them with **measured** numbers from the pilot.
3. The planned mix (task types, difficulty, per-source quotas).

### Step 1.4: pilot

Generate and judge about 200 pairs. Report the following:

- the judge acceptance rate
- the duplicate rate
- the throughput
- 10 sample pairs (accepted and rejected) so I can eyeball quality

### Step 1.5: generate at scale

Target a **diverse** mix, per the data spec:

- **Task types:** grounded QA, summarization, extraction and classification, and rewriting or plain-language explanation. Balance them. Do not let any single type exceed about 50%.
- **Difficulty:** mix easy lookups with multi-step or reasoning questions. Use a seed-then-expand approach:
  - Self-Instruct: write about 30 hand-checked seed examples per task type, then prompt the teacher with random seeds as few-shot examples for variety.
  - Evol-Instruct: rewrite a share of the questions into harder versions (add constraints, multi-hop or comparison).
- **Coverage:** stratify passages across the sources (case law, SEC filings, web). Cap the output at 3 pairs per passage.
- **Output:** strict JSON per call. Retry on malformed JSON.
- Run in parallel, with checkpointing to JSONL after every batch so a crash loses nothing. Make the job resumable.

### Step 1.6: quality filtering (LLM-as-judge plus cheap checks)

Apply all of these. Keep only pairs that pass every one:

1. **Format checks:** valid JSON, non-empty fields, answer not truncated, answer length within sensible bounds (for example 5–300 tokens).
2. **Grounding check, cheap:** the answer's key content must overlap the source passage (token overlap or a quote-span check). Drop answers with very low overlap.
3. **LLM judge:** give the judge the passage, question and answer. It returns JSON:
   `{"supported": true/false, "correct": true/false, "score": 1-5, "reason": "..."}`
   - Keep only `supported=true`, `correct=true` and `score >= 4`.
   - Run at temperature 0.
   - Randomly spot-check 100 judged pairs by hand. Show me the judge's agreement rate with my reading.
4. **Deduplication:**
   - exact match on normalized question text
   - near-duplicates with MinHash or LSH
   - semantic duplicates: embed the questions with a small free model (for example `BAAI/bge-small-en-v1.5` or `all-MiniLM-L6-v2`, which runs on CPU) and drop pairs with cosine similarity above about 0.9 to an already-kept question
5. **Decontamination:** remove any training pair whose passage or question has n-gram or embedding overlap with the held-out eval set.

Log how many pairs each stage removes. Stop when about 10,000 pairs are kept, or report the shortfall to me.

### Step 1.7: tokenize

- Render every kept pair with the template in section 0.
- Tokenize with the model's own tokenizer. Append the EOS token. Build `labels` with the prompt masked to `-100`.
- Drop or truncate examples that exceed the context length (prefer dropping, and report how many).
- Save in a format that is quick to load (`datasets` Arrow on disk, or `.npy` of `input_ids` and `labels`), plus a readable JSONL copy.
- Split: train, validation (about 500 pairs from the kept data) and the separate eval set from held-out documents.

### Phase 1 deliverables

- `data/final_train.jsonl`, `data/val.jsonl`, `data/eval.jsonl`
- `data/tokenized/` (train, val, eval)
- `reports/phase1_report.md` covering:
  - counts at every filter stage
  - the task, difficulty and source mix
  - token statistics: total tokens, mean and p95 length
  - 20 random samples
  - exact reproduction commands

**STOP here. Wait for me to approve before starting Phase 2.**

---

## 3. Phase 2: fine-tune

### GATE 2 (discuss with me before running anything)

Present a recommendation with numbers, then wait for my approval.

**Total tokens consumed**

```
tokens_seen = (train examples) × (avg tokens per example) × (epochs)
```

Example: 10,000 × 300 × 3 epochs = 9M tokens. Use the real figure from the Phase 1 report.

**Compute**

```
FLOPs ≈ 6 × N_params × tokens_seen
```

For 125M parameters and 9M tokens, that is about 6.8e15 FLOPs. This is a very small job.

**GPU choice**

- **1 GPU is enough.** Multi-GPU adds overhead and no benefit at this size. Pretraining used 8×H100, and fine-tuning does not need that.
- Recommend a single **A10G, L4 or T4** (or the free Kaggle/Colab GPU). Use BF16 on Ampere or newer. Use FP16 on a T4.
- Give me the expected wall-clock time using a measured steps/s from a 50-step benchmark. My rough expectation is **minutes to under an hour**.
- Show the cost in Modal credits, or confirm it runs free on Kaggle/Colab.

### Fine-tuning setup (proposal, to be confirmed at the gate)

- **Full fine-tuning** (the model is small, so there is no need for LoRA).
- Learning rate about 1e-5 to 5e-5 with cosine decay and 3–5% warmup. This is far below the pretraining LR. Weight decay 0.01. Gradient clipping 1.0.
- 2–3 epochs. Early-stop on the validation loss.
- Effective batch size about 32–64 sequences, via gradient accumulation. Use sequence packing or length bucketing.
- Loss on answer tokens only.
- Log train and validation loss every N steps. Save checkpoints (do not overwrite the best one).

### Evaluation

- Perplexity on the held-out eval answers.
- Generate answers for 100 eval questions and score them with the judge model.
- Compare base vs fine-tuned side by side on the same prompts.
- Report the failure modes honestly. A 125M model can write fluent legal text that is factually wrong, and the model card already says it does not reliably know facts. Grounded QA (answer from a passage in the prompt) is the realistic target. Closed-book factual QA is not.

### Phase 2 deliverables

- Fine-tuned weights and tokenizer, ready to upload to the Hugging Face Hub (ask me before pushing)
- Training curves
- `reports/phase2_report.md` covering the final config, the measured tokens, time and GPU, and the eval results

---

## 4. Rules for the agent

1. **Never spend money.** Stop and ask if anything would cost money.
2. **Stop at both gates** and wait for my approval.
3. Everything must be **resumable and checkpointed**, and run in **parallel** where possible.
4. **Do not invent results.** Every number in a report must come from a real run. Estimates must be labelled as estimates.
5. Fix random seeds and save all configs so the runs can be reproduced.
6. Do not modify or delete the original cleaned dataset on Modal. Write outputs to new paths.

---
license: other
language: en
library_name: transformers
pipeline_tag: text-generation
base_model: thesreedath/slm-125m-base
tags:
  - llama
  - small-language-model
  - legal
  - finance
  - question-answering
  - dpo
  - rlaif
---

# slm-125m-legal-instruct

A **125.8M-parameter** Llama-style model that answers questions about a passage of legal or financial text:
question answering, extraction, summarization, plain-English rewriting, and saying when the passage does not
contain the answer.

It was built in three steps on top of [`thesreedath/slm-125m-base`](https://huggingface.co/thesreedath/slm-125m-base):
one more epoch of pretraining, supervised fine-tuning (SFT) on 9,999 grounded examples, and Direct Preference
Optimization (DPO) on 2,274 AI-judged preference pairs.

> **Research model. Not legal or financial advice.** It is very small and it makes mistakes, especially with
> names, numbers and dates. Check every answer against the source.

- Code: <https://github.com/DeepuML/slm-platform>
- Everything needed to inspect or reproduce it is in this repository: weights for all three stages, datasets, code and results.

## Quick start

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "isthatme/slm-125m-legal-instruct"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo).eval()   # runs on CPU

TEMPLATE = "### Passage:\n{passage}\n\n### Question:\n{instruction}\n\n### Answer:\n"
prompt = TEMPLATE.format(passage="The lease begins on March 1, 2020 and runs for five years.",
                         instruction="When does the lease begin?")
ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids
with torch.no_grad():
    out = model.generate(ids, max_new_tokens=160, do_sample=False, eos_token_id=1, pad_token_id=2)
print(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
```

Use the template exactly as written, with no BOS token. Prompt plus answer must fit in **1,024 tokens**;
training passages were about 300-600 tokens.

## Real examples, including failures

Greedy decoding on three short prompts, copied as produced. This is a spot check, not a benchmark.

Passage A: *"The Borrower shall deliver audited financial statements to the Lender within 120 days after the end of
each fiscal year. Failure to do so constitutes an Event of Default."*
Passage B: *"The lease begins on March 1, 2020 and runs for five years."*

| Question | DPO model | SFT model |
|---|---|---|
| A: When must the Borrower deliver audited financial statements? | **Wrong:** "The passage does not state whether the Borrower must deliver audited financial statements to the Lender within 120 days after the end of each fiscal year. It only mentions that failure to do so constitutes an Event of Default." | Right: "The Borrower must deliver audited financial statements to the Lender within 120 days after the end of each fiscal year, as stated in the passage." |
| B: When does the lease begin? | Right: "The lease begins on March 1, 2020 and runs for five years." | Right: "The lease begins on March 1, 2020, and runs for five years." |
| B: What is the monthly rent? (not in the passage) | **Wrong:** "The monthly rent is the sum of the monthly rent payments for the lease, plus the monthly percentage rent for the lease term." | **Wrong, invented:** "The monthly rent is $1,000 per month, which is the sum of $1,000 per month for the first year, ..." |

The DPO model is preferred on average by the AI judges, but it is not better on every prompt. Try `sft/` too.

## What is in this repository

| Path | Contents |
|---|---|
| `/` (root) | **DPO model**, the recommended one |
| `sft/` | SFT model, before DPO |
| `pretrained/` | Base completer after epoch 11. It continues text and does not follow instructions |
| `data/sft/` | `train.jsonl` (10,000), `val.jsonl` (1,079), `eval.jsonl` (1,016) |
| `data/preference/` | DPO pairs: `v1_train`, `v1_test` (50 held out), `v2_train` (2,274, used for this model) |
| `code/` | Data pipeline, training, evaluation and the demo web app |
| `results/` | Raw evaluation outputs, including every model's generated answers |

Load another stage with `subfolder`:

```python
model = AutoModelForCausalLM.from_pretrained(repo, subfolder="sft")
tok = AutoTokenizer.from_pretrained(repo, subfolder="sft")
```

## Model details

| | |
|---|---|
| Architecture | `LlamaForCausalLM`: 12 layers, hidden 768, 12 heads, SwiGLU 3072, RoPE (10,000), RMSNorm |
| Parameters | 125.8M, tied input/output embeddings |
| Context | 1,024 tokens |
| Vocabulary | 16,384 (custom BPE) |
| Special tokens | `<|bos|>`=0, `<|eos|>`=1, `<|pad|>`=2 |
| Weights | float32, safetensors (about 500 MB) |
| Language | English |

The base model's published config listed bos=1 and eos=2, which does not match its tokenizer. The config files
here are corrected to bos=0, eos=1, pad=2.

## How it was trained

### 1. Pretraining

`slm-125m-base` was pretrained for 10 epochs (per its model card) on US case law, SEC filings and a web slice.
It was then trained for one more epoch: 3,891 steps, 2.04B tokens, 8x H100, peak learning rate 2e-4 with cosine decay.

| Source | Dataset |
|---|---|
| Case law | [`HFforLegal/case-law`](https://huggingface.co/datasets/HFforLegal/case-law) |
| SEC filings | [`PleIAs/SEC`](https://huggingface.co/datasets/PleIAs/SEC) |
| Web | [`HuggingFaceFW/fineweb-edu`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) |

### 2. Supervised fine-tuning

- **Data:** passages from those corpora; questions and answers written by Qwen2.5-7B-Instruct, filtered by Phi-3.5-mini,
  then deduplicated. Task mix: QA 45%, extraction 20%, summarization 15%, rewriting 10%, unanswerable 10%.
- **Training:** 3 epochs, effective batch 32, learning rate 2e-5, loss on answer tokens only, one A10G GPU
  (about 11 minutes). The best checkpoint by validation loss (epoch 2) was kept.

### 3. DPO (reinforcement learning from AI feedback)

- **Pairs:** the SFT model wrote 8 candidate answers for each of 3,000 prompts from the SFT training set. Qwen2.5-7B-Instruct
  scored them, with small rule-based bonuses (correct refusal, words taken from the passage); a pair was kept only if
  the judge preferred the same answer in both A/B orders. 2,274 pairs were kept. A second judge (Phi-3.5-mini)
  agreed in both orders on 79 of 100 audited pairs.
- **Training:** beta 0.3, learning rate 2e-6, 2 epochs, about 4 minutes on one A10G. Reward accuracy on 50 held-out
  pairs reached 0.66.

## Evaluation

### Preference over the SFT model (300 held-out questions)

Each answer pair was judged in both orders. A win needs both orders to agree.

| Judge | DPO wins | SFT wins | Tie or split | Identical | Win rate, decided pairs |
|---|---|---|---|---|---|
| Phi-3.5-mini | 99 | 45 | 121 | 35 | **69%** |
| Qwen2.5-7B (also made the training labels) | 97 | 55 | 113 | 35 | 64% |

### Pass rate by task

A pass means the judge marked the answer supported, on-topic and quality 4 or higher.
"Unanswerable" is scored by phrase matching, not by a judge.

| Task | SFT (Phi) | DPO (Phi) | SFT (Qwen) | DPO (Qwen) |
|---|---|---|---|---|
| QA | 0.72 | 0.78 | 0.38 | 0.45 |
| Extraction | 0.52 | 0.78 | 0.17 | 0.27 |
| Summarization | 0.83 | 0.93 | 0.17 | 0.23 |
| Rewriting | 0.83 | 0.93 | 0.37 | 0.40 |
| Unanswerable | 0.82 | 0.85 | 0.82 | 0.85 |
| **All** | **0.74** | **0.86** | **0.38** | **0.44** |

The two judges disagree widely on absolute pass rates. Read these as a relative comparison, not as accuracy.

### Perplexity (lower is better)

| Model | Answer tokens (1,016 examples) | Ordinary text (20.6M tokens) |
|---|---|---|
| Pretrained, epoch 11 | 23.95 | **8.14** |
| SFT | **3.05** | 10.42 |
| DPO | 3.30 | 10.74 |

Fine-tuning made the model much better at producing answers and worse at predicting ordinary text.

By source, for the pretrained model: SEC 4.70, web 21.77, case law 8.31. For the DPO model: SEC 6.30, web 28.37, case law 10.85.

### Readability (SMOG grade, 300 questions)

Reference answers 14.9, SFT 15.2, DPO 15.2. SMOG measures reading difficulty only, not correctness.

## Limitations

- **Hallucination.** It can state names, figures and holdings that are not in the passage.
- **Wrong refusals.** It can say the passage does not state something that it does state.
- **Little world knowledge.** At 125M parameters it should be used to work from a passage, not to recall facts.
- **Short context.** 1,024 tokens in total.
- **Narrow domain.** US legal and SEC text in English. Other domains are likely to be worse.
- **Optimistic evaluation.**
  - All judges are AI models. No human rating study was done.
  - The released DPO variant was chosen among several using these same 300 questions.
  - Evaluation documents were held out from fine-tuning, but the pretraining corpus included them.
  - One training seed, no confidence intervals.
- **Source data.** Case law and filings contain real names of people and organizations, and the model can repeat them
  or attach wrong facts to them.

## Intended use

Teaching, research on small models and preference optimization, and experiments with grounded Q&A.
Do not use it to make decisions about people, or for legal, financial or compliance advice.

## License

The base model is published with `license: other` and no further terms, so this repository is marked `other` as well.
If you plan more than research or study, check the terms with the base model's author and of each source dataset.
The fine-tuning questions and answers were generated with Qwen2.5-7B-Instruct (Apache-2.0).

## Acknowledgements

- Base model: [`thesreedath/slm-125m-base`](https://huggingface.co/thesreedath/slm-125m-base)
- Data generation and judging: Qwen2.5-7B-Instruct and Phi-3.5-mini-instruct
- Compute: [Modal](https://modal.com)

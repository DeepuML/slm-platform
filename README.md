# slm: a 125M legal/financial small language model

An end-to-end small language model project: data pipeline, pretraining, supervised fine-tuning, preference
optimization (RLAIF), evaluation, and a web app that shows how the model writes each token.

**Model, weights and datasets:** [isthatme/slm-125m-legal-instruct](https://huggingface.co/isthatme/slm-125m-legal-instruct)
(full [model card](docs/MODEL_CARD.md))

> Research project. Not legal or financial advice. A 125M model makes mistakes, especially with names and numbers.

## Results at a glance

| Model | Answer perplexity | Ordinary-text perplexity | Judge preference over SFT |
|---|---|---|---|
| Pretrained (epoch 11) | 23.95 | 8.14 | n/a |
| SFT | 3.05 | 10.42 | baseline |
| **SFT + DPO** | 3.30 | 10.74 | **69% (Phi), 64% (Qwen)** |

Preference is the share of decided pairwise comparisons on 300 held-out questions. Caveats are in the
[model card](docs/MODEL_CARD.md#limitations).

## Try the model

```bash
pip install torch transformers
```

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "isthatme/slm-125m-legal-instruct"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo)

prompt = ("### Passage:\nThe lease begins on March 1, 2020 and runs for five years.\n\n"
          "### Question:\nWhen does the lease begin?\n\n### Answer:\n")
ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids
out = model.generate(ids, max_new_tokens=100, do_sample=False, eos_token_id=1, pad_token_id=2)
print(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
```

For the web app (token probabilities, top-5 alternatives, base vs fine-tuned comparison), see [app/README.md](app/README.md).

## Pipeline

```
case law + SEC + web ─► clean ─► dedup ─► tokenize ─► pretrain (+1 epoch)
                                                          │
                     passages ─► Q&A generation ─► judge ─► SFT
                                                          │
                SFT answers ─► AI preference pairs ─► DPO / PPO / RAFT ─► evaluation
```

| Stage | Scripts | Output |
|---|---|---|
| Data: clean, dedup, tokenize | `modal_app.py`, `cleaning.py`, `dedup.py` | 2.04B training tokens |
| Pretraining, epoch 11 | `train.py` | val perplexity 8.274 → 8.136 |
| SFT dataset | `sft_free.py`, `sft_data.py` | 10,000 train / 1,079 val / 1,016 eval |
| SFT | `sft_train.py`, `sft_eval.py` | answer perplexity 23.95 → 3.05 |
| Preference pairs | `rl_pairs.py` | 2,274 pairs |
| DPO, reward model, PPO, RAFT | `rl_dpo.py`, `rl_rm.py`, `rl_ppo.py`, `rl_raft.py` | released model: DPO |
| Evaluation | `rl_eval.py`, `rl_ppl.py`, `rl_smog.py` | `reports/`, `rl/` |

`config.py` holds the model size, data mix, paths and thresholds.

## What we learned from the preference experiments

| Method | Win rate vs SFT (Phi / Qwen) | Answer perplexity (SFT 3.05) |
|---|---|---|
| DPO, beta 0.3, lr 2e-6 (released) | 69% / 64% | 3.30 |
| DPO, smaller dataset | 63% / 67% | 3.22 |
| DPO + RPO | 67% / 68% | 3.27 |
| RAFT | 66% / 67% | 3.29 |
| PPO, lr 1e-6 | 63% / 60% | 3.16 |
| PPO, lr 3e-6 | 77% / 70% | 3.72 (answers shrink to 22 words) |
| Best-of-8 sampling | 52% / 52% | n/a |

- A KL anchor matters: DPO with beta 0.05 collapsed (correct refusals fell from 0.85 to 0.45).
- A second round of DPO did not help.
- The top variants are within noise of each other at 300 questions.
- PPO's higher win rate at lr 3e-6 came with much higher perplexity, so it was treated as drift.

## Reproduce

Everything heavy runs on [Modal](https://modal.com) with data on one volume (`slm-125m`).

```bash
pip install modal
modal token new
modal volume create slm-125m
```

Put credentials in `.env.local` (git-ignored; never commit it):

```
MODAL_TOKEN_ID=...
MODAL_TOKEN_SECRET=...
HUGGINGFACE_TOKEN=...
```

```bash
# 1. data (details: REPLICATION_GUIDE.md)
modal run modal_app.py::clean --fineweb-shards 5
modal run modal_app.py::dedup
modal run modal_app.py::tokenizer
modal run modal_app.py::tokenize

# 2. pretraining: one more epoch on the published base
modal run modal_app.py::retokenize                 # use the base model's tokenizer
modal run modal_app.py::smoke --max-steps 10       # 1 GPU smoke test
modal run --detach modal_app.py::pretrain          # 8x H100
modal run modal_app.py::perplexity --model /data/checkpoints/continued_epoch11

# 3. fine-tuning data and SFT
modal run sft_free.py::sample
modal run sft_free.py::generate
modal run sft_free.py::judge
modal run sft_free.py::finalize
modal run sft_free.py::tokenize
modal run sft_train.py::train

# 4. preference optimization
modal run rl_pairs.py::all                        # v1 pairs, including the 50 held-out test pairs
modal run rl_pairs.py::v2                         # the 2,274 pairs used by the released model
modal run rl_dpo.py::train --data v2 --tag v2_b0.3_lr2 --beta 0.3 --lr 2e-6 --epochs 2

# 5. evaluation
modal run rl_eval.py::compare --tags "dpo/v2_b0.3_lr2" --per-task 60
modal run rl_ppl.py --tags "dpo/v2_b0.3_lr2" --general
python rl_smog.py rl/final_phi.json                # local, no GPU
```

Check each script's header for its options.

A 15-minute live demo of the DPO step is in `live_demo.sh` and [RUNBOOK_LIVE.md](RUNBOOK_LIVE.md).

## Publishing

`publish_hf.py` uploads the weights, datasets, code and results to Hugging Face from Modal.

## Credits and license

Built on [`thesreedath/slm-125m-base`](https://huggingface.co/thesreedath/slm-125m-base), which is published with
`license: other` and no further terms. This repository does not add a license of its own.

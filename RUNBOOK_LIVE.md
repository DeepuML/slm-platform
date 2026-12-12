# Live lecture runbook: RLAIF (DPO) on the 125M SLM

Budget: 15 min. Rehearsed on 2026-12-12: **10 min 6 s** (pairs 5:01 · DPO 1:27 · eval 3:38). Margin ~5 min.
Fallback (`bash live_demo.sh fallback`, pre-built pairs): **4 min 24 s**, tested; gives the identical result (29 wins / 14 losses), so the demo is deterministic.

## Before the lecture (do 10-15 min earlier)
1. `modal profile current` -> your Modal profile; `modal volume ls slm-125m /rl` should list `live/`, `pairs_test.jsonl`.
2. Warm run (keeps container images cached, avoids a cold start on stage): `bash live_demo.sh fallback`.
3. Use Git Bash from the repository root. The script already sets `MSYS_NO_PATHCONV=1` (stops `/rl` becoming a Windows path) and `PYTHONIOENCODING=utf-8`.
4. Have these ready in tabs: `rl/final_phi.json`, `rl/final_qwen.json` (the 300-question results), this file.

## Live sequence
`bash live_demo.sh` (prints elapsed seconds per step). Narration while each step runs:

| Step | Command it runs | Time | What to say |
|---|---|---|---|
| 1. Pairs | `rl_pairs.py::live` | ~5:00 | The frozen SFT model writes 4 answers per prompt. A bigger open model (Qwen2.5-7B) scores each one and compares the best and worst in both A/B orders; a pair is kept only if both orders agree. Prints ~350 clean (prompt, chosen, rejected) triplets from 600 prompts. |
| 2. DPO | `rl_dpo.py::train` | ~1:30 | No reward model, no rollouts: one loss, `-log sigmoid(beta * (logratio_chosen - logratio_rejected))`. beta 0.3 is the KL anchor. Watch `reward_acc` rise. |
| 3. Eval | `rl_eval.py::compare` | ~3:40 | Same 100 held-out questions, judged by a *different* model (Phi-3.5). Expect SFT vs DPO win about 2:1 on decisive comparisons; pass rate stays about equal. |

## If something goes wrong
- **Modal slow / pairs step not finished by minute 6:** Ctrl-C, run `bash live_demo.sh fallback` (reuses the pre-built pairs, saves ~5 min).
- **Network drop (`getaddrinfo failed`):** it is local DNS, not your code. Re-run the step. For long jobs add `--detach` to `modal run` and read results with `modal volume get slm-125m /rl/<file>.json rl/ --force`.
- **Eval too slow:** use `--per-task 10` (50 questions, ~2 min). With 50 questions the win-rate is noisy, so say so.
- **Total failure:** show the precomputed table below and `rl/final_phi.json`; the checkpoint `dpo/live1` and `dpo/v2_b0.3_lr2` are on the volume.

## Precomputed numbers to show (300 questions, two judges)
| Model | Win vs SFT (Phi / Qwen) | ppl (SFT 3.054) |
|---|---|---|
| DPO v2, beta 0.3, lr 2e-6 | 69% / 64% | 3.30 |
| DPO v1, beta 0.3 | 63% / 67% | 3.215 |
| DPO v1 + RPO (alpha 1) | 67% / 68% | 3.27 |
| RAFT | 66% / 67% | 3.29 |
| PPO lr 1e-6 | 63% / 60% | 3.16 |
| PPO lr 3e-6 | 77% / 70% | 3.72 (answers shrink to 22 words: drift) |
| Best-of-8 at inference | 52% / 52% | n/a |

## Talking points that are true, and ones to avoid
- True: DPO wins roughly 2:1 against SFT under two different judges; beta 0.3 beats 0.1; beta 0.05 collapses (unanswerable 0.85 -> 0.45); round 2 of DPO did not help; DPO's perplexity gets worse as it gets stronger.
- Avoid: "pass rate improved". The two judges disagree on extract (Phi 0.52 -> 0.8, Qwen 0.17 -> 0.27). Differences between the top DPO variants (64-69%) are within noise at n=300.
- Reproducibility: one seed, LLM judges, 125M model.

## Files
`rl_pairs.py` (pairs) · `rl_dpo.py` (DPO/RPO) · `rl_rm.py` · `rl_ppo.py` · `rl_raft.py` · `rl_eval.py` (win rate, BoN) · `rl_ppl.py` · `rl_common.py`.
Checkpoints: `/checkpoints/rl/{dpo,ppo,raft,rm}/` on volume `slm-125m`.

#!/usr/bin/env bash
# Live-lecture RLAIF demo for the 125M SLM. Rehearsed total: ~10 min (pairs 5:00, DPO 1:30, eval 3:40).
#   bash live_demo.sh            # full run
#   bash live_demo.sh fallback   # skip pair building, reuse the pre-built pairs (saves ~5 min)
export MSYS_NO_PATHCONV=1 PYTHONIOENCODING=utf-8
TAG=${TAG:-demo$(date +%H%M)}          # fresh checkpoint name each run
t0=$(date +%s); step() { echo; echo "=== [$(( $(date +%s) - t0 ))s] $1"; }

if [ "$1" != "fallback" ]; then
  step "1/3 Build preference pairs: SFT model writes 4 answers/prompt, Qwen2.5-7B judges (both A/B orders)"
  modal run rl_pairs.py::live --tag "$TAG" 2>&1 | grep -E "^\{|kept|prompts" | tail -n 3
  DATA=$TAG
else
  DATA=live                              # pre-built pairs already on the volume (/rl/live)
fi

step "2/3 DPO: beta 0.3, lr 5e-6, 3 epochs"
modal run rl_dpo.py::train --data "$DATA" --tag "$TAG" --beta 0.3 --lr 5e-6 --epochs 3 2>&1 | grep -E "^epoch|^before|Traceback"

step "3/3 Eval vs SFT on 100 held-out questions (Phi-3.5 judge, both orders)"
modal run rl_eval.py::compare --tags "dpo/$TAG" --per-task 20 --out-name "live_$TAG" 2>&1 | grep -E "^EVAL|^model|^sft|^dpo|vs SFT|Traceback"
step "DONE"

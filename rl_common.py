"""Shared helpers for the RL scripts: prompt template, tokenisation, programmatic reward, reward-model class."""
from __future__ import annotations

import re

import torch
import torch.nn as nn

TEMPLATE = "### Passage:\n{passage}\n\n### Question:\n{instruction}\n\n### Answer:\n"
ABSTAIN = re.compile(
    r"(does not|doesn't|do not|not)\s+(explicitly\s+)?(state|provide|mention|specify|say|contain|"
    r"include|address|indicate|describe|discuss|identify|report|disclose|give)"
    r"|no information|not (stated|mentioned|specified|provided)")


def prog_reward(task: str, passage: str, text: str) -> float:
    """Verifiable extras in [-3, 3]. unanswerable: abstain +3 / else -3. extract/summarize: share of answer words found in the passage."""
    if task == "unanswerable":
        return 3.0 if ABSTAIN.search(text.lower()) else -3.0
    if task in ("extract", "summarize"):
        w = re.findall(r"\w+", text.lower())
        if not w:
            return -3.0
        vocab = set(re.findall(r"\w+", passage.lower()))
        return 3.0 * (sum(x in vocab for x in w) / len(w)) - 1.5
    return 0.0


def encode(tok, prompt: str, ans: str, finished: bool = True, max_len: int = 1024):
    """-> (ids, prompt_len); identical to SFT tokenisation (no BOS, EOS appended)."""
    p = tok(prompt, add_special_tokens=False).input_ids
    a = tok(ans, add_special_tokens=False).input_ids + ([1] if finished else [])
    a = a[: max(8, max_len - len(p))]
    p = p[: max_len - len(a)]
    return p + a, len(p)


class RewardModel(nn.Module):
    """SFT backbone + scalar head on the last real token (right-padded input)."""

    def __init__(self, backbone, hidden: int):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(hidden, 1)
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, x, att):
        h = self.backbone(input_ids=x, attention_mask=att).last_hidden_state
        idx = att.sum(1) - 1
        return self.head(h[torch.arange(len(x), device=x.device), idx]).squeeze(-1)


def pad_batch(seqs, pad: int = 2):
    L = max(len(s) for s in seqs)
    x = torch.full((len(seqs), L), pad, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = torch.tensor(s)
        att[i, :len(s)] = 1
    return x, att


def load_rm(path: str, sft_path: str):
    from transformers import LlamaForCausalLM
    bb = LlamaForCausalLM.from_pretrained(sft_path, torch_dtype=torch.float32).model
    rm = RewardModel(bb, bb.config.hidden_size)
    sd = torch.load(f"{path}/rm.pt", map_location="cpu")
    rm.load_state_dict(sd["state"])
    return rm, sd["mu"], sd["sd"]

"""RLAIF step 5: PPO (plain PyTorch) against the learned reward model + verifiable programmatic reward.

  modal run rl_ppo.py::train --rm-tag rm2 --data v2 --steps 80 --tag ppo1

policy = SFT checkpoint (+ value head on the same backbone), ref = frozen SFT copy, reward = (RM - mu)/sd + prog_w * prog/3 - 1[unfinished]
Per-token reward = -kl_coef * (logp - logp_ref); sequence reward added on the last response token; GAE(gamma=1, lambda=0.95);
clipped surrogate + clipped value loss; adaptive KL coefficient. Prompts: the v2 train prompts (never the eval set).
"""
from __future__ import annotations

import modal

import config

app = modal.App("slm-rl-ppo")
volume = modal.Volume.from_name(config.VOLUME_NAME, create_if_missing=True)
RL = f"{config.DATA_ROOT}/rl"
TOK_PATH = f"{config.DATA_ROOT}/tokenizer_sredhat/tokenizer.json"
SFT_CKPT = f"{config.CKPT_DIR}/sft/run1/best"
OUT = f"{config.CKPT_DIR}/rl/ppo"
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.5.1", "transformers==4.46.3", "numpy==1.26.4", "safetensors", "tokenizers")
         .add_local_python_source("config", "rl_common"))


@app.function(image=image, volumes={config.DATA_ROOT: volume}, gpu="A10G", timeout=60 * 60)
def run_ppo(rm_tag: str = "rm2", data: str = "v2", steps: int = 80, batch: int = 32, ppo_epochs: int = 2,
            mini: int = 16, lr: float = 1e-6, vlr: float = 5e-6, kl_coef: float = 0.05, target_kl: float = 4.0,
            clip: float = 0.2, max_new: int = 96, temp: float = 1.0, prog_w: float = 0.5, tag: str = "ppo1",
            base: str = SFT_CKPT, seed: int = 1337) -> dict:
    import copy, json, os, random, time
    import torch, torch.nn as nn
    from transformers import LlamaForCausalLM, PreTrainedTokenizerFast
    import rl_common as C

    volume.reload()
    t0 = time.time()
    random.seed(seed); torch.manual_seed(seed)
    tok = PreTrainedTokenizerFast(tokenizer_file=TOK_PATH, bos_token="<|bos|>", eos_token="<|eos|>",
                                  pad_token="<|pad|>", unk_token="<|unk|>")
    tok.padding_side = "left"
    cands = [json.loads(l) for l in open(f"{RL}/{data}/candidates.jsonl", encoding="utf-8") if l.strip()]
    prompts = [r for r in cands if len(tok(r["prompt"], add_special_tokens=False).input_ids) <= 800]
    print(f"prompts={len(prompts)}", flush=True)

    policy = LlamaForCausalLM.from_pretrained(base, torch_dtype=torch.float32).cuda()
    policy.config.use_cache = True
    vhead = nn.Linear(policy.config.hidden_size, 1).cuda()
    nn.init.zeros_(vhead.weight); nn.init.zeros_(vhead.bias)
    ref = LlamaForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16).cuda().eval()
    rm, mu, sd = C.load_rm(f"{config.CKPT_DIR}/rl/rm/{rm_tag}", SFT_CKPT)
    rm = rm.cuda().eval()
    for p in list(ref.parameters()) + list(rm.parameters()):
        p.requires_grad_(False)
    opt = torch.optim.AdamW([{"params": policy.parameters(), "lr": lr}, {"params": vhead.parameters(), "lr": vlr}],
                            weight_decay=0.0, betas=(0.9, 0.95))

    def fwd(model, x, att, with_v=False):
        pos = (att.cumsum(1) - 1).clamp(min=0)
        h = model.model(input_ids=x, attention_mask=att, position_ids=pos).last_hidden_state
        lg = model.lm_head(h)
        return (lg, vhead(h.float()).squeeze(-1)) if with_v else lg

    def token_logp(lg, x, plen):
        lp = torch.log_softmax(lg[:, plen - 1:-1].float(), -1)
        return lp.gather(-1, x[:, plen:, None]).squeeze(-1)

    log, kl_c = [], kl_coef
    for step in range(1, steps + 1):
        batch_rows = random.sample(prompts, batch)
        enc = tok([r["prompt"] for r in batch_rows], return_tensors="pt", padding=True, add_special_tokens=False,
                  return_token_type_ids=False).to("cuda")
        plen = enc.input_ids.shape[1]
        policy.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            g = policy.generate(**enc, max_new_tokens=min(max_new, 1020 - plen), do_sample=True, temperature=temp,
                                top_p=1.0, top_k=0, eos_token_id=1, pad_token_id=2)
        resp = g[:, plen:]
        is_eos = resp == 1
        first = torch.where(is_eos.any(1), is_eos.float().argmax(1), torch.full((len(resp),), resp.shape[1] - 1, device="cuda"))
        ar = torch.arange(resp.shape[1], device="cuda")[None]
        rmask = (ar <= first[:, None]).float()
        finished = is_eos.any(1)
        resp = torch.where(rmask.bool(), resp, torch.full_like(resp, 2))
        x = torch.cat([enc.input_ids, resp], 1)
        att = torch.cat([enc.attention_mask, rmask.long()], 1)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            lg, val = fwd(policy, x, att, True)
            old_lp = token_logp(lg, x, plen)
            old_v = val[:, plen - 1:-1]
            ref_lp = token_logp(fwd(ref, x, att), x, plen)
            # rewards
            seqs, texts = [], []
            for i in range(len(x)):
                seqs.append(x[i][att[i] == 1].tolist())
                ids = resp[i][rmask[i].bool()].tolist()
                texts.append(tok.decode([t for t in ids if t != 1], skip_special_tokens=True).strip())
            rx, ratt = C.pad_batch(seqs)
            rm_raw = rm(rx.cuda(), ratt.cuda()).float()
        rm_s = ((rm_raw - mu) / sd).clamp(-5, 5)
        prog = torch.tensor([C.prog_reward(r["task"], r["passage"], t) for r, t in zip(batch_rows, texts)], device="cuda")
        seq_r = rm_s + prog_w * prog / 3.0 - (~finished).float()
        kl_tok = (old_lp - ref_lp) * rmask
        rew = -kl_c * kl_tok
        last = first.long()
        rew[torch.arange(len(x)), last] += seq_r
        # GAE
        adv = torch.zeros_like(rew); gae = torch.zeros(len(x), device="cuda")
        for t in reversed(range(rew.shape[1])):
            nv = old_v[:, t + 1] * rmask[:, t + 1] if t + 1 < rew.shape[1] else 0.0
            delta = rew[:, t] + nv - old_v[:, t]
            gae = delta + 0.95 * gae * (rmask[:, t + 1] if t + 1 < rew.shape[1] else 0.0)
            adv[:, t] = gae
        adv = adv * rmask
        ret = adv + old_v
        n = rmask.sum()
        m_, s_ = (adv.sum() / n), ((((adv - (adv.sum() / n)) ** 2) * rmask).sum() / n).sqrt()
        adv = ((adv - m_) / (s_ + 1e-8)) * rmask
        # PPO epochs
        policy.train(); clipfrac, pgl, vfl = [], [], []
        for _ in range(ppo_epochs):
            perm = torch.randperm(len(x))
            for s in range(0, len(x), mini):
                ix = perm[s:s + mini].cuda()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg2, v2 = fwd(policy, x[ix], att[ix], True)
                nlp = token_logp(lg2, x[ix], plen)
                nv_ = v2[:, plen - 1:-1]
                mk = rmask[ix]
                ratio = torch.exp(nlp - old_lp[ix])
                a = adv[ix]
                pg = -torch.min(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a)
                pg = (pg * mk).sum() / mk.sum()
                vc = old_v[ix] + (nv_ - old_v[ix]).clamp(-0.2, 0.2)
                vf = 0.5 * (torch.max((nv_ - ret[ix]) ** 2, (vc - ret[ix]) ** 2) * mk).sum() / mk.sum()
                loss = pg + 0.1 * vf
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(policy.parameters()) + list(vhead.parameters()), 1.0)
                opt.step(); opt.zero_grad(set_to_none=True)
                clipfrac.append((((ratio - 1).abs() > clip).float() * mk).sum().item() / mk.sum().item())
                pgl.append(pg.item()); vfl.append(vf.item())
        kl_seq = kl_tok.sum(1).mean().item()
        kl_c *= 1 + 0.1 * max(-0.2, min(0.2, kl_seq / target_kl - 1))
        rec = {"step": step, "reward": round(seq_r.mean().item(), 3), "rm": round(rm_s.mean().item(), 3),
               "prog": round(prog.mean().item(), 3), "kl": round(kl_seq, 3), "kl_coef": round(kl_c, 4),
               "finished": round(finished.float().mean().item(), 3), "len": round(rmask.sum(1).mean().item(), 1),
               "clipfrac": round(sum(clipfrac) / len(clipfrac), 3), "vf": round(sum(vfl) / len(vfl), 3),
               "t": round(time.time() - t0)}
        log.append(rec)
        if step % 5 == 0 or step == 1:
            print(rec, flush=True)
        if step % 20 == 0:
            print("  sample:", texts[0][:200].replace("\n", " "), flush=True)
    d = f"{OUT}/{tag}"; os.makedirs(d, exist_ok=True)
    policy.config.use_cache = True
    policy.save_pretrained(d, safe_serialization=True)
    res = {"tag": tag, "steps": steps, "lr": lr, "kl_coef0": kl_coef, "rm_tag": rm_tag, "data": data,
           "first5": log[:5], "last5": log[-5:], "seconds": round(time.time() - t0), "out": d}
    json.dump({"summary": res, "log": log}, open(f"{d}/ppo_log.json", "w")); volume.commit()
    return res


@app.local_entrypoint()
def train(rm_tag: str = "rm2", data: str = "v2", steps: int = 80, lr: float = 1e-6, kl_coef: float = 0.05,
          prog_w: float = 0.5, tag: str = "ppo1", target_kl: float = 4.0):
    import json
    r = run_ppo.remote(rm_tag=rm_tag, data=data, steps=steps, lr=lr, kl_coef=kl_coef, prog_w=prog_w, tag=tag,
                       target_kl=target_kl)
    print(json.dumps(r, indent=1))

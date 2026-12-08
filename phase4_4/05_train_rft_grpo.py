import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phase4_4.modeling_domain_lora import (
    load_domain_lora,
    save_domain_lora,
    set_trainable_domains,
)
from phase4_4.prompt_builder import (
    AD_SYSTEM,
    VIDEO_SYSTEM,
    build_ad_user_prompt,
    build_video_user_prompt,
    format_qwen3_prompt,
)
from phase4_4.reward_fn import (
    HardNegativeMiner,
    compute_verifiable_reward,
    score_pos_and_hard_negs_kv,
)
from phase4_4.sid_utils import (
    FastPid2Sid,
    build_or_load_sid_priors,
    load_yaml,
    parse_think_and_sid,
)


def compute_completion_logprobs(
    model,
    input_ids: torch.Tensor,
    prompt_len: int,
    chunk_size: int = 64,
    need_grad: bool = True,
) -> torch.Tensor:
    """
    Memory-safe per-token log-prob over ONLY the completion slice [prompt_len:].
    Calls backbone model.model(...) -> slices hidden_states -> chunked lm_head + fp32 log_softmax.
    input_ids: [B, T] where T > prompt_len.
    Returns: [B, T - prompt_len] in float32.
    """
    ctx = torch.enable_grad() if need_grad else torch.no_grad()
    with ctx:
        backbone_out = model.model(input_ids=input_ids, use_cache=False)
        hidden = backbone_out.last_hidden_state[:, prompt_len - 1 : -1, :]  # [B, C, H]
        targets = input_ids[:, prompt_len:]  # [B, C]
        B, C, _ = hidden.shape
        out_lps = []
        for s in range(0, C, chunk_size):
            e = min(s + chunk_size, C)
            logits_chunk = model.lm_head(hidden[:, s:e, :]).float()  # [B, c, V] in fp32
            lp_chunk = F.log_softmax(logits_chunk, dim=-1)
            tok_lp = lp_chunk.gather(-1, targets[:, s:e].unsqueeze(-1)).squeeze(-1)  # [B, c]
            out_lps.append(tok_lp)
        return torch.cat(out_lps, dim=1)  # [B, C]


def load_rl_domain_samples(
    splits_dir: Path,
    pid2sid: FastPid2Sid,
    domain: str,
    n_samples: int,
    seed: int = 42,
):
    rng = random.Random(seed)
    df_v = pd.read_parquet(splits_dir / "video_train.parquet")

    # Build uid -> neg_sids map for explicit negative feedback checks
    uid2neg_pids: Dict[int, List[int]] = {}
    for row in df_v.itertuples(index=False):
        mask = row.hist_not_interested
        if mask is not None and any(int(x) == 1 for x in mask):
            negs = [int(p) for p, m in zip(row.hist_pid, mask) if int(m) == 1][-10:]
            if negs:
                uid2neg_pids[int(row.uid)] = negs

    samples = []
    all_target_sids = []

    if domain == "video":
        has_neg, no_neg = [], []
        for i, mask in enumerate(df_v["hist_not_interested"]):
            if mask is not None and any(int(x) == 1 for x in mask):
                has_neg.append(i)
            else:
                no_neg.append(i)
        n_neg = min(len(has_neg), int(round(n_samples * 0.5)))
        n_pos = min(len(no_neg), n_samples - n_neg)
        idxs = rng.sample(has_neg, n_neg) + rng.sample(no_neg, n_pos)
        rng.shuffle(idxs)

        for i in idxs:
            row = df_v.iloc[i]
            t_sid = pid2sid.get_tuple(int(row["target_pid"][0]))
            if t_sid is None:
                continue
            hp = [int(x) for x in row["hist_pid"]][-60:]
            lv = [int(x) for x in row["hist_longview"]][-60:]
            ng = [int(x) for x in row["hist_not_interested"]][-60:]
            neg_pids = [p for p, m in zip(hp, ng) if m == 1]
            neg_sids = {t for p in neg_pids if (t := pid2sid.get_tuple(p)) is not None}
            u_prompt = build_video_user_prompt(pid2sid, hp, hist_longview_mask=lv, hist_not_interested_mask=ng)
            prompt = format_qwen3_prompt(VIDEO_SYSTEM, u_prompt, enable_thinking=True)
            samples.append({
                "uid": int(row["uid"]),
                "domain": "video",
                "prompt": prompt,
                "target_sid": t_sid,
                "neg_hist_sids": neg_sids,
            })
            all_target_sids.append(t_sid)
    else:
        df_a = pd.read_parquet(splits_dir / "ad_train.parquet")
        bkt = {"cold_0": [], "sparse_1_5": [], "freq_gt5": []}
        for i, ha in enumerate(df_a["hist_ad"]):
            l = len(ha) if ha is not None else 0
            if l == 0:
                bkt["cold_0"].append(i)
            elif l <= 5:
                bkt["sparse_1_5"].append(i)
            else:
                bkt["freq_gt5"].append(i)
        n_c0 = min(len(bkt["cold_0"]), int(round(n_samples * 0.45)))
        n_sp = min(len(bkt["sparse_1_5"]), int(round(n_samples * 0.30)))
        n_fr = min(len(bkt["freq_gt5"]), n_samples - n_c0 - n_sp)
        idxs = rng.sample(bkt["cold_0"], n_c0) + rng.sample(bkt["sparse_1_5"], n_sp) + rng.sample(bkt["freq_gt5"], n_fr)
        rng.shuffle(idxs)

        for i in idxs:
            row = df_a.iloc[i]
            t_sid = pid2sid.get_tuple(int(row["target_pid"][0]))
            if t_sid is None:
                continue
            ha = [int(x) for x in row["hist_ad"]][-30:] if row["hist_ad"] is not None else []
            hlv = [int(x) for x in row["hist_longview"]][-60:] if row["hist_longview"] is not None else []
            neg_pids = uid2neg_pids.get(int(row["uid"]), [])[-5:]
            neg_sids = {t for p in neg_pids if (t := pid2sid.get_tuple(p)) is not None}
            u_prompt = build_ad_user_prompt(pid2sid, ha, hlv, hist_not_interested_pids=neg_pids)
            prompt = format_qwen3_prompt(AD_SYSTEM, u_prompt, enable_thinking=True)
            samples.append({
                "uid": int(row["uid"]),
                "domain": "ad",
                "prompt": prompt,
                "target_sid": t_sid,
                "neg_hist_sids": neg_sids,
            })
            all_target_sids.append(t_sid)

    print(f"[RL Data] domain={domain} | loaded={len(samples)} samples")
    return samples, HardNegativeMiner(all_target_sids, seed=seed)


def run_specialize_grpo(
    base_cfg: dict,
    rl_cfg: dict,
    domain: str,
    init_lora_dir: Path,
    save_dir: Path,
    lambda_neg_override: float | None,
    device: torch.device,
):
    paths = base_cfg["paths"]
    grpo_cfg = rl_cfg["grpo"]
    rew_cfg = dict(rl_cfg["reward"])
    if lambda_neg_override is not None:
        rew_cfg["lambda_neg"] = float(lambda_neg_override)

    seed = int(grpo_cfg["seed"]) + (0 if domain == "video" else 17)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    pid2sid = FastPid2Sid(Path(paths["splits_dir"]) / "active_pid2sid.parquet")
    priors = build_or_load_sid_priors(paths["splits_dir"], pid2sid, Path(paths["outputs_dir"]) / "sid_priors.json")
    priors_dom = priors[domain]

    samples, neg_miner = load_rl_domain_samples(
        Path(paths["splits_dir"]), pid2sid, domain, int(grpo_cfg["samples_per_domain"]), seed=seed
    )

    tokenizer = AutoTokenizer.from_pretrained(paths["model_dir"], trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        paths["model_dir"],
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
        trust_remote_code=True,
    ).to(device)
    load_domain_lora(model, init_lora_dir)
    model.set_domain(domain)
    # Snapshot frozen M2 LoRA (~100MB fp16) so KL aligns strictly to M2, NOT M0!
    model.snapshot_ref_lora()
    set_trainable_domains(model, ["shared", domain])
    model.enable_input_require_grads()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=float(grpo_cfg["learning_rate"]), weight_decay=float(grpo_cfg["weight_decay"])
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)

    G = int(grpo_cfg["group_size"])
    max_new = int(grpo_cfg["max_new_tokens"])
    kl_beta = float(grpo_cfg["kl_beta"])
    clip_eps = float(grpo_cfg["clip_eps"])
    grad_accum = int(grpo_cfg["grad_accum_steps"])
    chunk_sz = int(grpo_cfg["log_prob_chunk_size"])
    k_negs = int(grpo_cfg["num_hard_negs"])
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id

    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    optimizer.zero_grad(set_to_none=True)

    logs_r, logs_fmt, logs_hit, logs_rank, logs_kl, logs_loss = [], [], [], [], [], []
    opt_steps = 0

    for idx, sample in enumerate(samples):
        prompt = sample["prompt"]
        target_sid = sample["target_sid"]
        neg_hist = sample["neg_hist_sids"]
        hard_negs = neg_miner.sample(target_sid, k=k_negs)

        enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024, add_special_tokens=False).to(device)
        prompt_ids = enc["input_ids"]  # [1, P]
        prompt_len = prompt_ids.shape[1]

        # 1) Rollout phase (eval mode, use_cache=True, G=4 parallel sequences)
        model.eval()
        model.gradient_checkpointing_disable()
        with torch.no_grad():
            prompt_rep = prompt_ids.repeat(G, 1)
            gen_out = model.generate(
                input_ids=prompt_rep,
                attention_mask=torch.ones_like(prompt_rep),
                max_new_tokens=max_new,
                do_sample=True,
                temperature=float(grpo_cfg["temperature"]),
                top_p=float(grpo_cfg["top_p"]),
                eos_token_id=eos_id,
                pad_token_id=pad_id,
                use_cache=True,
            )

        comp_ids = gen_out[:, prompt_len:]  # [G, C]
        if comp_ids.shape[1] == 0:
            continue

        # 2) Compute verifiable rewards for each of G rollouts
        rewards = []
        comp_lens = []
        for g in range(G):
            row_ids = comp_ids[g].tolist()
            # Trim after first eos_id
            if eos_id in row_ids:
                end_pos = row_ids.index(eos_id) + 1
            else:
                end_pos = len(row_ids)
            comp_lens.append(max(1, end_pos))
            gen_txt = tokenizer.decode(row_ids[:end_pos], skip_special_tokens=False)

            think_body, pred_sid = parse_think_and_sid(gen_txt)
            rank_info = None
            if think_body is not None and pred_sid is not None and "</think>" in gen_txt:
                think_prefix = gen_txt.split("</think>")[0] + "</think>\n\n"
                rank_info = score_pos_and_hard_negs_kv(
                    model, tokenizer, prompt + think_prefix, target_sid, hard_negs, priors_dom, device=device, alpha=0.2
                )

            # Count think tokens up to </think>
            think_tok_len = row_ids.index(151668) if 151668 in row_ids else end_pos
            r_val, r_info = compute_verifiable_reward(
                gen_txt, think_tok_len, target_sid, neg_hist, domain, rew_cfg, rank_info=rank_info
            )
            rewards.append(r_val)
            logs_r.append(r_val)
            logs_fmt.append(1.0 if r_info["fmt_ok"] else 0.0)
            logs_hit.append(r_info["r_hit"])
            logs_rank.append(r_info["r_rank"])

        r_tensor = torch.tensor(rewards, dtype=torch.float32, device=device)
        std_r = r_tensor.std()
        if std_r < 1e-6:
            # All G rollouts got identical reward -> zero advantage, skip backward!
            continue
        adv = (r_tensor - r_tensor.mean()) / (std_r + 1e-6)  # [G]

        # Build completion mask [G, C]
        C = comp_ids.shape[1]
        comp_mask = torch.zeros((G, C), dtype=torch.float32, device=device)
        for g, L in enumerate(comp_lens):
            comp_mask[g, :L] = 1.0

        # 3) Compute old_logp (active, no_grad) & ref_logp (frozen M2 LoRA, no_grad)
        with torch.no_grad():
            old_logp = compute_completion_logprobs(model, gen_out, prompt_len, chunk_size=chunk_sz, need_grad=False)
            with model.use_ref_lora():
                ref_logp = compute_completion_logprobs(model, gen_out, prompt_len, chunk_size=chunk_sz, need_grad=False)

        # 4) Policy update (train mode + gradient checkpointing)
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        cur_logp = compute_completion_logprobs(model, gen_out, prompt_len, chunk_size=chunk_sz, need_grad=True)

        log_ratio = torch.clamp(cur_logp - old_logp, -20.0, 20.0)
        ratio = torch.exp(log_ratio)
        adv_exp = adv.unsqueeze(1)  # [G, 1]
        surr1 = ratio * adv_exp
        surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_exp
        pg_loss = -torch.min(surr1, surr2)

        # Unbiased KL estimator: exp(ref - cur) - (ref - cur) - 1
        kl_diff = torch.clamp(ref_logp - cur_logp, -20.0, 20.0)
        kl_per_tok = torch.exp(kl_diff) - kl_diff - 1.0

        tok_loss = (pg_loss + kl_beta * kl_per_tok) * comp_mask
        loss = tok_loss.sum() / comp_mask.sum().clamp_min(1.0)

        scaler.scale(loss / grad_accum).backward()
        logs_kl.append(float((kl_per_tok * comp_mask).sum().item() / comp_mask.sum().clamp_min(1.0).item()))
        logs_loss.append(float(loss.detach().item()))

        if (idx + 1) % grad_accum == 0 or (idx + 1) == len(samples):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, float(grpo_cfg["max_grad_norm"]))
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            opt_steps += 1

            if opt_steps % int(grpo_cfg["log_every"]) == 0 or opt_steps == 1:
                peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                el_m = (time.time() - t0) / 60.0
                print(
                    f"[GRPO-{domain}] sample={idx+1}/{len(samples)} opt={opt_steps} "
                    f"R={np.mean(logs_r[-40:]):.3f} fmt={np.mean(logs_fmt[-40:]):.2f} "
                    f"hit={np.mean(logs_hit[-40:]):.3f} rank={np.mean(logs_rank[-40:]):.3f} "
                    f"kl={np.mean(logs_kl[-10:]):.4f} vram={peak_gb:.2f}GB t={el_m:.1f}m",
                    flush=True,
                )

    save_domain_lora(model, save_dir)
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    meta = {
        "stage": "specialize_grpo",
        "domain": domain,
        "lambda_neg": rew_cfg["lambda_neg"],
        "samples": len(samples),
        "opt_steps": opt_steps,
        "mean_reward": round(float(np.mean(logs_r)) if logs_r else 0.0, 4),
        "fmt_rate": round(float(np.mean(logs_fmt)) if logs_fmt else 0.0, 4),
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "peak_vram_gb": round(peak_gb, 2),
    }
    (save_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"=== Finished Specialize GRPO-{domain}: {meta} ===")


def run_unify_rft_dpo(
    base_cfg: dict,
    rl_cfg: dict,
    m2_dir: Path,
    m3_video_dir: Path,
    m3_ad_dir: Path,
    save_dir: Path,
    lambda_neg_override: float | None,
    device: torch.device,
):
    paths = base_cfg["paths"]
    grpo_cfg = rl_cfg["grpo"]
    uni_cfg = rl_cfg["unify"]
    rew_cfg = dict(rl_cfg["reward"])
    if lambda_neg_override is not None:
        rew_cfg["lambda_neg"] = float(lambda_neg_override)

    seed = int(uni_cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    pid2sid = FastPid2Sid(Path(paths["splits_dir"]) / "active_pid2sid.parquet")
    priors = build_or_load_sid_priors(paths["splits_dir"], pid2sid, Path(paths["outputs_dir"]) / "sid_priors.json")
    tokenizer = AutoTokenizer.from_pretrained(paths["model_dir"], trust_remote_code=True)
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id

    model = AutoModelForCausalLM.from_pretrained(
        paths["model_dir"],
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
        trust_remote_code=True,
    ).to(device)

    # Phase A: Collect (chosen, rejected) trajectories from M3a (video) and M3b (ad)
    pairs_cache = save_dir / "unify_pairs.parquet"
    if pairs_cache.exists():
        print(f"[Unify] Loading cached teacher trajectories from {pairs_cache}")
        df_pairs = pd.read_parquet(pairs_cache)
    else:
        pair_rows = []
        n_per_dom = int(uni_cfg["samples_per_domain"])
        G = int(grpo_cfg["group_size"])
        max_new = int(grpo_cfg["max_new_tokens"])

        for dom, spec_dir in [("video", m3_video_dir), ("ad", m3_ad_dir)]:
            load_domain_lora(model, spec_dir)
            model.set_domain(dom)
            model.eval()
            samples, neg_miner = load_rl_domain_samples(
                Path(paths["splits_dir"]), pid2sid, dom, n_per_dom, seed=seed + (101 if dom == "video" else 202)
            )
            priors_dom = priors[dom]
            for sample in tqdm(samples, desc=f"Unify-Collect-{dom}"):
                prompt = sample["prompt"]
                target_sid = sample["target_sid"]
                neg_hist = sample["neg_hist_sids"]
                hard_negs = neg_miner.sample(target_sid, k=int(grpo_cfg["num_hard_negs"]))

                enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024, add_special_tokens=False).to(device)
                prompt_ids = enc["input_ids"]
                prompt_len = prompt_ids.shape[1]
                with torch.no_grad():
                    gen_out = model.generate(
                        input_ids=prompt_ids.repeat(G, 1),
                        attention_mask=torch.ones((G, prompt_len), dtype=torch.long, device=device),
                        max_new_tokens=max_new,
                        do_sample=True,
                        temperature=0.75,
                        top_p=0.95,
                        eos_token_id=eos_id,
                        pad_token_id=pad_id,
                        use_cache=True,
                    )
                scored = []
                for g in range(G):
                    row_ids = gen_out[g, prompt_len:].tolist()
                    end_pos = row_ids.index(eos_id) + 1 if eos_id in row_ids else len(row_ids)
                    gen_txt = tokenizer.decode(row_ids[:end_pos], skip_special_tokens=False).replace("<|im_end|>", "").strip()
                    think_body, pred_sid = parse_think_and_sid(gen_txt)
                    rank_info = None
                    if think_body is not None and pred_sid is not None and "</think>" in gen_txt:
                        t_pref = gen_txt.split("</think>")[0] + "</think>\n\n"
                        rank_info = score_pos_and_hard_negs_kv(
                            model, tokenizer, prompt + t_pref, target_sid, hard_negs, priors_dom, device=device, alpha=0.2
                        )
                    think_tok_len = row_ids.index(151668) if 151668 in row_ids else end_pos
                    rv, ri = compute_verifiable_reward(
                        gen_txt, think_tok_len, target_sid, neg_hist, dom, rew_cfg, rank_info=rank_info
                    )
                    scored.append((rv, ri["fmt_ok"], gen_txt))

                scored.sort(key=lambda x: x[0], reverse=True)
                best_r, best_ok, best_txt = scored[0]
                worst_r, _, worst_txt = scored[-1]
                if best_ok:
                    pair_rows.append({
                        "domain": dom,
                        "is_replay": False,
                        "prompt": prompt,
                        "chosen": best_txt,
                        "rejected": worst_txt if (best_r - worst_r > 0.05) else "",
                        "best_reward": best_r,
                        "worst_reward": worst_r,
                    })

        df_pairs = pd.DataFrame(pair_rows)
        save_dir.mkdir(parents=True, exist_ok=True)
        df_pairs.to_parquet(pairs_cache, index=False)
        print(f"[Unify] Collected {len(df_pairs)} valid chosen trajectories ({(df_pairs['rejected']!='').sum()} DPO pairs)")

    # Phase B: Mix 20% /no_think replay samples from M1/M2 dataset so M4 preserves /no_think mode!
    n_replay = int(round(len(df_pairs) * float(uni_cfg["no_think_replay_ratio"])))
    df_nt = pd.read_parquet(Path(paths["synthetic_cot_dir"]) / "sft_non_think_train.parquet")
    df_nt_sub = df_nt.sample(n=min(n_replay, len(df_nt)), random_state=seed)
    replay_rows = []
    for r in df_nt_sub.to_dict(orient="records"):
        p_str = format_qwen3_prompt(r["system_prompt"], r["user_prompt"], enable_thinking=False)
        replay_rows.append({
            "domain": r["domain"],
            "is_replay": True,
            "prompt": p_str,
            "chosen": r["assistant_response"],
            "rejected": "",
            "best_reward": 1.0,
            "worst_reward": 0.0,
        })
    all_rows = df_pairs.to_dict(orient="records") + replay_rows
    random.shuffle(all_rows)
    print(f"[Unify] Total training items={len(all_rows)} (think={len(df_pairs)}, no_think_replay={len(replay_rows)})")

    # Phase C: Initialize from M2, snapshot M2 LoRA as DPO Reference, jointly train shared + video + ad
    load_domain_lora(model, m2_dir)
    model.snapshot_ref_lora()
    set_trainable_domains(model, ["shared", "video", "ad"])
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=float(uni_cfg["learning_rate"]), weight_decay=0.01
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)

    dpo_beta = float(uni_cfg["dpo_beta"])
    rft_w = float(uni_cfg["rft_weight"])
    dpo_w = float(uni_cfg["dpo_weight"])
    grad_accum = int(uni_cfg["grad_accum_steps"])
    chunk_sz = int(grpo_cfg["log_prob_chunk_size"])

    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    optimizer.zero_grad(set_to_none=True)
    losses = []
    opt_steps = 0

    for ep in range(int(uni_cfg["epochs"])):
        random.shuffle(all_rows)
        model.train()
        for idx, row in enumerate(all_rows):
            model.set_domain(row["domain"])
            p_ids = tokenizer.encode(row["prompt"], add_special_tokens=False)[-1024:]
            c_ids = tokenizer.encode(f"{row['chosen']}<|im_end|>\n", add_special_tokens=False)[:200]
            if not c_ids:
                continue
            full_c = torch.tensor([p_ids + c_ids], dtype=torch.long, device=device)
            p_len = len(p_ids)

            # RFT (NLL on chosen)
            cur_lp_c = compute_completion_logprobs(model, full_c, p_len, chunk_size=chunk_sz, need_grad=True)
            loss_rft = -cur_lp_c.mean()
            loss_total = rft_w * loss_rft

            # Pairwise DPO when rejected exists
            if row["rejected"]:
                r_ids = tokenizer.encode(f"{row['rejected']}<|im_end|>\n", add_special_tokens=False)[:200]
                if r_ids:
                    full_r = torch.tensor([p_ids + r_ids], dtype=torch.long, device=device)
                    cur_lp_r = compute_completion_logprobs(model, full_r, p_len, chunk_size=chunk_sz, need_grad=True)
                    with torch.no_grad():
                        with model.use_ref_lora():
                            ref_lp_c = compute_completion_logprobs(model, full_c, p_len, chunk_size=chunk_sz, need_grad=False)
                            ref_lp_r = compute_completion_logprobs(model, full_r, p_len, chunk_size=chunk_sz, need_grad=False)
                    # Length-normalized DPO margin for stability
                    dpo_margin = dpo_beta * (
                        (cur_lp_c.mean() - ref_lp_c.mean()) - (cur_lp_r.mean() - ref_lp_r.mean())
                    )
                    loss_dpo = -F.logsigmoid(dpo_margin)
                    loss_total = loss_total + dpo_w * loss_dpo

            scaler.scale(loss_total / grad_accum).backward()
            losses.append(float(loss_total.detach().item()))

            if (idx + 1) % grad_accum == 0 or (idx + 1) == len(all_rows):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                opt_steps += 1
                if opt_steps % 20 == 0 or opt_steps == 1:
                    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                    print(
                        f"[Unify] ep={ep+1} step={idx+1}/{len(all_rows)} opt={opt_steps} "
                        f"loss={np.mean(losses[-20:]):.4f} vram={peak_gb:.2f}GB t={(time.time()-t0)/60:.1f}m",
                        flush=True,
                    )

    save_domain_lora(model, save_dir)
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    meta = {
        "stage": "unify_rft_dpo",
        "lambda_neg": rew_cfg["lambda_neg"],
        "think_rows": len(df_pairs),
        "replay_rows": len(replay_rows),
        "opt_steps": opt_steps,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "peak_vram_gb": round(peak_gb, 2),
    }
    (save_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"=== Finished Unify RFT+DPO -> {save_dir}: {meta} ===")


def main():
    parser = argparse.ArgumentParser(description="Phase 4-4 Stage 2 Specialize-then-Unify GRPO/RFT")
    parser.add_argument("--config", default="phase4_4/config/rft_grpo.yaml")
    parser.add_argument("--stage", choices=["specialize", "unify"], required=True)
    parser.add_argument("--domain", choices=["video", "ad"], default="video")
    parser.add_argument("--init_lora", default=None)
    parser.add_argument("--m3_video_lora", default=None)
    parser.add_argument("--m3_ad_lora", default=None)
    parser.add_argument("--save_dir", required=True)
    parser.add_argument("--lambda_neg", type=float, default=None, help="Override lambda_neg (set 0.0 for M5b)")
    parser.add_argument("--samples_override", type=int, default=None)
    args = parser.parse_args()

    rl_cfg = load_yaml(args.config)
    base_cfg = load_yaml(rl_cfg["base_config"])
    if args.samples_override is not None:
        rl_cfg["grpo"]["samples_per_domain"] = args.samples_override
        rl_cfg["unify"]["samples_per_domain"] = args.samples_override

    device = torch.device("cuda:0")
    ckpts = Path(base_cfg["paths"]["checkpoints_dir"])

    if args.stage == "specialize":
        init_dir = Path(args.init_lora) if args.init_lora else (ckpts / "sft_cot_mixed")
        run_specialize_grpo(base_cfg, rl_cfg, args.domain, init_dir, Path(args.save_dir), args.lambda_neg, device)
    else:
        m2_dir = Path(args.init_lora) if args.init_lora else (ckpts / "sft_cot_mixed")
        m3v = Path(args.m3_video_lora) if args.m3_video_lora else (ckpts / "rft_spec_video")
        m3a = Path(args.m3_ad_lora) if args.m3_ad_lora else (ckpts / "rft_spec_ad")
        run_unify_rft_dpo(base_cfg, rl_cfg, m2_dir, m3v, m3a, Path(args.save_dir), args.lambda_neg, device)


if __name__ == "__main__":
    main()

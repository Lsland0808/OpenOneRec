import argparse
import json
import time
from pathlib import Path
from typing import List, Set, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from peft import PeftModel
from torch.optim import AdamW
from transformers import AutoModelForCausalLM, AutoTokenizer

from sid_utils import (
    AD_SYSTEM,
    VIDEO_SYSTEM,
    FastPid2Sid,
    build_ad_user_prompt,
    build_video_user_prompt,
    constrained_beam_k_sid,
    format_qwen3_think,
    load_config,
    set_seed,
    sliced_token_logprobs_fp32,
    truncate_prompt_ids_keep_tail,
)


def collect_forbidden_uids(data_root: Path) -> Set[int]:
    forbidden: Set[int] = set()
    for p in [
        data_root / "processed/splits/video_val.parquet",
        data_root / "processed/splits/ad_val.parquet",
        data_root / "processed/track_a/video_test_queries.parquet",
        data_root / "processed/track_a/ad_test_queries.parquet",
    ]:
        if p.exists():
            col = pq.read_table(p, columns=["uid"])["uid"].to_numpy(zero_copy_only=False)
            forbidden.update(int(x) for x in col)
    return forbidden


def build_or_load_rl_dataset(cfg: dict, pid2sid: FastPid2Sid, smoke: bool) -> pd.DataFrame:
    data_root = Path(cfg["data_root"])
    work_root = Path(cfg["work_root"])
    out_path = work_root / "data_rl" / ("grpo_train_smoke.parquet" if smoke else "grpo_train.parquet")
    if out_path.exists():
        return pd.read_parquet(out_path)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    s3 = cfg["stage3_rl"]
    n_v = 8 if smoke else int(s3["n_video"])
    n_a = 8 if smoke else int(s3["n_ad"])

    forbidden_uids = collect_forbidden_uids(data_root)
    df_v = pd.read_parquet(data_root / "processed/splits/video_train.parquet")
    df_a = pd.read_parquet(data_root / "processed/splits/ad_train.parquet")
    df_v = df_v[~df_v["uid"].isin(forbidden_uids)].reset_index(drop=True)
    df_a = df_a[~df_a["uid"].isin(forbidden_uids)].reset_index(drop=True)

    rng = np.random.default_rng(cfg["seed"] + 2)
    records = []

    # Video samples (pure SID, NO caption requirement)
    v_idx = rng.choice(len(df_v), size=min(n_v * 2, len(df_v)), replace=False)
    vc = 0
    for idx in v_idx:
        if vc >= n_v:
            break
        row = df_v.iloc[idx]
        tgt_pid, tgt_tup = None, None
        for tp in list(row["target_pid"]):
            t = pid2sid.get_tuple(int(tp))
            if t is not None:
                tgt_pid, tgt_tup = int(tp), t
                break
        if tgt_tup is None:
            continue
        hist_pid = [int(x) for x in list(row["hist_pid"])]
        ni = [int(x) for x in list(row["hist_not_interested"])]
        neg_ab = []
        if len(ni) == len(hist_pid):
            for p, f in zip(hist_pid[-100:], ni[-100:]):
                if f == 1:
                    nt = pid2sid.get_tuple(p)
                    if nt is not None:
                        neg_ab.append((nt[0], nt[1]))
        usr = build_video_user_prompt(pid2sid, hist_pid, max_hist=100, hist_not_interested=ni)
        records.append({
            "domain": "video",
            "uid": int(row["uid"]),
            "prompt": format_qwen3_think(VIDEO_SYSTEM, usr),
            "tgt_a": tgt_tup[0],
            "tgt_b": tgt_tup[1],
            "tgt_c": tgt_tup[2],
            "neg_ab_json": json.dumps(list(set(neg_ab))[:20]),
        })
        vc += 1

    # Ad samples (FULL inclusion of 43.09% no-Caption ads! Stratified cold_0/sparse/freq)
    ad_lens = df_a["hist_ad"].apply(len).to_numpy()
    idx_c0 = np.where(ad_lens == 0)[0]
    idx_sp = np.where((ad_lens >= 1) & (ad_lens <= 5))[0]
    idx_fr = np.where(ad_lens > 5)[0]
    a_pool = np.concatenate([
        rng.choice(idx_c0, size=min(int(n_a * 0.5), len(idx_c0)), replace=False),
        rng.choice(idx_sp, size=min(int(n_a * 0.35), len(idx_sp)), replace=False),
        rng.choice(idx_fr, size=min(int(n_a * 0.5), len(idx_fr)), replace=False),
    ])
    rng.shuffle(a_pool)
    ac = 0
    for idx in a_pool:
        if ac >= n_a:
            break
        row = df_a.iloc[idx]
        tgt_tup = None
        for tp in list(row["target_pid"]):
            t = pid2sid.get_tuple(int(tp))
            if t is not None:
                tgt_tup = t
                break
        if tgt_tup is None:
            continue
        usr = build_ad_user_prompt(pid2sid, [int(x) for x in list(row["hist_longview"])], [int(x) for x in list(row["hist_ad"])], max_lv=60, max_ad=40)
        records.append({
            "domain": "ad",
            "uid": int(row["uid"]),
            "prompt": format_qwen3_think(AD_SYSTEM, usr),
            "tgt_a": tgt_tup[0],
            "tgt_b": tgt_tup[1],
            "tgt_c": tgt_tup[2],
            "neg_ab_json": "[]",
        })
        ac += 1

    rng.shuffle(records)
    df_out = pd.DataFrame(records)
    assert len(set(df_out["uid"].tolist()) & forbidden_uids) == 0, "UID LEAKAGE in Stage 3 RL!"
    df_out.to_parquet(out_path, index=False)
    print(f"[Stage3-RL] Built {len(df_out)} RL prompts (video={vc}, ad={ac}) -> {out_path}")
    return df_out


def compute_reward(
    reward_mode: str,
    beam_cands: List[Tuple[int, int, int, float]],
    tgt_tuple: Tuple[int, int, int],
    domain: str,
    neg_ab_set: Set[Tuple[int, int]],
    ad_weight: float,
    neg_penalty: float,
) -> Tuple[float, bool]:
    if not beam_cands:
        return 0.0, False
    ta, tb, tc = tgt_tuple
    if reward_mode == "pass_reward":
        # Sparse single-point verifiable pass reward (Top-1 exact match only)
        a, b, c, _ = beam_cands[0]
        return 1.0 if (a == ta and b == tb and c == tc) else 0.0, False

    # Rollout-Beam Reward: max_{s_hat in B_K} sum_{l=1}^3 I(s_hat^l == s^l)
    best_match = 0
    for a, b, c, _ in beam_cands:
        m = int(a == ta) + int(b == tb) + int(c == tc)
        if m > best_match:
            best_match = m
            if best_match == 3:
                break
    r = float(best_match)

    if reward_mode in ("rollout_beam_biz", "rollout_beam_ad_only") and domain == "ad":
        r *= ad_weight
    if reward_mode in ("rollout_beam_biz", "rollout_beam_neg_only"):
        if any((a, b) in neg_ab_set for a, b, _, _ in beam_cands[:3]):
            return r - neg_penalty, True
    return r, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="phase4_5/config.yaml")
    ap.add_argument("--reward_mode", choices=["rollout_beam", "pass_reward", "rollout_beam_biz", "rollout_beam_neg_only", "rollout_beam_ad_only"], default="rollout_beam")
    ap.add_argument("--train_seed", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    train_seed = cfg["seed"] if args.train_seed is None else args.train_seed
    set_seed(train_seed)
    data_root = Path(cfg["data_root"])
    work_root = Path(cfg["work_root"])
    p22 = Path(cfg["phase2_2_outputs"])
    s3 = cfg["stage3_rl"]

    t2_dir = work_root / "checkpoints" / ("stage2_ra_smoke" if args.smoke else "stage2_ra")
    suffix = "t3_" + args.reward_mode
    if train_seed != cfg["seed"]:
        suffix += f"_seed{train_seed}"
    ad_weight = float(s3["ad_reward_weight"]) if args.reward_mode in (
        "rollout_beam_biz", "rollout_beam_ad_only") else 1.0
    penalty = float(s3["neg_prefix_penalty"]) if args.reward_mode in (
        "rollout_beam_biz", "rollout_beam_neg_only") else 0.0
    print(f"Training {suffix} seed={train_seed} data_seed={cfg['seed']} "
          f"ad_weight={ad_weight} neg_penalty={penalty} init={t2_dir}", flush=True)
    ckpt_dir = work_root / "checkpoints" / (f"{suffix}_smoke" if args.smoke else suffix)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    with open(p22 / "token_meta.json", "r", encoding="utf-8") as f:
        token_meta = json.load(f)
    tries = torch.load(p22 / "valid_sid_trie.pt", map_location="cpu", weights_only=False)
    pid2sid = FastPid2Sid(data_root / "processed/splits/active_pid2sid.parquet")
    df_rl = build_or_load_rl_dataset(cfg, pid2sid, smoke=args.smoke)

    device = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_path"], trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = int(token_meta["pad_token_id"])
    think_end_id = tokenizer.encode("</think>", add_special_tokens=False)[0]
    im_end_id = int(token_meta["im_end_id"])
    nl2_ids = tokenizer.encode("\n\n", add_special_tokens=False)

    base_model = AutoModelForCausalLM.from_pretrained(
        cfg["model_path"],
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base_model, str(t2_dir), adapter_name="policy", is_trainable=True)
    model.load_adapter(str(t2_dir), adapter_name="ref", is_trainable=False)
    model.set_adapter("policy")
    for n, p in model.named_parameters():
        if "policy" in n and p.requires_grad:
            p.data = p.data.float()
    model.to(device)

    policy_params = [p for n, p in model.named_parameters() if "policy" in n and p.requires_grad]
    optimizer = AdamW(policy_params, lr=float(s3["lr"]), weight_decay=0.01)

    num_g = 2 if args.smoke else int(s3["num_generations"])
    beam_k = 8 if args.smoke else int(s3["beam_width_k"])
    beam_chunk = int(s3["beam_chunk"])
    max_prompt = int(s3["max_prompt_tokens"])
    max_think = 180 if args.smoke else int(s3["max_think_tokens"])
    kl_beta = float(s3["kl_beta"])
    clip_eps = float(s3["clip_eps"])
    grad_accum_prompts = 2 if args.smoke else int(s3["grad_accum_prompts"])
    epochs = 1 if args.smoke else int(s3["epochs"])
    chunk_size = int(cfg["v100"]["chunk_size_lm_head"])

    total_groups = 0
    nonzero_var_groups = 0
    reward_sum = 0.0
    reward_cnt = 0
    neg_hits = 0
    eligible_rollouts = 0
    neg_hit_groups = 0
    kl_sum = 0.0
    opt_steps = 0
    t0 = time.time()

    optimizer.zero_grad()
    accum_counter = 0

    for ep in range(epochs):
        perm = torch.randperm(len(df_rl)).tolist()
        for p_idx, row_i in enumerate(perm, 1):
            row = df_rl.iloc[row_i]
            domain = str(row["domain"])
            trie = tries[domain] if domain in tries else tries
            tgt_tuple = (int(row["tgt_a"]), int(row["tgt_b"]), int(row["tgt_c"]))
            neg_ab_set = set(tuple(x) for x in json.loads(row["neg_ab_json"]))

            p_ids = truncate_prompt_ids_keep_tail(
                tokenizer.encode(row["prompt"], add_special_tokens=False),
                max_prompt,
                prefix_keep=48,
            )
            p_len = len(p_ids)

            # --- Phase A: Rollout (no_grad, use_cache=True) ---
            model.eval()
            model.set_adapter("policy")
            model.base_model.model.gradient_checkpointing_disable()

            p_t = torch.tensor([p_ids] * num_g, dtype=torch.long, device=device)
            p_mask = torch.ones_like(p_t)
            with torch.no_grad():
                gen_out = model.generate(
                    input_ids=p_t,
                    attention_mask=p_mask,
                    max_new_tokens=max_think,
                    do_sample=True,
                    temperature=float(s3["temperature"]),
                    top_p=float(s3["top_p"]),
                    eos_token_id=[think_end_id, im_end_id],
                    pad_token_id=tokenizer.pad_token_id,
                    use_cache=True,
                )

            comp_seqs: List[List[int]] = []
            hits_before = neg_hits
            rewards: List[float] = []
            for gi in range(num_g):
                new_ids = gen_out[gi, p_len:].tolist()
                # Trim trailing pads
                while new_ids and new_ids[-1] == tokenizer.pad_token_id:
                    new_ids.pop()
                has_close = think_end_id in new_ids
                if has_close:
                    cut = new_ids.index(think_end_id) + 1
                    new_ids = new_ids[:cut]
                    eval_prefix = p_ids + new_ids + nl2_ids
                    fmt_pen = 0.0
                else:
                    eval_prefix = p_ids + new_ids + [think_end_id] + nl2_ids
                    fmt_pen = -0.5
                cands = constrained_beam_k_sid(
                    model, eval_prefix, token_meta, trie, device, num_beams=beam_k, beam_chunk=beam_chunk
                )
                r, hit = compute_reward(
                    args.reward_mode,
                    cands,
                    tgt_tuple,
                    domain,
                    neg_ab_set,
                    ad_weight,
                    penalty,
                )
                r += fmt_pen
                neg_hits += int(hit)
                eligible_rollouts += int(bool(neg_ab_set))
                comp_seqs.append(new_ids)
                rewards.append(r)

            r_arr = np.array(rewards, dtype=np.float64)
            total_groups += 1
            neg_hit_groups += int(neg_hits > hits_before)
            reward_sum += float(r_arr.sum())
            reward_cnt += len(rewards)

            r_std = float(r_arr.std())
            if r_std < 1e-6:
                continue  # Zero-variance group: skip gradient
            nonzero_var_groups += 1
            advs = (r_arr - float(r_arr.mean())) / (r_std + 1e-6)

            # Compute old_logp (policy) & ref_logp (ref) under no_grad
            old_logps = []
            ref_logps = []
            with torch.no_grad():
                for gi in range(num_g):
                    c_ids = comp_seqs[gi]
                    if len(c_ids) == 0:
                        old_logps.append(None)
                        ref_logps.append(None)
                        continue
                    full_ids = torch.tensor([p_ids + c_ids], dtype=torch.long, device=device)
                    full_mask = torch.ones_like(full_ids)
                    model.set_adapter("policy")
                    olp = sliced_token_logprobs_fp32(model, full_ids, full_mask, p_len, chunk_size=chunk_size).detach()
                    model.set_adapter("ref")
                    rlp = sliced_token_logprobs_fp32(model, full_ids, full_mask, p_len, chunk_size=chunk_size).detach()
                    old_logps.append(olp)
                    ref_logps.append(rlp)

            # --- Phase B: GRPO Policy Update (grad enabled, gradient_checkpointing=True) ---
            model.set_adapter("policy")
            model.base_model.model.gradient_checkpointing_enable()
            model.base_model.model.enable_input_require_grads()
            model.train()

            group_loss_val = 0.0
            valid_g = sum(1 for x in old_logps if x is not None and x.numel() > 0)
            if valid_g == 0:
                continue

            for gi in range(num_g):
                if old_logps[gi] is None or old_logps[gi].numel() == 0:
                    continue
                full_ids = torch.tensor([p_ids + comp_seqs[gi]], dtype=torch.long, device=device)
                full_mask = torch.ones_like(full_ids)
                cur_lp = sliced_token_logprobs_fp32(model, full_ids, full_mask, p_len, chunk_size=chunk_size)
                old_lp = old_logps[gi]
                ref_lp = ref_logps[gi]

                ratio = torch.exp(torch.clamp(cur_lp - old_lp, -20.0, 20.0))
                adv_t = torch.tensor(float(advs[gi]), dtype=torch.float32, device=device)
                surr1 = ratio * adv_t
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
                pg_loss = -torch.min(surr1, surr2).mean()

                # Unbiased non-negative KL estimator (Schulman k3): exp(ref - cur) - (ref - cur) - 1
                diff_kl = torch.clamp(ref_lp - cur_lp, -20.0, 20.0)
                kl = (torch.exp(diff_kl) - diff_kl - 1.0).mean()
                loss = (pg_loss + kl_beta * kl) / float(valid_g * grad_accum_prompts)
                loss.backward()
                group_loss_val += float(loss.item())
                kl_sum += float(kl.item()) / float(valid_g)

            accum_counter += 1
            if accum_counter >= grad_accum_prompts or p_idx == len(perm):
                torch.nn.utils.clip_grad_norm_(policy_params, 1.0)
                optimizer.step()
                optimizer.zero_grad()
                accum_counter = 0
                opt_steps += 1
                if opt_steps == 1 or opt_steps % 10 == 0 or p_idx == len(perm):
                    nz_ratio = nonzero_var_groups / max(1, total_groups)
                    avg_r = reward_sum / max(1, reward_cnt)
                    vram = torch.cuda.max_memory_allocated() / 1e9
                    el = (time.time() - t0) / 60.0
                    print(
                        f"[Stage3-{args.reward_mode} ep={ep} p={p_idx}/{len(perm)} opt={opt_steps}] "
                        f"mean_R={avg_r:.3f} nz_var={nz_ratio*100:.1f}% vram={vram:.2f}GB el={el:.1f}m",
                        flush=True,
                    )

    # Save ONLY the policy adapter cleanly
    model.set_adapter("policy")
    model.save_pretrained(ckpt_dir, selected_adapters=["policy"])
    # Move policy/ subdir files up if peft nested them so PeftModel.from_pretrained(ckpt_dir) works directly
    nested = ckpt_dir / "policy"
    if nested.exists() and nested.is_dir():
        for f in nested.iterdir():
            f.rename(ckpt_dir / f.name)
        nested.rmdir()

    meta = {
        "stage": "stage3_grpo",
        "reward_mode": args.reward_mode,
        "train_seed": train_seed,
        "data_seed": cfg["seed"],
        "ad_reward_weight": ad_weight,
        "neg_prefix_penalty": penalty,
        "smoke": args.smoke,
        "total_groups": total_groups,
        "neg_hit_groups": neg_hit_groups,
        "neg_hits": neg_hits,
        "eligible_rollouts": eligible_rollouts,
        "rollouts": reward_cnt,
        "neg_hit_rate": neg_hits / max(1, reward_cnt),
        "nonzero_var_groups": nonzero_var_groups,
        "nonzero_var_ratio": round(nonzero_var_groups / max(1, total_groups), 4),
        "mean_reward": round(reward_sum / max(1, reward_cnt), 4),
        "opt_steps": opt_steps,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    with open(ckpt_dir / "train_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[Stage3-{args.reward_mode}] Saved checkpoint to {ckpt_dir}: {meta}", flush=True)


if __name__ == "__main__":
    main()

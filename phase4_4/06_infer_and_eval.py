import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

# Ensure repo root and Phase 0 eval_protocol are importable
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phase4_4.modeling_domain_lora import load_domain_lora
from phase4_4.prompt_builder import (
    AD_SYSTEM,
    LABEL_PRED_SYSTEM,
    VIDEO_SYSTEM,
    build_ad_user_prompt,
    build_video_user_prompt,
    format_qwen3_prompt,
)
from phase4_4.sid_utils import (
    CODEBOOK_SIZE,
    SA_OFFSET,
    SB_OFFSET,
    SC_OFFSET,
    SID_BEGIN_ID,
    SID_END_ID,
    FastPid2Sid,
    build_or_load_sid_priors,
    get_sid_log_prior,
    load_yaml,
    sid_tuple_to_token_ids,
)


def import_phase0_eval(eval_path: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location("phase0_eval_protocol", eval_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def expand_past_key_values(past_key_values, batch_size: int):
    """Repeat a batch=1 DynamicCache (or tuple) to batch_size."""
    cache = DynamicCache()
    if hasattr(past_key_values, "key_cache"):
        for layer_idx in range(len(past_key_values.key_cache)):
            k = past_key_values.key_cache[layer_idx].expand(batch_size, -1, -1, -1).contiguous()
            v = past_key_values.value_cache[layer_idx].expand(batch_size, -1, -1, -1).contiguous()
            cache.update(k, v, layer_idx)
    else:
        for layer_idx, (k, v) in enumerate(past_key_values):
            cache.update(
                k.expand(batch_size, -1, -1, -1).contiguous(),
                v.expand(batch_size, -1, -1, -1).contiguous(),
                layer_idx,
            )
    return cache


def gather_past_key_values(past_key_values, beam_idx: torch.Tensor):
    cache = DynamicCache()
    if hasattr(past_key_values, "key_cache"):
        for layer_idx in range(len(past_key_values.key_cache)):
            k = past_key_values.key_cache[layer_idx].index_select(0, beam_idx).contiguous()
            v = past_key_values.value_cache[layer_idx].index_select(0, beam_idx).contiguous()
            cache.update(k, v, layer_idx)
    else:
        for layer_idx, (k, v) in enumerate(past_key_values):
            cache.update(
                k.index_select(0, beam_idx).contiguous(),
                v.index_select(0, beam_idx).contiguous(),
                layer_idx,
            )
    return cache


@torch.no_grad()
def generate_think_prefixes(
    model,
    tokenizer,
    prompts: List[str],
    max_think_tokens: int = 160,
    batch_size: int = 16,
    device: torch.device = torch.device("cuda"),
) -> List[str]:
    """Batch-generate <think>...</think> once per sample (greedy, deterministic)."""
    think_end_id = 151668  # </think>
    eos_id = tokenizer.eos_token_id
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    results = []
    for i in range(0, len(prompts), batch_size):
        batch_prompts = prompts[i : i + batch_size]
        enc = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,
            add_special_tokens=False,
        ).to(device)
        in_len = enc["input_ids"].shape[1]
        out = model.generate(
            **enc,
            max_new_tokens=max_think_tokens,
            do_sample=False,
            eos_token_id=[think_end_id, eos_id],
            pad_token_id=tokenizer.pad_token_id,
            use_cache=True,
        )
        gen_ids = out[:, in_len:]
        for row_ids in gen_ids:
            txt = tokenizer.decode(row_ids.tolist(), skip_special_tokens=False)
            if "</think>" in txt:
                txt = txt.split("</think>")[0] + "</think>\n\n"
            else:
                txt = txt.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
                if not txt.startswith("<think>"):
                    txt = "<think>\n" + txt
                txt = txt + "\n</think>\n\n"
            results.append(txt)

    tokenizer.padding_side = orig_padding_side
    return results


@torch.no_grad()
def score_50_candidates_kv_cache(
    model,
    tokenizer,
    full_prefix_text: str,
    cand_token_ids: List[List[int]],
    device: torch.device,
) -> np.ndarray:
    """
    Once-per-request KV-Cache scoring for K=50 candidates (each 5 tokens).
    Returns length-normalized log-likelihood in float32 of shape [K].
    """
    enc = tokenizer(
        full_prefix_text,
        return_tensors="pt",
        truncation=True,
        max_length=1200,
        add_special_tokens=False,
    ).to(device)

    out_prefix = model(input_ids=enc["input_ids"], use_cache=True)
    # Log-prob of token 0 (<|sid_begin|>) from last prefix logit
    last_logp = F.log_softmax(out_prefix.logits[:, -1, :].float(), dim=-1)  # [1, V]

    K = len(cand_token_ids)
    cand_tensor = torch.tensor(cand_token_ids, dtype=torch.long, device=device)  # [K, 5]
    lp0 = last_logp[0, cand_tensor[:, 0]]  # [K]

    # Expand KV cache to K and run ONE batched forward for the first 4 tokens to predict tokens 1..4
    pkv_exp = expand_past_key_values(out_prefix.past_key_values, K)
    out_cand = model(input_ids=cand_tensor[:, :4], past_key_values=pkv_exp, use_cache=False)
    cand_logits = out_cand.logits.float()  # [K, 4, V]

    # Gather log-probs of tokens 1..4
    targets = cand_tensor[:, 1:5]  # [K, 4]
    cand_logp = F.log_softmax(cand_logits, dim=-1)
    lp_rest = cand_logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # [K, 4]

    total_lp = lp0 + lp_rest.sum(dim=-1)  # [K]
    return (total_lp / 5.0).cpu().numpy()


@torch.no_grad()
def constrained_sid_beam_search(
    model,
    tokenizer,
    full_prefix_text: str,
    device: torch.device,
    beam_size: int = 32,
) -> List[Tuple[int, int, int]]:
    """Exact 3-step constrained Beam Search over (<s_a>, <s_b>, <s_c>) using KV-Cache."""
    enc = tokenizer(
        full_prefix_text,
        return_tensors="pt",
        truncation=True,
        max_length=1200,
        add_special_tokens=False,
    ).to(device)
    out0 = model(input_ids=enc["input_ids"], use_cache=True)

    # Step 0: feed <|sid_begin|>
    begin_tok = torch.tensor([[SID_BEGIN_ID]], dtype=torch.long, device=device)
    out1 = model(input_ids=begin_tok, past_key_values=out0.past_key_values, use_cache=True)
    sa_logits = out1.logits[0, -1, SA_OFFSET : SA_OFFSET + CODEBOOK_SIZE].float()
    sa_logp = F.log_softmax(sa_logits, dim=-1)
    top_sa_scores, top_sa_idx = torch.topk(sa_logp, k=beam_size)  # [B]

    # Step 1: feed top-B <s_a>
    pkv1 = expand_past_key_values(out1.past_key_values, beam_size)
    sa_tokens = (top_sa_idx + SA_OFFSET).unsqueeze(-1)  # [B, 1]
    out2 = model(input_ids=sa_tokens, past_key_values=pkv1, use_cache=True)
    sb_logits = out2.logits[:, -1, SB_OFFSET : SB_OFFSET + CODEBOOK_SIZE].float()  # [B, 8192]
    sb_logp = F.log_softmax(sb_logits, dim=-1)
    cand_scores_2 = top_sa_scores.unsqueeze(-1) + sb_logp  # [B, 8192]
    flat_scores_2, flat_idx_2 = torch.topk(cand_scores_2.view(-1), k=beam_size)
    parent_2 = flat_idx_2 // CODEBOOK_SIZE
    sb_idx = flat_idx_2 % CODEBOOK_SIZE
    sa_kept = top_sa_idx[parent_2]

    # Step 2: gather KV-cache and feed top-B <s_b>
    pkv2 = gather_past_key_values(out2.past_key_values, parent_2)
    sb_tokens = (sb_idx + SB_OFFSET).unsqueeze(-1)  # [B, 1]
    out3 = model(input_ids=sb_tokens, past_key_values=pkv2, use_cache=False)
    sc_logits = out3.logits[:, -1, SC_OFFSET : SC_OFFSET + CODEBOOK_SIZE].float()  # [B, 8192]
    sc_logp = F.log_softmax(sc_logits, dim=-1)
    cand_scores_3 = flat_scores_2.unsqueeze(-1) + sc_logp  # [B, 8192]
    _, flat_idx_3 = torch.topk(cand_scores_3.view(-1), k=beam_size)
    parent_3 = flat_idx_3 // CODEBOOK_SIZE
    sc_idx = flat_idx_3 % CODEBOOK_SIZE

    sa_final = sa_kept[parent_3].cpu().tolist()
    sb_final = sb_idx[parent_3].cpu().tolist()
    sc_final = sc_idx.cpu().tolist()
    return list(zip(sa_final, sb_final, sc_final))


def stratified_sample_queries(df_q: pd.DataFrame, max_samples: int, seed: int = 42) -> pd.DataFrame:
    if max_samples <= 0 or len(df_q) <= max_samples:
        return df_q.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    if "ad_hist_bucket" in df_q.columns and df_q["ad_hist_bucket"].nunique() > 1:
        parts = []
        for bkt in ["cold_0", "sparse_1_5", "freq_gt5", "na"]:
            sub = df_q[df_q["ad_hist_bucket"] == bkt]
            if len(sub) == 0:
                continue
            n_b = max(1, int(round(max_samples * len(sub) / len(df_q))))
            n_b = min(n_b, len(sub))
            idx = rng.choice(len(sub), size=n_b, replace=False)
            parts.append(sub.iloc[np.sort(idx)])
        out = pd.concat(parts, ignore_index=True)
        if len(out) > max_samples:
            out = out.iloc[:max_samples].reset_index(drop=True)
        return out
    idx = rng.choice(len(df_q), size=max_samples, replace=False)
    return df_q.iloc[np.sort(idx)].reset_index(drop=True)


def run_track_a_split(
    model,
    tokenizer,
    pid2sid: FastPid2Sid,
    priors_domain: Dict[str, float],
    domain: str,
    queries_path: Path,
    cands_path: Path,
    max_samples: int,
    enable_thinking: bool,
    max_think_tokens: int,
    batch_size_think: int,
    drop_longview_for_ad: bool,
    rank: int,
    world_size: int,
    device: torch.device,
    seed: int = 42,
):
    if hasattr(model, "set_domain"):
        model.set_domain(domain)

    df_q = pd.read_parquet(queries_path)
    df_q = stratified_sample_queries(df_q, max_samples=max_samples, seed=seed)
    sample_ids = set(df_q["sample_id"].tolist())
    df_c = pd.read_parquet(cands_path)
    df_c = df_c[df_c["sample_id"].isin(sample_ids)].reset_index(drop=True)

    # Group candidates by sample_id
    cand_groups = {}
    for sid, grp in df_c.groupby("sample_id", sort=False):
        cand_groups[sid] = grp["pid"].tolist()

    # Shard queries across ranks
    local_indices = list(range(rank, len(df_q), world_size))
    local_prompts = []
    local_sids = []
    for idx in local_indices:
        row = df_q.iloc[idx]
        if domain == "video":
            u_prompt = build_video_user_prompt(pid2sid, list(row["hist_primary"]), max_hist=60)
            sys_p = VIDEO_SYSTEM
        else:
            u_prompt = build_ad_user_prompt(
                pid2sid,
                hist_ad=list(row["hist_primary"]),
                hist_longview_videos=list(row["hist_aux"]),
                max_hist_ad=30,
                max_hist_lv=60,
                drop_longview_for_ad=drop_longview_for_ad,
            )
            sys_p = AD_SYSTEM
        local_prompts.append(format_qwen3_prompt(sys_p, u_prompt, enable_thinking=enable_thinking))
        local_sids.append(row["sample_id"])

    t0 = time.time()
    if enable_thinking:
        think_prefixes = generate_think_prefixes(
            model, tokenizer, local_prompts, max_think_tokens=max_think_tokens, batch_size=batch_size_think, device=device
        )
    else:
        think_prefixes = [""] * len(local_prompts)

    local_records = []
    pbar = tqdm(
        zip(local_sids, local_prompts, think_prefixes),
        total=len(local_sids),
        desc=f"TrackA-{domain}({'think' if enable_thinking else 'no_think'}) r{rank}",
        disable=(rank != 0),
    )
    for sid, prompt, t_pref in pbar:
        pids = cand_groups[sid]
        cand_tok_ids = []
        cand_priors = []
        valid_mask = []
        for p in pids:
            tup = pid2sid.get_tuple(int(p))
            if tup is not None:
                cand_tok_ids.append(sid_tuple_to_token_ids(*tup))
                cand_priors.append(get_sid_log_prior(priors_domain, tup))
                valid_mask.append(True)
            else:
                cand_tok_ids.append(sid_tuple_to_token_ids(0, 0, 0))
                cand_priors.append(priors_domain["__default__"])
                valid_mask.append(False)

        raw_ll = score_50_candidates_kv_cache(model, tokenizer, prompt + t_pref, cand_tok_ids, device=device)
        for p, ll, lp, ok in zip(pids, raw_ll.tolist(), cand_priors, valid_mask):
            local_records.append((sid, int(p), float(ll) if ok else -1e4, float(lp)))

    elapsed = time.time() - t0
    if world_size > 1:
        gathered = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, (local_records, elapsed, len(local_sids)))
        all_records = []
        total_elapsed = 0.0
        total_n = 0
        for recs, el, n in gathered:
            all_records.extend(recs)
            total_elapsed = max(total_elapsed, el)
            total_n += n
    else:
        all_records = local_records
        total_elapsed = elapsed
        total_n = len(local_sids)

    if rank != 0:
        return None, None, None

    df_scores = pd.DataFrame(all_records, columns=["sample_id", "pid", "raw_ll", "log_prior"])
    merged = df_c.merge(df_scores, on=["sample_id", "pid"], how="left")
    assert not merged["raw_ll"].isna().any(), "Missing Track A scores after merge!"
    stats = {
        "num_queries": total_n,
        "elapsed_sec": round(total_elapsed, 2),
        "ms_per_sample": round(1000.0 * total_elapsed / max(total_n, 1), 2),
        "qps": round(total_n / max(total_elapsed, 1e-6), 2),
    }
    return merged, df_c, stats


def run_track_b_label_pred(
    model,
    tokenizer,
    raw_dir: Path,
    max_samples: int,
    rank: int,
    world_size: int,
    device: torch.device,
    seed: int = 42,
):
    if hasattr(model, "set_domain"):
        model.set_domain("video")

    pf = pq.ParquetFile(raw_dir / "benchmark_data/label_pred/label_pred_test.parquet")
    # Read first 20k rows deterministically and subsample max_samples
    batch = next(pf.iter_batches(batch_size=min(20000, pf.metadata.num_rows), columns=["messages", "metadata"]))
    df = batch.to_pandas()
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(df), size=min(max_samples, len(df)), replace=False))
    df = df.iloc[idx].reset_index(drop=True)

    yes_id = tokenizer.encode("是", add_special_tokens=False)[0]
    no_id = tokenizer.encode("否", add_special_tokens=False)[0]

    local_indices = list(range(rank, len(df), world_size))
    local_pairs = []
    for i in tqdm(local_indices, desc=f"TrackB-LabelPred r{rank}", disable=(rank != 0)):
        row = df.iloc[i]
        msgs = row["messages"]
        if isinstance(msgs, str):
            msgs = json.loads(msgs)
        meta = row["metadata"]
        if isinstance(meta, str):
            meta = json.loads(meta)
        ans = str(meta.get("answer", "")).strip()
        label = 1 if ans == "是" else 0

        sys_p = LABEL_PRED_SYSTEM
        usr_p = ""
        for m in msgs:
            c = m.get("content", "")
            if isinstance(c, list):
                c = c[0].get("text", "")
            if m.get("role") == "system":
                sys_p = c
            elif m.get("role") == "user":
                usr_p = c

        prompt = format_qwen3_prompt(sys_p, usr_p, enable_thinking=False)
        enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1200, add_special_tokens=False).to(device)
        with torch.no_grad():
            logits = model(input_ids=enc["input_ids"], use_cache=False).logits[0, -1, :].float()
        pair_logits = torch.stack([logits[no_id], logits[yes_id]])
        prob_yes = float(F.softmax(pair_logits, dim=-1)[1].item())
        local_pairs.append((label, prob_yes))

    if world_size > 1:
        gathered = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, local_pairs)
        all_pairs = [x for sub in gathered for x in sub]
    else:
        all_pairs = local_pairs

    if rank != 0:
        return None
    labels = np.array([x[0] for x in all_pairs], dtype=np.int64)
    probs = np.array([x[1] for x in all_pairs], dtype=np.float64)
    return labels, probs


def run_track_b_retrieval(
    model,
    tokenizer,
    pid2sid: FastPid2Sid,
    domain: str,
    queries_path: Path,
    full_index_path: Path,
    max_samples: int,
    enable_thinking: bool,
    max_think_tokens: int,
    batch_size_think: int,
    drop_longview_for_ad: bool,
    rank: int,
    world_size: int,
    device: torch.device,
    seed: int = 42,
):
    if hasattr(model, "set_domain"):
        model.set_domain(domain)

    df_q = pd.read_parquet(queries_path)
    df_idx = pd.read_parquet(full_index_path)
    df_q = stratified_sample_queries(df_q, max_samples=max_samples, seed=seed)
    df_m = df_q.merge(df_idx[["sample_id", "answer_pid"]], on="sample_id", how="inner")

    local_indices = list(range(rank, len(df_m), world_size))
    local_prompts = []
    local_gt_sids = []
    for i in local_indices:
        row = df_m.iloc[i]
        if domain == "video":
            u_p = build_video_user_prompt(pid2sid, list(row["hist_primary"]), max_hist=60)
            sys_p = VIDEO_SYSTEM
        else:
            u_p = build_ad_user_prompt(
                pid2sid,
                hist_ad=list(row["hist_primary"]),
                hist_longview_videos=list(row["hist_aux"]),
                max_hist_ad=30,
                max_hist_lv=60,
                drop_longview_for_ad=drop_longview_for_ad,
            )
            sys_p = AD_SYSTEM
        local_prompts.append(format_qwen3_prompt(sys_p, u_p, enable_thinking=enable_thinking))
        # Map answer_pids to canonical integer SID hashes for exact SID-level retrieval evaluation
        gt_hashes = []
        for p in row["answer_pid"]:
            t = pid2sid.get_tuple(int(p))
            if t is not None:
                gt_hashes.append(t[0] * 67108864 + t[1] * 8192 + t[2])
        local_gt_sids.append(gt_hashes)

    if enable_thinking:
        think_prefixes = generate_think_prefixes(
            model, tokenizer, local_prompts, max_think_tokens=max_think_tokens, batch_size=batch_size_think, device=device
        )
    else:
        think_prefixes = [""] * len(local_prompts)

    local_preds = []
    for prompt, t_pref in tqdm(
        zip(local_prompts, think_prefixes),
        total=len(local_prompts),
        desc=f"TrackB-Beam-{domain} r{rank}",
        disable=(rank != 0),
    ):
        beams = constrained_sid_beam_search(model, tokenizer, prompt + t_pref, device=device, beam_size=32)
        pred_hashes = [a * 67108864 + b * 8192 + c for (a, b, c) in beams]
        local_preds.append(pred_hashes)

    if world_size > 1:
        gathered = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, (local_gt_sids, local_preds))
        gts, preds = [], []
        for g, p in gathered:
            gts.extend(g)
            preds.extend(p)
    else:
        gts, preds = local_gt_sids, local_preds

    if rank != 0:
        return None
    return gts, preds


def main():
    parser = argparse.ArgumentParser(description="Phase 4-4 Unified Think-Then-Constrained-Score Evaluator")
    parser.add_argument("--config", default="phase4_4/config/base_config.yaml")
    parser.add_argument("--exp_name", required=True, help="e.g. M0_zeroshot, M1_sft_non_think, M4_rft_unified_think")
    parser.add_argument("--lora_dir", default=None, help="Path to saved DomainLoRA checkpoint (None for M0)")
    parser.add_argument("--video_lora_dir", default=None, help="Optional domain-specific LoRA for video (M3a)")
    parser.add_argument("--ad_lora_dir", default=None, help="Optional domain-specific LoRA for ad (M3b)")
    parser.add_argument("--enable_thinking", action="store_true")
    parser.add_argument("--drop_longview_for_ad", action="store_true", help="For M5a ablation")
    parser.add_argument("--skip_track_b", action="store_true")
    parser.add_argument("--val_samples", type=int, default=None)
    parser.add_argument("--test_samples", type=int, default=None)
    parser.add_argument("--out_json", required=True)
    args = parser.parse_args()

    # Distributed init if launched via torchrun
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
    else:
        rank, world_size, local_rank = 0, 1, 0

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    cfg = load_yaml(args.config)
    paths = cfg["paths"]
    eval_cfg = cfg["eval"]
    seed = int(cfg["seed"])

    val_n = args.val_samples if args.val_samples is not None else int(eval_cfg["track_a_val_samples"])
    test_n = args.test_samples if args.test_samples is not None else int(eval_cfg["track_a_test_samples"])
    max_think = int(eval_cfg["max_think_tokens"])
    bs_think = int(eval_cfg["batch_size_think"])
    alpha_grid = [float(a) for a in eval_cfg["alpha_grid"]]

    if rank == 0:
        print(f"=== Evaluating {args.exp_name} | lora={args.lora_dir} | think={args.enable_thinking} | drop_lv_ad={args.drop_longview_for_ad} | world_size={world_size} ===")

    pid2sid = FastPid2Sid(Path(paths["splits_dir"]) / "active_pid2sid.parquet")
    priors_cache = Path(paths["outputs_dir"]) / "sid_priors.json"
    if rank == 0:
        build_or_load_sid_priors(paths["splits_dir"], pid2sid, priors_cache)
    if world_size > 1:
        dist.barrier()
    priors = build_or_load_sid_priors(paths["splits_dir"], pid2sid, priors_cache)

    tokenizer = AutoTokenizer.from_pretrained(paths["model_dir"], trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        paths["model_dir"],
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
        trust_remote_code=True,
    ).to(device)
    if args.lora_dir:
        load_domain_lora(model, args.lora_dir)
    model.eval()

    torch.cuda.reset_peak_memory_stats(device)
    phase0_eval = import_phase0_eval(paths["phase0_eval"]) if rank == 0 else None
    track_a_dir = Path(paths["track_a_dir"])
    track_b_dir = Path(paths["track_b_dir"])

    report = {
        "exp_name": args.exp_name,
        "lora_dir": args.lora_dir,
        "enable_thinking": args.enable_thinking,
        "drop_longview_for_ad": args.drop_longview_for_ad,
        "track_a": {},
        "track_b": {},
        "efficiency": {},
    }

    for domain in ["video", "ad"]:
        dom_lora = args.video_lora_dir if domain == "video" else args.ad_lora_dir
        if dom_lora:
            load_domain_lora(model, dom_lora)
            model.eval()
        # 1) Val split: select best prior-debiasing alpha strictly on val (also gives Ad cold_0 slice!)
        merged_val, df_c_val, stats_val = run_track_a_split(
            model, tokenizer, pid2sid, priors[domain], domain,
            track_a_dir / f"{domain}_val_queries.parquet",
            track_a_dir / f"{domain}_val_top50.parquet",
            val_n, args.enable_thinking, max_think, bs_think, args.drop_longview_for_ad,
            rank, world_size, device, seed,
        )
        # 2) Test split
        merged_test, df_c_test, stats_test = run_track_a_split(
            model, tokenizer, pid2sid, priors[domain], domain,
            track_a_dir / f"{domain}_test_queries.parquet",
            track_a_dir / f"{domain}_test_top50.parquet",
            test_n, args.enable_thinking, max_think, bs_think, args.drop_longview_for_ad,
            rank, world_size, device, seed,
        )

        if rank == 0:
            best_alpha = 0.0
            best_val_gauc = -1.0
            val_raw_metrics = phase0_eval.evaluate_track_a(df_c_val, merged_val["raw_ll"].values)
            best_val_metrics = val_raw_metrics
            for a in alpha_grid:
                sc = merged_val["raw_ll"].values - a * merged_val["log_prior"].values
                m = phase0_eval.evaluate_track_a(df_c_val, sc)
                if m["overall"]["gauc"] > best_val_gauc:
                    best_val_gauc = m["overall"]["gauc"]
                    best_alpha = a
                    best_val_metrics = m

            test_raw_metrics = phase0_eval.evaluate_track_a(df_c_test, merged_test["raw_ll"].values)
            test_debiased_scores = merged_test["raw_ll"].values - best_alpha * merged_test["log_prior"].values
            test_debiased_metrics = phase0_eval.evaluate_track_a(df_c_test, test_debiased_scores)

            report["track_a"][domain] = {
                "best_alpha_from_val": best_alpha,
                "val_raw": val_raw_metrics,
                "val_debiased": best_val_metrics,
                "test_raw": test_raw_metrics,
                "test_debiased": test_debiased_metrics,
            }
            report["efficiency"][f"track_a_{domain}_val"] = stats_val
            report["efficiency"][f"track_a_{domain}_test"] = stats_test
            print(f"[Track A {domain}] best_alpha={best_alpha} | val_GAUC={best_val_metrics['overall']['gauc']:.4f} | test_AUC={test_debiased_metrics['overall']['auc']:.4f} | test_GAUC={test_debiased_metrics['overall']['gauc']:.4f} | test_NDCG10={test_debiased_metrics['overall']['ndcg@10']:.4f}")
            if "ad_cold_start_slices" in best_val_metrics and "cold_0" in best_val_metrics["ad_cold_start_slices"]:
                c0 = best_val_metrics["ad_cold_start_slices"]["cold_0"]
                print(f"  -> Ad Val cold_0 (n={c0['num_samples']}): AUC={c0['auc']:.4f}, GAUC={c0['gauc']:.4f}, NDCG@10={c0['ndcg@10']:.4f}")

    if not args.skip_track_b:
        lp_res = run_track_b_label_pred(
            model, tokenizer, Path(paths["raw_dir"]),
            int(eval_cfg["track_b_label_pred_samples"]), rank, world_size, device, seed,
        )
        if rank == 0:
            labels, probs = lp_res
            report["track_b"]["label_pred"] = phase0_eval.evaluate_track_b_label_pred(labels, probs)
            print(f"[Track B label_pred] AUC={report['track_b']['label_pred']['auc']:.4f}")

        for domain in ["video", "ad"]:
            dom_lora = args.video_lora_dir if domain == "video" else args.ad_lora_dir
            if dom_lora:
                load_domain_lora(model, dom_lora)
                model.eval()
            ret_res = run_track_b_retrieval(
                model, tokenizer, pid2sid, domain,
                track_a_dir / f"{domain}_test_queries.parquet",
                track_b_dir / f"{domain}_test_full_index.parquet",
                int(eval_cfg["track_b_retrieval_samples"]),
                args.enable_thinking, max_think, bs_think, args.drop_longview_for_ad,
                rank, world_size, device, seed,
            )
            if rank == 0:
                gts, preds = ret_res
                report["track_b"][f"{domain}_retrieval"] = phase0_eval.evaluate_track_b_retrieval(gts, preds, ks=(1, 10, 32))
                print(f"[Track B {domain} retrieval] {report['track_b'][f'{domain}_retrieval']}")

    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    if rank == 0:
        report["efficiency"]["peak_vram_gb_rank0"] = round(peak_gb, 2)
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved evaluation report -> {out_p} (peak VRAM rank0={peak_gb:.2f} GB)")

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

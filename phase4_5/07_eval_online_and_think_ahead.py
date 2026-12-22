import hashlib
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from sid_utils import (
    AD_SYSTEM,
    VIDEO_SYSTEM,
    FastPid2Sid,
    build_ad_user_prompt,
    build_video_user_prompt,
    constrained_beam_ab_prefix,
    constrained_beam_c_given_ab,
    constrained_beam_k_sid,
    format_qwen3_no_think,
    format_qwen3_think,
    load_config,
    load_model_v100,
    score_candidates_shared_kv,
    set_seed,
    truncate_prompt_ids_keep_tail,
)


def select_eval_queries(df_q: pd.DataFrame, max_q: int, seed: int, keep_all_cold0: bool = False) -> pd.DataFrame:
    if max_q <= 0 or len(df_q) <= max_q:
        return df_q.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    if keep_all_cold0 and "ad_hist_bucket" in df_q.columns:
        c0 = df_q[df_q["ad_hist_bucket"] == "cold_0"]
        rest = df_q[df_q["ad_hist_bucket"] != "cold_0"]
        rem = max(0, max_q - len(c0))
        if rem < len(rest):
            idx = np.sort(rng.choice(len(rest), size=rem, replace=False))
            rest = rest.iloc[idx]
        return pd.concat([c0, rest], axis=0).reset_index(drop=True)
    idx = np.sort(rng.choice(len(df_q), size=max_q, replace=False))
    return df_q.iloc[idx].reset_index(drop=True)


def build_query_user_prompt(row, domain: str, pid2sid: FastPid2Sid) -> str:
    if domain == "video":
        hist_p = [int(x) for x in list(row["hist_primary"])]
        hist_ni = [int(x) for x in list(row["hist_not_interested"])] if "hist_not_interested" in row and len(row["hist_not_interested"]) == len(hist_p) else None
        return build_video_user_prompt(pid2sid, hist_p, max_hist=120, hist_not_interested=hist_ni)
    else:
        hist_ad = [int(x) for x in list(row["hist_primary"])]
        hist_lv = [int(x) for x in list(row["hist_aux"])]
        return build_ad_user_prompt(pid2sid, hist_lv, hist_ad, max_lv=60, max_ad=40)


def batch_generate_cot(
    model,
    tokenizer,
    think_prompts: List[str],
    device: torch.device,
    batch_size: int,
    max_prompt_tokens: int,
    max_new_tokens: int,
    think_end_id: int,
    im_end_id: int,
    temperature: float = 0.0,
) -> Tuple[List[str], List[float]]:
    tokenizer.padding_side = "left"
    cots: List[str] = []
    latencies_ms: List[float] = []
    for start in range(0, len(think_prompts), batch_size):
        batch = think_prompts[start : start + batch_size]
        enc = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_prompt_tokens,
            add_special_tokens=False,
        ).to(device)
        in_len = enc["input_ids"].shape[1]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=(temperature > 0.0),
                top_k=None if temperature <= 0.0 else 50,
                temperature=temperature if temperature > 0.0 else None,
                top_p=0.9 if temperature > 0.0 else None,
                eos_token_id=[think_end_id, im_end_id],
                pad_token_id=tokenizer.pad_token_id,
                use_cache=True,
            )
        torch.cuda.synchronize()
        batch_ms = (time.perf_counter() - t0) * 1000.0
        per_q_ms = batch_ms / float(len(batch))
        for i in range(len(batch)):
            new_ids = gen[i, in_len:].tolist()
            if think_end_id in new_ids:
                new_ids = new_ids[: new_ids.index(think_end_id)]
            elif im_end_id in new_ids:
                new_ids = new_ids[: new_ids.index(im_end_id)]
            cots.append(tokenizer.decode(new_ids, skip_special_tokens=False).strip())
            latencies_ms.append(per_q_ms)
    return cots, latencies_ms


def eval_single_model(
    exp_name: str,
    mode: str,  # "no_think" or "online_cot"
    lora_dir: Optional[str],
    cfg: dict,
    pid2sid: FastPid2Sid,
    token_meta: dict,
    tries: dict,
    sid2pid: dict,
    smoke: bool,
):
    sys.path.insert(0, str(Path(cfg["phase0_root"])))
    from phase0.eval_protocol import evaluate_track_a, evaluate_track_b_retrieval

    data_root = Path(cfg["data_root"])
    ev = cfg["eval"]
    device = torch.device("cuda:0")
    model, tokenizer = load_model_v100(cfg["model_path"], lora_dir=lora_dir, device="cuda:0", merge_lora=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = int(token_meta["pad_token_id"])
    think_end_id = tokenizer.encode("</think>", add_special_tokens=False)[0]
    im_end_id = int(token_meta["im_end_id"])

    max_prompt = int(ev["max_prompt_tokens"])
    cand_chunk = int(ev["cand_chunk_size"])
    n_beams = 16 if smoke else int(ev["track_b_num_beams"])

    splits = [
        ("video_test", "video", data_root / "processed/track_a/video_test_queries.parquet", data_root / "processed/track_a/video_test_top50.parquet", 20 if smoke else int(ev["max_eval_queries_video"]), False, True),
        ("ad_val", "ad", data_root / "processed/track_a/ad_val_queries.parquet", data_root / "processed/track_a/ad_val_top50.parquet", 20 if smoke else int(ev["max_eval_queries_ad_val"]), True, False),
        ("ad_test", "ad", data_root / "processed/track_a/ad_test_queries.parquet", data_root / "processed/track_a/ad_test_top50.parquet", 20 if smoke else int(ev["max_eval_queries_ad"]), False, True),
    ]

    result = {"exp_name": exp_name, "mode": mode, "lora_dir": lora_dir, "smoke": smoke, "track_a": {}, "track_b": {}}

    result.update(eval_seed=cfg["seed"], sample_id_sha256={})
    for split_name, domain, q_path, top50_path, max_q, keep_cold0, run_track_b in splits:
        t_start = time.time()
        df_q = select_eval_queries(pd.read_parquet(q_path), max_q, cfg["seed"], keep_all_cold0=keep_cold0)
        ordered_ids = df_q["sample_id"].to_json(orient="values").encode()
        result["sample_id_sha256"][split_name] = hashlib.sha256(ordered_ids).hexdigest()
        df_top50 = pd.read_parquet(top50_path)
        valid_sids = set(df_q["sample_id"].tolist())
        df_top50 = df_top50[df_top50["sample_id"].isin(valid_sids)].reset_index(drop=True)
        cand_groups = {sid: g for sid, g in df_top50.groupby("sample_id", sort=False)}

        sys_prompt = VIDEO_SYSTEM if domain == "video" else AD_SYSTEM
        usr_prompts = [build_query_user_prompt(df_q.iloc[i], domain, pid2sid) for i in range(len(df_q))]

        cot_lat_ms = [0.0] * len(df_q)
        if mode == "online_cot":
            think_in = [format_qwen3_think(sys_prompt, u) for u in usr_prompts]
            cots, cot_lat_ms = batch_generate_cot(
                model,
                tokenizer,
                think_in,
                device,
                batch_size=int(ev["cot_batch_size"]),
                max_prompt_tokens=max_prompt,
                max_new_tokens=64 if smoke else int(ev["cot_max_new_tokens"]),
                think_end_id=think_end_id,
                im_end_id=im_end_id,
                temperature=0.0,
            )
            full_prefixes = [format_qwen3_think(sys_prompt, u, think_text=c) for u, c in zip(usr_prompts, cots)]
        else:
            full_prefixes = [format_qwen3_no_think(sys_prompt, u) for u in usr_prompts]

        # Score Track A Top-50 & optionally run Track B Beam-32
        score_map: Dict[str, np.ndarray] = {}
        score_lat_ms: List[float] = []
        gt_list: List[List[int]] = []
        pred_list: List[List[int]] = []
        trie = tries[domain] if domain in tries else tries

        for qi in range(len(df_q)):
            row = df_q.iloc[qi]
            sid_key = row["sample_id"]
            p_ids = truncate_prompt_ids_keep_tail(
                tokenizer.encode(full_prefixes[qi], add_special_tokens=False),
                max_prompt,
                prefix_keep=48,
            )
            g = cand_groups[sid_key]
            cand_5tok = [pid2sid.get_5tok_ids(int(p), token_meta) for p in g["pid"].tolist()]

            torch.cuda.synchronize()
            ts = time.perf_counter()
            sc = score_candidates_shared_kv(model, p_ids, cand_5tok, device, cand_chunk_size=cand_chunk)
            torch.cuda.synchronize()
            score_lat_ms.append((time.perf_counter() - ts) * 1000.0 + cot_lat_ms[qi])
            score_map[sid_key] = sc

            if run_track_b:
                beam_res = constrained_beam_k_sid(model, p_ids, token_meta, trie, device, num_beams=n_beams, beam_chunk=8)
                preds = []
                seen_p = set()
                for a, b, c, _ in beam_res:
                    s_key = str((a << 26) | (b << 13) | c)
                    mapped = sid2pid.get(s_key, [])
                    for mp in (mapped if isinstance(mapped, list) else [mapped]):
                        mp = int(mp["pid"]) if isinstance(mp, dict) else int(mp)
                        if mp not in seen_p:
                            seen_p.add(mp)
                            preds.append(mp)
                            if len(preds) >= n_beams:
                                break
                    if len(preds) >= n_beams:
                        break
                gt_list.append([int(row["pos_pid"])])
                pred_list.append(preds)

        # Assemble scores aligned with df_top50
        all_scores = np.zeros(len(df_top50), dtype=np.float64)
        for sid_key, g in cand_groups.items():
            all_scores[g.index.to_numpy()] = score_map[sid_key]

        ta_metrics = evaluate_track_a(df_top50, all_scores)
        lat_arr = np.array(score_lat_ms, dtype=np.float64)
        ta_metrics["latency"] = {
            "p50_ms": round(float(np.percentile(lat_arr, 50)), 2),
            "p99_ms": round(float(np.percentile(lat_arr, 99)), 2),
            "mean_ms": round(float(lat_arr.mean()), 2),
            "qps": round(1000.0 / max(1e-3, float(lat_arr.mean())), 2),
        }
        ta_metrics["elapsed_sec"] = round(time.time() - t_start, 2)
        result["track_a"][split_name] = ta_metrics

        if run_track_b:
            tb_metrics = evaluate_track_b_retrieval(gt_list, pred_list, ks=(1, 10, 32))
            result["track_b"][domain] = tb_metrics

        print(
            f"[Eval {exp_name} | {split_name}] TrackA GAUC={ta_metrics['overall']['gauc']:.4f} "
            f"NDCG@10={ta_metrics['overall']['ndcg@10']:.4f} P50={ta_metrics['latency']['p50_ms']:.1f}ms",
            flush=True,
        )
        if run_track_b:
            tb = result["track_b"][domain]
            print(f"[Eval {exp_name} | {split_name}] TrackB R@10={tb.get('recall@10', 0):.4f} R@32={tb.get('recall@32', 0):.4f}", flush=True)

    result["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)
    del model
    torch.cuda.empty_cache()
    return result


def eval_think_ahead_t4(
    offline_lora_dir: str,
    online_lora_dir: str,
    cfg: dict,
    pid2sid: FastPid2Sid,
    token_meta: dict,
    tries: dict,
    sid2pid: dict,
    smoke: bool,
):
    """
    Think-Ahead Two-Stage Decoupled Inference (T4):
    Stage 1 (Offline): T3 samples T=4 diverse reasoning paths -> decodes ONLY (s_a, s_b) prefixes (m=8 each) -> caches C_u (|C_u| <= 32).
    Stage 2 (Online): Real-time no-think model (T1) reads C_u -> Track B decodes ONLY s_c in C_u; Track A applies prefix-prior reranking (gamma tuned on ad_val).
    """
    sys.path.insert(0, str(Path(cfg["phase0_root"])))
    from phase0.eval_protocol import evaluate_track_a, evaluate_track_b_retrieval

    data_root = Path(cfg["data_root"])
    work_root = Path(cfg["work_root"])
    ev = cfg["eval"]
    device = torch.device("cuda:0")

    T_paths = 2 if smoke else int(ev["think_ahead_num_paths"])
    m_per = 4 if smoke else int(ev["think_ahead_m_per_path"])
    temp = float(ev["think_ahead_temp"])
    max_prompt = int(ev["max_prompt_tokens"])
    cand_chunk = int(ev["cand_chunk_size"])
    n_beams = 16 if smoke else int(ev["track_b_num_beams"])

    splits = [
        ("ad_val", "ad", data_root / "processed/track_a/ad_val_queries.parquet", data_root / "processed/track_a/ad_val_top50.parquet", 20 if smoke else int(ev["max_eval_queries_ad_val"]), True, False),
        ("video_test", "video", data_root / "processed/track_a/video_test_queries.parquet", data_root / "processed/track_a/video_test_top50.parquet", 20 if smoke else int(ev["max_eval_queries_video"]), False, True),
        ("ad_test", "ad", data_root / "processed/track_a/ad_test_queries.parquet", data_root / "processed/track_a/ad_test_top50.parquet", 20 if smoke else int(ev["max_eval_queries_ad"]), False, True),
    ]

    # --- OFFLINE STAGE 1: Materialize C_u prefix caches with T3 ---
    print("[Think-Ahead Stage 1] Loading offline T3 model to materialize C_u prefix caches...", flush=True)
    off_model, tokenizer = load_model_v100(cfg["model_path"], lora_dir=offline_lora_dir, device="cuda:0", merge_lora=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = int(token_meta["pad_token_id"])
    think_end_id = tokenizer.encode("</think>", add_special_tokens=False)[0]
    im_end_id = int(token_meta["im_end_id"])

    sfx = "_smoke" if smoke else ""
    prefix_caches: Dict[str, Dict[str, Dict[Tuple[int, int], float]]] = {}
    for split_name, domain, q_path, _, max_q, keep_cold0, _ in splits:
        sfx = "_smoke" if smoke else ""
        cache_file = work_root / "prefix_cache" / f"{split_name}_cu{sfx}.json"
        if cache_file.exists():
            with open(cache_file, "r", encoding="utf-8") as f:
                raw = json.load(f)
            prefix_caches[split_name] = {
                sid_k: {tuple(map(int, ab.split("_"))): float(prob) for ab, prob in d.items()}
                for sid_k, d in raw.items()
            }
            print(f"[Think-Ahead Stage 1] Loaded cached C_u from {cache_file}", flush=True)
            continue

        df_q = select_eval_queries(pd.read_parquet(q_path), max_q, cfg["seed"], keep_all_cold0=keep_cold0)
        sys_prompt = VIDEO_SYSTEM if domain == "video" else AD_SYSTEM
        usr_prompts = [build_query_user_prompt(df_q.iloc[i], domain, pid2sid) for i in range(len(df_q))]
        think_in = [format_qwen3_think(sys_prompt, u) for u in usr_prompts]
        trie = tries[domain] if domain in tries else tries

        cu_map: Dict[str, Dict[Tuple[int, int], float]] = {df_q.iloc[i]["sample_id"]: {} for i in range(len(df_q))}
        for pi in range(T_paths):
            cots, _ = batch_generate_cot(
                off_model,
                tokenizer,
                think_in,
                device,
                batch_size=int(ev["cot_batch_size"]),
                max_prompt_tokens=max_prompt,
                max_new_tokens=64 if smoke else int(ev["cot_max_new_tokens"]),
                think_end_id=think_end_id,
                im_end_id=im_end_id,
                temperature=temp,
            )
            for qi in range(len(df_q)):
                sid_k = df_q.iloc[qi]["sample_id"]
                pref = format_qwen3_think(sys_prompt, usr_prompts[qi], think_text=cots[qi])
                p_ids = truncate_prompt_ids_keep_tail(tokenizer.encode(pref, add_special_tokens=False), max_prompt, prefix_keep=48)
                ab_list = constrained_beam_ab_prefix(off_model, p_ids, token_meta, trie, device, num_beams=m_per, beam_chunk=8)
                # Convert logp to normalized path probability
                if ab_list:
                    max_lp = max(x[2] for x in ab_list)
                    exps = [float(np.exp(x[2] - max_lp)) for x in ab_list]
                    z = sum(exps) + 1e-12
                    for (a, b, _), e in zip(ab_list, exps):
                        prob = e / z
                        prev = cu_map[sid_k].get((a, b), 0.0)
                        if prob > prev:
                            cu_map[sid_k][(a, b)] = prob

        # Cap |C_u| <= 32
        serial = {}
        for sid_k, d in cu_map.items():
            top_items = sorted(d.items(), key=lambda x: -x[1])[:32]
            cu_map[sid_k] = dict(top_items)
            serial[sid_k] = {f"{a}_{b}": p for (a, b), p in top_items}
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(serial, f)
        prefix_caches[split_name] = cu_map
        avg_cu = float(np.mean([len(v) for v in cu_map.values()]))
        print(f"[Think-Ahead Stage 1] Materialized {split_name} C_u (avg |C_u|={avg_cu:.1f}) -> {cache_file}", flush=True)

    del off_model
    torch.cuda.empty_cache()

    # --- ONLINE STAGE 2: Fast real-time finalization with T1 (no-think) ---
    print("[Think-Ahead Stage 2] Loading online real-time T1 model for prefix-constrained finalization...", flush=True)
    on_model, tokenizer = load_model_v100(cfg["model_path"], lora_dir=online_lora_dir, device="cuda:0", merge_lora=True)

    result = {"exp_name": "T4_think_ahead", "mode": "think_ahead", "smoke": smoke, "track_a": {}, "track_b": {}, "tuned_gamma": 0.0}
    best_gamma = 0.0

    for split_name, domain, q_path, top50_path, max_q, keep_cold0, run_track_b in splits:
        t_start = time.time()
        df_q = select_eval_queries(pd.read_parquet(q_path), max_q, cfg["seed"], keep_all_cold0=keep_cold0)
        df_top50 = pd.read_parquet(top50_path)
        valid_sids = set(df_q["sample_id"].tolist())
        df_top50 = df_top50[df_top50["sample_id"].isin(valid_sids)].reset_index(drop=True)
        cand_groups = {sid: g for sid, g in df_top50.groupby("sample_id", sort=False)}
        cu_map = prefix_caches[split_name]

        sys_prompt = VIDEO_SYSTEM if domain == "video" else AD_SYSTEM
        trie = tries[domain] if domain in tries else tries

        base_scores = np.zeros(len(df_top50), dtype=np.float64)
        prior_bonus = np.zeros(len(df_top50), dtype=np.float64)
        lat_ms_list: List[float] = []
        gt_list: List[List[int]] = []
        pred_list: List[List[int]] = []

        for qi in range(len(df_q)):
            row = df_q.iloc[qi]
            sid_k = row["sample_id"]
            usr = build_query_user_prompt(row, domain, pid2sid)
            pref = format_qwen3_no_think(sys_prompt, usr)
            p_ids = truncate_prompt_ids_keep_tail(tokenizer.encode(pref, add_special_tokens=False), max_prompt, prefix_keep=48)

            g = cand_groups[sid_k]
            cand_pids = g["pid"].tolist()
            cand_5tok = [pid2sid.get_5tok_ids(int(p), token_meta) for p in cand_pids]
            cu_dict = cu_map.get(sid_k, {})

            torch.cuda.synchronize()
            ts = time.perf_counter()
            sc = score_candidates_shared_kv(on_model, p_ids, cand_5tok, device, cand_chunk_size=cand_chunk)
            bonus = np.zeros(len(cand_pids), dtype=np.float64)
            for ci, cp in enumerate(cand_pids):
                t = pid2sid.get_tuple(int(cp))
                if t is not None and (t[0], t[1]) in cu_dict:
                    bonus[ci] = cu_dict[(t[0], t[1])]
            torch.cuda.synchronize()
            lat_ms_list.append((time.perf_counter() - ts) * 1000.0)

            idx_arr = g.index.to_numpy()
            base_scores[idx_arr] = sc
            prior_bonus[idx_arr] = bonus

            if run_track_b:
                prefix_ab = list(cu_dict.keys())
                beam_res = constrained_beam_c_given_ab(
                    on_model, p_ids, prefix_ab, token_meta, trie, device, num_beams=n_beams, beam_chunk=8
                )
                preds = []
                seen_p = set()
                for a, b, c, _ in beam_res:
                    s_key = str((a << 26) | (b << 13) | c)
                    mapped = sid2pid.get(s_key, [])
                    for mp in (mapped if isinstance(mapped, list) else [mapped]):
                        mp = int(mp["pid"]) if isinstance(mp, dict) else int(mp)
                        if mp not in seen_p:
                            seen_p.add(mp)
                            preds.append(mp)
                            if len(preds) >= n_beams:
                                break
                    if len(preds) >= n_beams:
                        break
                gt_list.append([int(row["pos_pid"])])
                pred_list.append(preds)

        # Tune gamma strictly on ad_val (NEVER on test!)
        if split_name == "ad_val":
            best_gauc = -1.0
            for g_try in [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]:
                m_try = evaluate_track_a(df_top50, base_scores + g_try * prior_bonus)
                if m_try["overall"]["gauc"] > best_gauc:
                    best_gauc = m_try["overall"]["gauc"]
                    best_gamma = g_try
            result["tuned_gamma"] = best_gamma
            print(f"[Think-Ahead] Tuned Track A prefix-prior gamma={best_gamma} on ad_val (GAUC={best_gauc:.4f})", flush=True)

        ta_metrics = evaluate_track_a(df_top50, base_scores + best_gamma * prior_bonus)
        lat_arr = np.array(lat_ms_list, dtype=np.float64)
        ta_metrics["latency"] = {
            "p50_ms": round(float(np.percentile(lat_arr, 50)), 2),
            "p99_ms": round(float(np.percentile(lat_arr, 99)), 2),
            "mean_ms": round(float(lat_arr.mean()), 2),
            "qps": round(1000.0 / max(1e-3, float(lat_arr.mean())), 2),
        }
        ta_metrics["elapsed_sec"] = round(time.time() - t_start, 2)
        result["track_a"][split_name] = ta_metrics

        if run_track_b:
            result["track_b"][domain] = evaluate_track_b_retrieval(gt_list, pred_list, ks=(1, 10, 32))

        print(
            f"[Eval T4_think_ahead | {split_name}] TrackA GAUC={ta_metrics['overall']['gauc']:.4f} "
            f"NDCG@10={ta_metrics['overall']['ndcg@10']:.4f} Online P50={ta_metrics['latency']['p50_ms']:.1f}ms",
            flush=True,
        )

    result["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)
    del on_model
    torch.cuda.empty_cache()
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="phase4_5/config.yaml")
    ap.add_argument("--exp", required=True, choices=["T0", "T1", "T2", "T3", "T3_pass", "T3_biz", "T3_neg_only", "T3_ad_only", "T3_biz_seed2025", "T3_seed2025", "T3_ad_only_seed2025", "T3_seed2026", "T3_ad_only_seed2026", "T3_biz_seed2026", "T4"])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    data_root = Path(cfg["data_root"])
    work_root = Path(cfg["work_root"])
    p22 = Path(cfg["phase2_2_outputs"])
    out_dir = work_root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    sfx = "_smoke" if args.smoke else ""
    out_file = out_dir / f"eval_{args.exp}{sfx}.json"

    with open(p22 / "token_meta.json", "r", encoding="utf-8") as f:
        token_meta = json.load(f)
    tries = torch.load(p22 / "valid_sid_trie.pt", map_location="cpu", weights_only=False)
    with open(data_root / "raw/benchmark_data/sid2pid.json", "r", encoding="utf-8") as f:
        sid2pid = json.load(f)
    pid2sid = FastPid2Sid(data_root / "processed/splits/active_pid2sid.parquet")

    sfx = "_smoke" if args.smoke else ""
    ckpts = work_root / "checkpoints"

    if args.exp == "T4":
        res = eval_think_ahead_t4(
            offline_lora_dir=str(ckpts / f"t3_rollout_beam{sfx}"),
            online_lora_dir=str(ckpts / f"stage1_ia{sfx}"),
            cfg=cfg,
            pid2sid=pid2sid,
            token_meta=token_meta,
            tries=tries,
            sid2pid=sid2pid,
            smoke=args.smoke,
        )
    else:
        spec = {
            "T0": ("no_think", None),
            "T1": ("no_think", str(ckpts / f"stage1_ia{sfx}")),
            "T2": ("online_cot", str(ckpts / f"stage2_ra{sfx}")),
            "T3": ("online_cot", str(ckpts / f"t3_rollout_beam{sfx}")),
            "T3_pass": ("online_cot", str(ckpts / f"t3_pass_reward{sfx}")),
            "T3_neg_only": ("online_cot", str(ckpts / f"t3_rollout_beam_neg_only{sfx}")),
            "T3_ad_only": ("online_cot", str(ckpts / f"t3_rollout_beam_ad_only{sfx}")),
            "T3_biz_seed2025": ("online_cot", str(ckpts / f"t3_rollout_beam_biz_seed2025{sfx}")),
            "T3_biz_seed2026": ("online_cot", str(ckpts / f"t3_rollout_beam_biz_seed2026{sfx}")),
            "T3_seed2025": ("online_cot", str(ckpts / f"t3_rollout_beam_seed2025{sfx}")),
            "T3_seed2026": ("online_cot", str(ckpts / f"t3_rollout_beam_seed2026{sfx}")),
            "T3_ad_only_seed2025": ("online_cot", str(ckpts / f"t3_rollout_beam_ad_only_seed2025{sfx}")),
            "T3_ad_only_seed2026": ("online_cot", str(ckpts / f"t3_rollout_beam_ad_only_seed2026{sfx}")),
            "T3_biz": ("online_cot", str(ckpts / f"t3_rollout_beam_biz{sfx}")),
        }
        mode, lora_dir = spec[args.exp]
        res = eval_single_model(args.exp, mode, lora_dir, cfg, pid2sid, token_meta, tries, sid2pid, args.smoke)

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"[Eval] Saved {args.exp} results to {out_file}", flush=True)


if __name__ == "__main__":
    main()

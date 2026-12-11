import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from sklearn.feature_extraction.text import TfidfVectorizer

from sid_utils import (
    AD_SYSTEM,
    BOOTSTRAP_SYSTEM,
    VIDEO_SYSTEM,
    FastPid2Sid,
    build_ad_user_prompt,
    build_video_user_prompt,
    count_sid_refs,
    format_qwen3_no_think,
    format_qwen3_think,
    has_leakage,
    load_captions_for_pids,
    load_config,
    load_model_v100,
    score_candidates_shared_kv,
    set_seed,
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


def get_sid_unit_vec(
    pid: int,
    pid2sid: FastPid2Sid,
    emb_table: np.ndarray,
    token_meta: dict,
) -> np.ndarray | None:
    t = pid2sid.get_tuple(pid)
    if t is None:
        return None
    v = (
        emb_table[token_meta["s_a_ids"][t[0]]]
        + emb_table[token_meta["s_b_ids"][t[1]]]
        + emb_table[token_meta["s_c_ids"][t[2]]]
    ) / 3.0
    n = np.linalg.norm(v) + 1e-8
    return v / n


def topk_prune_history(
    hist_pids: List[int],
    target_pid: int,
    pid2sid: FastPid2Sid,
    pid2cap: Dict[int, str],
    emb_table: np.ndarray,
    token_meta: dict,
    k: int = 10,
) -> List[int]:
    """Hybrid similarity g(v_i, v_tgt) = 0.6*cos(e_sid) + 0.4*cos(e_txt) (falls back to 1.0*cos(e_sid) if caption missing)."""
    tgt_vec = get_sid_unit_vec(target_pid, pid2sid, emb_table, token_meta)
    if tgt_vec is None:
        return hist_pids[-k:]

    # Deduplicate keeping most recent order
    seen = set()
    uniq_hist = []
    for p in reversed(hist_pids[-120:]):
        p = int(p)
        if p != target_pid and p not in seen and pid2sid.get_tuple(p) is not None:
            seen.add(p)
            uniq_hist.append(p)
    uniq_hist.reverse()
    if len(uniq_hist) <= k:
        return uniq_hist

    # Text TF-IDF cosine if target has caption
    tgt_cap = pid2cap.get(target_pid)
    txt_sims = {}
    if tgt_cap:
        cap_pids = [p for p in uniq_hist if p in pid2cap]
        if cap_pids:
            docs = [tgt_cap] + [pid2cap[p] for p in cap_pids]
            try:
                vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), max_features=4096)
                mat = vec.fit_transform(docs)
                sims = (mat[0] @ mat[1:].T).toarray().ravel()
                for p, s in zip(cap_pids, sims):
                    txt_sims[p] = float(s)
            except Exception:
                pass

    scored = []
    for pos, p in enumerate(uniq_hist):
        hv = get_sid_unit_vec(p, pid2sid, emb_table, token_meta)
        if hv is None:
            continue
        s_sid = float(np.dot(hv, tgt_vec))
        if p in txt_sims:
            score = 0.6 * s_sid + 0.4 * txt_sims[p]
        else:
            score = s_sid
        scored.append((score, pos, p))

    scored.sort(key=lambda x: -x[0])
    top_items = scored[:k]
    # Restore chronological order
    top_items.sort(key=lambda x: x[1])
    return [x[2] for x in top_items]


def build_bootstrap_prompt(
    domain: str,
    pruned_pids: List[int],
    target_pid: int,
    pid2sid: FastPid2Sid,
    pid2cap: Dict[int, str],
) -> str:
    lines = []
    for p in pruned_pids:
        sid = pid2sid.get_str(p)
        cap = pid2cap.get(p, "（暂无文本描述）")
        lines.append(f"- {sid}：{cap}")
    tgt_sid = pid2sid.get_str(target_pid)
    tgt_cap = pid2cap.get(target_pid, "")
    dom_name = "短视频" if domain == "video" else "商业广告视频"
    usr = (
        f"用户最相关的历史互动记录（已去噪筛选）：\n"
        + "\n".join(lines)
        + f"\n\n用户随后点击的{dom_name}：{tgt_sid}：{tgt_cap}\n"
        f"请结合上述历史记录，分析用户的兴趣演变逻辑并推理其点击倾向（务必在推理中引用1至3个关键历史SID）："
    )
    return format_qwen3_think(BOOTSTRAP_SYSTEM, usr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="phase4_5/config.yaml")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    data_root = Path(cfg["data_root"])
    work_root = Path(cfg["work_root"])
    s2 = cfg["stage2_ra"]

    t1_dir = work_root / "checkpoints" / ("stage1_ia_smoke" if args.smoke else "stage1_ia")
    out_dir = work_root / "data_ra"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_parquet = out_dir / ("filtered_ra_train_smoke.parquet" if args.smoke else "filtered_ra_train.parquet")
    stats_path = out_dir / ("bootstrap_stats_smoke.json" if args.smoke else "bootstrap_stats.json")

    with open(Path(cfg["phase2_2_outputs"]) / "token_meta.json", "r", encoding="utf-8") as f:
        token_meta = json.load(f)

    n_video = 24 if args.smoke else int(s2["bootstrap_n_video"])
    n_ad = 24 if args.smoke else int(s2["bootstrap_n_ad"])
    top_k = int(s2["top_k_prune"])
    min_cov = float(s2["min_hist_cap_cov"])

    print("[Stage2a] Loading model T1 (merged LoRA) & FastPid2Sid...")
    device = torch.device("cuda:0")
    model, tokenizer = load_model_v100(cfg["model_path"], lora_dir=str(t1_dir), device="cuda:0", merge_lora=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = int(token_meta["pad_token_id"])

    # Extract aligned SID token embedding table on CPU for fast cosine similarity
    emb_table = model.get_input_embeddings().weight.detach().float().cpu().numpy()

    pid2sid = FastPid2Sid(data_root / "processed/splits/active_pid2sid.parquet")
    forbidden_uids = collect_forbidden_uids(data_root)

    df_v = pd.read_parquet(data_root / "processed/splits/video_train.parquet")
    df_a = pd.read_parquet(data_root / "processed/splits/ad_train.parquet")
    df_v = df_v[~df_v["uid"].isin(forbidden_uids)].reset_index(drop=True)
    df_a = df_a[~df_a["uid"].isin(forbidden_uids)].reset_index(drop=True)

    # Pre-sample 3x pool so after Caption coverage >= 50% filter we still hit target counts
    rng = np.random.default_rng(cfg["seed"] + 1)
    v_pool_idx = rng.choice(len(df_v), size=min(n_video * 3, len(df_v)), replace=False)

    # Stratified Ad cold-start pool (cold_0 40%, sparse_1_5 30%, freq_gt5 30%)
    ad_lens = df_a["hist_ad"].apply(len).to_numpy()
    idx_c0 = np.where(ad_lens == 0)[0]
    idx_sp = np.where((ad_lens >= 1) & (ad_lens <= 5))[0]
    idx_fr = np.where(ad_lens > 5)[0]
    a_pool_idx = np.concatenate([
        rng.choice(idx_c0, size=min(int(n_ad * 1.6), len(idx_c0)), replace=False),
        rng.choice(idx_sp, size=min(int(n_ad * 1.2), len(idx_sp)), replace=False),
        rng.choice(idx_fr, size=min(int(n_ad * 1.2), len(idx_fr)), replace=False),
    ])
    rng.shuffle(a_pool_idx)

    needed_pids: Set[int] = set()
    for idx in v_pool_idx:
        row = df_v.iloc[idx]
        for p in list(row["hist_pid"])[-120:]:
            needed_pids.add(int(p))
        for p in list(row["target_pid"])[:3]:
            needed_pids.add(int(p))
    for idx in a_pool_idx:
        row = df_a.iloc[idx]
        for p in list(row["hist_longview"])[-80:]:
            needed_pids.add(int(p))
        for p in list(row["hist_ad"])[-40:]:
            needed_pids.add(int(p))
        for p in list(row["target_pid"])[:3]:
            needed_pids.add(int(p))

    print(f"[Stage2a] Streaming captions for {len(needed_pids)} unique pids...")
    pid2cap = load_captions_for_pids(data_root / "raw/pid2caption.parquet", needed_pids, max_chars=80)
    print(f"[Stage2a] Loaded {len(pid2cap)} captions.")

    candidates = []
    # Video candidates
    v_added = 0
    for idx in v_pool_idx:
        if v_added >= n_video:
            break
        row = df_v.iloc[idx]
        targets = list(row["target_pid"])
        chosen_t = None
        for tp in targets:
            tp = int(tp)
            if tp in pid2cap and pid2sid.get_tuple(tp) is not None:
                chosen_t = tp
                break
        if chosen_t is None:
            continue
        hist_pid = [int(x) for x in list(row["hist_pid"])]
        pruned = topk_prune_history(hist_pid, chosen_t, pid2sid, pid2cap, emb_table, token_meta, k=top_k)
        if not pruned:
            continue
        cov = sum(1 for p in pruned if p in pid2cap) / len(pruned)
        if cov < min_cov:
            continue
        boot_prompt = build_bootstrap_prompt("video", pruned, chosen_t, pid2sid, pid2cap)
        raw_usr = build_video_user_prompt(pid2sid, hist_pid, max_hist=100, hist_not_interested=list(row["hist_not_interested"]))
        candidates.append({
            "domain": "video",
            "uid": int(row["uid"]),
            "target_pid": chosen_t,
            "target_sid": pid2sid.get_str(chosen_t),
            "boot_prompt": boot_prompt,
            "raw_system": VIDEO_SYSTEM,
            "raw_user": raw_usr,
            "cap_cov": cov,
        })
        v_added += 1

    # Ad candidates (only target has caption & pruned hist cov >= 50%; missing-caption ads go to Stage 3 RL)
    a_added = 0
    for idx in a_pool_idx:
        if a_added >= n_ad:
            break
        row = df_a.iloc[idx]
        chosen_t = None
        for tp in list(row["target_pid"]):
            tp = int(tp)
            if tp in pid2cap and pid2sid.get_tuple(tp) is not None:
                chosen_t = tp
                break
        if chosen_t is None:
            continue
        hist_lv = [int(x) for x in list(row["hist_longview"])]
        hist_ad = [int(x) for x in list(row["hist_ad"])]
        joint_hist = hist_lv[-80:] + hist_ad[-40:]
        pruned = topk_prune_history(joint_hist, chosen_t, pid2sid, pid2cap, emb_table, token_meta, k=top_k)
        if not pruned:
            continue
        cov = sum(1 for p in pruned if p in pid2cap) / len(pruned)
        if cov < min_cov:
            continue
        boot_prompt = build_bootstrap_prompt("ad", pruned, chosen_t, pid2sid, pid2cap)
        raw_usr = build_ad_user_prompt(pid2sid, hist_lv, hist_ad, max_lv=60, max_ad=40)
        candidates.append({
            "domain": "ad",
            "uid": int(row["uid"]),
            "target_pid": chosen_t,
            "target_sid": pid2sid.get_str(chosen_t),
            "boot_prompt": boot_prompt,
            "raw_system": AD_SYSTEM,
            "raw_user": raw_usr,
            "cap_cov": cov,
        })
        a_added += 1

    print(f"[Stage2a] Qualified high-coverage bootstrap candidates: video={v_added}, ad={a_added}")
    del emb_table

    # Batched CoT generation with T1
    bs = int(s2["gen_batch_size"])
    think_end_id = tokenizer.encode("</think>", add_special_tokens=False)[0]
    im_end_id = int(token_meta["im_end_id"])
    t0 = time.time()

    raw_cots = []
    for start in range(0, len(candidates), bs):
        batch = candidates[start : start + bs]
        prompts = [c["boot_prompt"] for c in batch]
        enc = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1280,
            add_special_tokens=False,
        ).to(device)
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=int(s2["gen_max_new_tokens"]),
                do_sample=True,
                temperature=float(s2["gen_temperature"]),
                top_p=float(s2["gen_top_p"]),
                eos_token_id=[think_end_id, im_end_id],
                pad_token_id=tokenizer.pad_token_id,
                use_cache=True,
            )
        for i in range(len(batch)):
            new_ids = gen[i, in_len:].tolist()
            # Cut at </think> or <|im_end|>
            if think_end_id in new_ids:
                new_ids = new_ids[: new_ids.index(think_end_id)]
            elif im_end_id in new_ids:
                new_ids = new_ids[: new_ids.index(im_end_id)]
            cot_text = tokenizer.decode(new_ids, skip_special_tokens=False).strip()
            raw_cots.append((cot_text, len(new_ids)))
        if (start // bs) % 20 == 0 or start + bs >= len(candidates):
            el = (time.time() - t0) / 60.0
            print(f"[Stage2a] Bootstrapped {min(start + bs, len(candidates))}/{len(candidates)} | el={el:.1f}m", flush=True)

    # Rule + Likelihood-Gain Rejection Sampling
    min_tok = int(s2["min_cot_tokens"])
    max_tok = int(s2["max_cot_tokens"])
    kept = []
    rule_pass = 0
    ll_pass = 0
    leak_dropped = 0
    len_dropped = 0
    sid_dropped = 0

    for c, (cot_text, n_tok) in zip(candidates, raw_cots):
        if has_leakage(cot_text):
            leak_dropped += 1
            continue
        if n_tok < min_tok or n_tok > max_tok:
            len_dropped += 1
            continue
        if count_sid_refs(cot_text) < 1:
            sid_dropped += 1
        rule_pass += 1

        # Compute likelihood gain on RAW noisy pure-SID sequence H_raw
        cand_5tok = pid2sid.get_5tok_ids(c["target_pid"], token_meta)
        p_no_think = truncate_prompt_ids_keep_tail(
            tokenizer.encode(format_qwen3_no_think(c["raw_system"], c["raw_user"]), add_special_tokens=False),
            1024,
        )
        p_with_think = truncate_prompt_ids_keep_tail(
            tokenizer.encode(format_qwen3_think(c["raw_system"], c["raw_user"], think_text=cot_text), add_special_tokens=False),
            1280,
        )
        lp_base = float(score_candidates_shared_kv(model, p_no_think, [cand_5tok], device, cand_chunk_size=1)[0])
        lp_cot = float(score_candidates_shared_kv(model, p_with_think, [cand_5tok], device, cand_chunk_size=1)[0])
        delta_ll = lp_cot - lp_base

        if delta_ll > 0.0:
            ll_pass += 1
            kept.append({
                "domain": c["domain"],
                "uid": c["uid"],
                "target_pid": c["target_pid"],
                "target_sid": c["target_sid"],
                "raw_system": c["raw_system"],
                "raw_user": c["raw_user"],
                "cot_text": cot_text,
                "cot_tokens": n_tok,
                "delta_ll": delta_ll,
            })

    # Safety guard: if likelihood gain filter yields too few samples (e.g. cold T1 in smoke), fall back to top-50% delta_ll of rule-passing
    if len(kept) < (8 if args.smoke else 500):
        print(f"[Stage2a] WARN: strict delta_ll>0 yielded only {len(kept)}, relaxing to top-50% delta_ll among rule-passing...")
        relaxed = []
        for c, (cot_text, n_tok) in zip(candidates, raw_cots):
            if has_leakage(cot_text) or n_tok < 20 or n_tok > max_tok:
                continue
            cand_5tok = pid2sid.get_5tok_ids(c["target_pid"], token_meta)
            p_no_think = truncate_prompt_ids_keep_tail(
                tokenizer.encode(format_qwen3_no_think(c["raw_system"], c["raw_user"]), add_special_tokens=False),
                1024,
            )
            p_with_think = truncate_prompt_ids_keep_tail(
                tokenizer.encode(format_qwen3_think(c["raw_system"], c["raw_user"], think_text=cot_text), add_special_tokens=False),
                1280,
            )
            lp_base = float(score_candidates_shared_kv(model, p_no_think, [cand_5tok], device, cand_chunk_size=1)[0])
            lp_cot = float(score_candidates_shared_kv(model, p_with_think, [cand_5tok], device, cand_chunk_size=1)[0])
            relaxed.append({
                "domain": c["domain"],
                "uid": c["uid"],
                "target_pid": c["target_pid"],
                "target_sid": c["target_sid"],
                "raw_system": c["raw_system"],
                "raw_user": c["raw_user"],
                "cot_text": cot_text,
                "cot_tokens": n_tok,
                "delta_ll": lp_cot - lp_base,
            })
        relaxed.sort(key=lambda x: -x["delta_ll"])
        kept = relaxed[: max(16 if args.smoke else 1500, len(relaxed) // 2)]

    df_out = pd.DataFrame(kept)
    assert len(set(df_out["uid"].tolist()) & forbidden_uids) == 0, "UID LEAKAGE DETECTED in Stage 2a!"
    df_out.to_parquet(out_parquet, index=False)

    stats = {
        "total_candidates": len(candidates),
        "leak_dropped": leak_dropped,
        "len_dropped": len_dropped,
        "sid_dropped": sid_dropped,
        "rule_pass": rule_pass,
        "strict_ll_pass": ll_pass,
        "final_kept": len(df_out),
        "domain_counts": df_out["domain"].value_counts().to_dict() if len(df_out) else {},
        "mean_delta_ll": float(df_out["delta_ll"].mean()) if len(df_out) else 0.0,
        "mean_cot_tokens": float(df_out["cot_tokens"].mean()) if len(df_out) else 0.0,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"[Stage2a] DONE -> {out_parquet}: {json.dumps(stats, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()

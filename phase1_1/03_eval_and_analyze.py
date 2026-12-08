import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

sys.path.insert(0, "/root/lixuanlin/project2/Phase0/OpenOneRec/phase0")
sys.path.insert(0, "/root/lixuanlin/project2/Phase0/OpenOneRec/phase1_1")
from eval_protocol import (
    evaluate_track_a,
    evaluate_track_b_label_pred,
    evaluate_track_b_retrieval,
)
from model_sasrec import SASRec


def build_seq_tensor_from_lists(
    primary_lists: list,
    pid2idx: dict[int, int],
    max_len: int,
    aux_lists: list | None = None,
) -> torch.Tensor:
    n = len(primary_lists)
    arr = np.zeros((n, max_len), dtype=np.int64)
    half = max_len // 2
    for i in range(n):
        pri = primary_lists[i] if primary_lists[i] is not None else []
        if aux_lists is not None:
            aux = aux_lists[i] if aux_lists[i] is not None else []
            h_idx = [pid2idx.get(int(p), 1) for p in list(aux)[-half:]] + [
                pid2idx.get(int(p), 1) for p in list(pri)[-half:]
            ]
        else:
            h_idx = [pid2idx.get(int(p), 1) for p in list(pri)[-max_len:]]
        if not h_idx:
            h_idx = [1]
        arr[i, max_len - len(h_idx) :] = h_idx
    return torch.from_numpy(arr)


@torch.no_grad()
def eval_track_a_split(
    model: SASRec,
    queries_path: Path,
    cand_path: Path,
    pid2idx: dict[int, int],
    max_len: int,
    device: torch.device,
    concat_aux: bool = False,
    batch_size: int = 512,
) -> tuple[dict, np.ndarray]:
    df_q = pd.read_parquet(queries_path)
    df_c = pd.read_parquet(cand_path)
    n_groups = len(df_q)
    assert len(df_c) == n_groups * 50, f"Expected {n_groups * 50}, got {len(df_c)}"

    seq_t = build_seq_tensor_from_lists(
        df_q["hist_primary"].tolist(),
        pid2idx,
        max_len,
        aux_lists=df_q["hist_aux"].tolist() if concat_aux else None,
    )
    block_sids = df_c["sample_id"].values[::50]
    if not np.array_equal(block_sids, df_q["sample_id"].values):
        sid2row = {s: i for i, s in enumerate(df_q["sample_id"].values)}
        row_order = [sid2row[s] for s in block_sids]
        seq_t = seq_t[row_order]

    cand_idx = np.array([pid2idx.get(int(p), 1) for p in df_c["pid"].values], dtype=np.int64).reshape(n_groups, 50)
    cand_t = torch.from_numpy(cand_idx)

    model.eval()
    all_scores = np.empty((n_groups, 50), dtype=np.float32)
    for start in range(0, n_groups, batch_size):
        end = min(start + batch_size, n_groups)
        x = seq_t[start:end].to(device, non_blocking=True)
        c = cand_t[start:end].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
            s = model.score_candidates(x, c)
        all_scores[start:end] = s.float().cpu().numpy()

    flat_scores = all_scores.reshape(-1)
    assert np.isfinite(flat_scores).all(), "Non-finite scores detected in Track A!"
    metrics = evaluate_track_a(df_c, flat_scores)

    # Also compute In-Vocab vs OOV positive rate & in-vocab positive GAUC diagnostic
    pos_mask = df_c["label"].values == 1
    pos_in_vocab = (cand_idx.reshape(-1)[pos_mask] >= 2)
    metrics["pos_in_vocab_rate"] = round(float(pos_in_vocab.mean()), 6)
    return metrics, flat_scores


@torch.no_grad()
def eval_track_b_retrieval_split(
    model: SASRec,
    raw_test_path: Path,
    full_index_path: Path,
    hist_col: str,
    aux_col: str | None,
    pid2idx: dict[int, int],
    idx2pid: list[int],
    allowed_mask: torch.Tensor,
    max_len: int,
    device: torch.device,
    topk: int = 32,
    batch_size: int = 512,
) -> dict:
    cols = [hist_col] + ([aux_col] if aux_col else [])
    raw_tbl = pq.ParquetFile(raw_test_path).read(columns=cols)
    pri_lists = raw_tbl[hist_col].to_pylist()
    aux_lists = raw_tbl[aux_col].to_pylist() if aux_col else None

    idx_tbl = pq.ParquetFile(full_index_path).read(columns=["answer_pid"])
    gt_lists = [[int(p) for p in (arr or [])] for arr in idx_tbl["answer_pid"].to_pylist()]
    assert len(pri_lists) == len(gt_lists)

    seq_t = build_seq_tensor_from_lists(pri_lists, pid2idx, max_len, aux_lists=aux_lists)

    model.eval()
    allowed_indices = torch.nonzero(allowed_mask, as_tuple=False).squeeze(-1)  # [V_dom]
    dom_idx2pid = [idx2pid[i] for i in allowed_indices.tolist()]
    item_vecs = F.normalize(model.item_emb.weight.detach()[allowed_indices.to(device)], dim=-1, eps=1e-8)  # [V_dom, D]
    item_vecs_fp16 = item_vecs.half() if device.type == "cuda" else item_vecs

    preds = []
    n = seq_t.size(0)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        x = seq_t[start:end].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
            u_vec = model.encode_last(x)  # [B, D]
            scores = torch.matmul(u_vec.to(item_vecs_fp16.dtype), item_vecs_fp16.T)  # [B, V_dom]
        _, top_pos = torch.topk(scores, k=topk, dim=-1)
        for row in top_pos.cpu().tolist():
            preds.append([dom_idx2pid[p] for p in row])

    return evaluate_track_b_retrieval(gt_lists, preds, ks=(1, 10, 32))


@torch.no_grad()
def eval_track_b_label_pred_split(
    model: SASRec,
    raw_lp_path: Path,
    lp_index_path: Path,
    sid2pid_path: Path,
    pid2idx: dict[int, int],
    max_len: int,
    device: torch.device,
    batch_size: int = 1024,
) -> dict:
    import re
    raw_hist = pq.ParquetFile(raw_lp_path).read(columns=["hist_longview"])["hist_longview"].to_pylist()
    idx_tbl = pq.ParquetFile(lp_index_path).read(columns=["cand_sid", "cand_pids", "label"])
    cand_sids = idx_tbl["cand_sid"].to_pylist()
    cand_pids_list = idx_tbl["cand_pids"].to_pylist()
    labels = np.array(idx_tbl["label"].to_pylist(), dtype=np.int64)
    assert len(raw_hist) == len(labels)
    if all(not x for x in cand_pids_list[:100]):
        sid2pid = json.loads(sid2pid_path.read_text(encoding="utf-8"))
        pat = re.compile(r"<s_a_(\d+)><s_b_(\d+)><s_c_(\d+)>")
        resolved = []
        for s in cand_sids:
            m = pat.search(s) if s else None
            if m:
                key = f"{int(m.group(1)):04d}{int(m.group(2)):04d}{int(m.group(3)):04d}"
                entries = sid2pid.get(key, [])
                resolved.append([int(e["pid"]) for e in entries])
            else:
                resolved.append([])
        cand_pids_list = resolved

    # Pre-encode sequences and score candidates (max score across mapped pids per sid)
    seq_t = build_seq_tensor_from_lists(raw_hist, pid2idx, max_len, aux_lists=None)
    # Most cand_pids have 1-3 pids; pad to fixed max_c=4 for fast GPU scoring
    max_c = 4
    n = len(labels)
    cand_arr = np.ones((n, max_c), dtype=np.int64)  # 1 = UNK
    valid_cnt = np.zeros(n, dtype=np.int32)
    for i, plist in enumerate(cand_pids_list):
        if not plist:
            continue
        k = 0
        for p in plist:
            idx = pid2idx.get(int(p), 1)
            if idx >= 2:
                cand_arr[i, k] = idx
                k += 1
                if k >= max_c:
                    break
        valid_cnt[i] = k

    cand_t = torch.from_numpy(cand_arr)
    model.eval()
    scores = np.zeros(n, dtype=np.float32)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        x = seq_t[start:end].to(device, non_blocking=True)
        c = cand_t[start:end].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
            s = model.score_candidates(x, c)  # [B, max_c], UNK=0.0
            # Mask UNK slots to -1e4 before max, fallback 0.0 if all UNK
            mask = c >= 2
            s_masked = s.masked_fill(~mask, -1e4)
            s_max = s_masked.max(dim=1).values
            has_any = mask.any(dim=1)
            out = torch.where(has_any, s_max, torch.zeros_like(s_max))
        scores[start:end] = out.float().cpu().numpy()

    assert np.isfinite(scores).all(), "Non-finite scores in label_pred!"
    res = evaluate_track_b_label_pred(labels, scores)
    res["cand_in_vocab_rate"] = round(float((valid_cnt > 0).mean()), 6)
    return res


@torch.no_grad()
def benchmark_inference_latency(model: SASRec, max_len: int, device: torch.device, batch_size: int = 256, iters: int = 100) -> dict:
    model.eval()
    x = torch.randint(2, 1000, (batch_size, max_len), device=device)
    c = torch.randint(2, 1000, (batch_size, 50), device=device)
    # Warmup
    for _ in range(15):
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
            _ = model.score_candidates(x, c)
    if device.type == "cuda":
        torch.cuda.synchronize()
    times_ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
            _ = model.score_candidates(x, c)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return {
        "batch_size": batch_size,
        "candidates_per_query": 50,
        "p50_ms": round(float(np.percentile(times_ms, 50)), 3),
        "p99_ms": round(float(np.percentile(times_ms, 99)), 3),
        "qps_queries_per_sec": round(batch_size / (float(np.mean(times_ms)) / 1000.0), 1),
    }


def load_model(ckpt_path: Path, device: torch.device) -> tuple[SASRec, dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mcfg = ckpt["model_config"]
    model = SASRec(
        vocab_size=ckpt["vocab_size"],
        max_len=int(mcfg["max_seq_len"]),
        d_model=int(mcfg["d_model"]),
        num_heads=int(mcfg["num_heads"]),
        num_layers=int(mcfg["num_layers"]),
        dropout=float(mcfg["dropout"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


def main():
    parser = argparse.ArgumentParser(description="Evaluate all Phase 1-1 SASRec models and analyze negative transfer.")
    parser.add_argument("--config", default="/root/lixuanlin/project2/Phase0/OpenOneRec/phase1_1/config.json")
    parser.add_argument("--modes", nargs="+", default=["video_only", "ad_only", "mixed_naive", "mixed_concat"])
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_dir = Path(cfg["paths"]["raw_dir"])
    track_a_dir = Path(cfg["paths"]["track_a_dir"])
    track_b_dir = Path(cfg["paths"]["track_b_dir"])
    ckpt_root = Path(cfg["paths"]["ckpt_dir"])
    output_dir = Path(cfg["paths"]["output_dir"])

    vocab_obj = torch.load(output_dir / "unified_vocab.pt", map_location="cpu", weights_only=False)
    idx2pid = vocab_obj["idx2pid"]
    pid2idx = {pid: idx for idx, pid in enumerate(idx2pid) if idx >= 2}
    video_mask = vocab_obj["video_item_mask"]
    ad_mask = vocab_obj["ad_item_mask"]
    max_len = int(cfg["model"]["max_seq_len"])

    results = {}
    latency_info = None

    for mode in args.modes:
        ckpt_path = ckpt_root / mode / "best.pt"
        if not ckpt_path.exists():
            print(f"[SKIP] Checkpoint not found: {ckpt_path}", flush=True)
            continue

        print(f"\n=== Evaluating mode={mode} ({ckpt_path}) ===", flush=True)
        model, ckpt = load_model(ckpt_path, device)
        if latency_info is None:
            latency_info = benchmark_inference_latency(model, max_len, device)

        hist_path = ckpt_root / mode / "train_history.json"
        train_meta = json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.exists() else {}

        mode_res = {
            "best_epoch": ckpt.get("epoch"),
            "num_params": train_meta.get("num_params"),
            "total_train_sec": train_meta.get("total_train_sec"),
            "peak_vram_mb": train_meta.get("peak_vram_mb"),
            "track_a": {},
            "track_b": {},
        }

        concat_ad = (mode == "mixed_concat")

        # Track A
        if mode in ("video_only", "mixed_naive", "mixed_concat"):
            for sp in ["video_val", "video_test"]:
                m, _ = eval_track_a_split(
                    model,
                    track_a_dir / f"{sp}_queries.parquet",
                    track_a_dir / f"{sp}_top50.parquet",
                    pid2idx,
                    max_len,
                    device,
                    concat_aux=False,
                )
                mode_res["track_a"][sp] = m
                print(f"  Track A {sp}: AUC={m['overall']['auc']:.6f} GAUC={m['overall']['gauc']:.6f} NDCG@10={m['overall']['ndcg@10']:.6f} MRR@10={m['overall']['mrr@10']:.6f}", flush=True)

        if mode in ("ad_only", "mixed_naive", "mixed_concat"):
            for sp in ["ad_val", "ad_test"]:
                m, _ = eval_track_a_split(
                    model,
                    track_a_dir / f"{sp}_queries.parquet",
                    track_a_dir / f"{sp}_top50.parquet",
                    pid2idx,
                    max_len,
                    device,
                    concat_aux=concat_ad,
                )
                mode_res["track_a"][sp] = m
                print(f"  Track A {sp}: AUC={m['overall']['auc']:.6f} GAUC={m['overall']['gauc']:.6f} NDCG@10={m['overall']['ndcg@10']:.6f} MRR@10={m['overall']['mrr@10']:.6f}", flush=True)

        # Track B retrieval
        if mode in ("video_only", "mixed_naive", "mixed_concat"):
            m_vr = eval_track_b_retrieval_split(
                model,
                raw_dir / "benchmark_data/video/video_test.parquet",
                track_b_dir / "video_test_full_index.parquet",
                "hist_pid",
                None,
                pid2idx,
                idx2pid,
                video_mask,
                max_len,
                device,
            )
            mode_res["track_b"]["video_test_full"] = m_vr
            print(f"  Track B video_test_full: R@10={m_vr['recall@10']:.6f} R@32={m_vr['recall@32']:.6f} NDCG@10={m_vr['ndcg@10']:.6f}", flush=True)

        if mode in ("ad_only", "mixed_naive", "mixed_concat"):
            m_ar = eval_track_b_retrieval_split(
                model,
                raw_dir / "benchmark_data/ad/ad_test.parquet",
                track_b_dir / "ad_test_full_index.parquet",
                "hist_ad",
                "hist_longview" if concat_ad else None,
                pid2idx,
                idx2pid,
                ad_mask,
                max_len,
                device,
            )
            mode_res["track_b"]["ad_test_full"] = m_ar
            print(f"  Track B ad_test_full: R@10={m_ar['recall@10']:.6f} R@32={m_ar['recall@32']:.6f} NDCG@10={m_ar['ndcg@10']:.6f}", flush=True)

        # Track B label_pred
        if mode in ("video_only", "mixed_naive", "mixed_concat"):
            m_lp = eval_track_b_label_pred_split(
                model,
                raw_dir / "benchmark_data/label_pred/label_pred_test.parquet",
                track_b_dir / "label_pred_test_index.parquet",
                raw_dir / "benchmark_data/sid2pid.json",
                pid2idx,
                max_len,
                device,
            )
            mode_res["track_b"]["label_pred_test"] = m_lp
            print(f"  Track B label_pred_test: AUC={m_lp['auc']:.6f} (in_vocab={m_lp['cand_in_vocab_rate']:.4f})", flush=True)

        results[mode] = mode_res

    # Negative transfer delta analysis
    deltas = {}
    if "video_only" in results:
        for mix in ["mixed_naive", "mixed_concat"]:
            if mix in results:
                v_base = results["video_only"]["track_a"]["video_test"]["overall"]
                v_mix = results[mix]["track_a"]["video_test"]["overall"]
                deltas[f"{mix}_vs_video_only"] = {
                    k: round(v_mix[k] - v_base[k], 6) for k in ["auc", "gauc", "ndcg@10", "mrr@10", "hr@10"]
                }
    if "ad_only" in results:
        for mix in ["mixed_naive", "mixed_concat"]:
            if mix in results:
                a_base = results["ad_only"]["track_a"]["ad_test"]["overall"]
                a_mix = results[mix]["track_a"]["ad_test"]["overall"]
                deltas[f"{mix}_vs_ad_only"] = {
                    k: round(a_mix[k] - a_base[k], 6) for k in ["auc", "gauc", "ndcg@10", "mrr@10", "hr@10"]
                }

    final_out = {
        "latency_benchmark": latency_info,
        "models": results,
        "negative_transfer_deltas": deltas,
    }
    out_json = output_dir / "phase1_1_results.json"
    out_json.write_text(json.dumps(final_out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full results to {out_json}", flush=True)


if __name__ == "__main__":
    main()

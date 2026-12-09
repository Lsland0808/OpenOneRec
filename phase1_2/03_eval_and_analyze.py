import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "/root/lixuanlin/project2/Phase0/OpenOneRec/phase0")
sys.path.insert(0, "/root/lixuanlin/project2/Phase0/OpenOneRec/phase1_2")
from dataset_din import len_to_bucket, prepare_track_a_eval_cache
from eval_protocol import evaluate_track_a
from model_din_dcnv2 import DINDCNv2

SID_PARSE_RE = re.compile(r"<s_a_(\d+)><s_b_(\d+)><s_c_(\d+)>")


@torch.no_grad()
def score_track_a_cache(model: DINDCNv2, cache: dict, device: torch.device, batch_size: int = 64, use_amp: bool = True) -> np.ndarray:
    model.eval()
    n_q = cache["n_q"]
    pool_size = cache["pool_size"]
    scores_flat = np.zeros(n_q * pool_size, dtype=np.float32)

    for start in range(0, n_q, batch_size):
        end = min(start + batch_size, n_q)
        B = end - start
        cand_ids = torch.from_numpy(cache["cand_ids"][start:end]).to(device, non_blocking=True)
        hist_pri = torch.from_numpy(cache["hist_pri"][start:end]).to(device, non_blocking=True)
        dom = torch.full((B,), cache["domain_id"], dtype=torch.long, device=device)
        pri_bkt = torch.from_numpy(cache["pri_bkt"][start:end]).to(device, non_blocking=True)
        aux_bkt = torch.from_numpy(cache["aux_bkt"][start:end]).to(device, non_blocking=True)
        dense = torch.from_numpy(cache["dense"][start:end]).to(device, non_blocking=True)
        hist_aux = (
            torch.from_numpy(cache["hist_aux"][start:end]).to(device, non_blocking=True)
            if cache["hist_aux"] is not None
            else None
        )
        with torch.amp.autocast(device_type="cuda", enabled=(use_amp and device.type == "cuda")):
            logits = model(cand_ids, hist_pri, dom, pri_bkt, aux_bkt, dense, hist_aux)
        scores_flat[start * pool_size : end * pool_size] = logits.float().cpu().numpy().reshape(-1)

    return scores_flat[cache["row_to_flat"]]


def eval_oov_slices(df_c: pd.DataFrame, scores: np.ndarray, pid2idx: dict[int, int]) -> dict:
    df_tmp = df_c[["sample_id", "pid", "label"]].copy()
    df_tmp["score"] = scores
    pos_rows = df_tmp[df_tmp["label"] == 1]
    in_vocab_sids = set(pos_rows[pos_rows["pid"].map(lambda p: int(p) in pid2idx)]["sample_id"].values)
    out = {}
    for name, mask in [
        ("in_vocab", df_tmp["sample_id"].isin(in_vocab_sids)),
        ("oov", ~df_tmp["sample_id"].isin(in_vocab_sids)),
    ]:
        sub = df_c[mask].reset_index(drop=True)
        sub_scores = scores[mask.values]
        if len(sub) > 0:
            out[name] = evaluate_track_a(sub, sub_scores)["overall"]
    return out


def eval_neg_source_slices(df_c: pd.DataFrame, scores: np.ndarray) -> dict:
    """
    For each negative source (e.g. sasrec_hard, sid_neighbor_l1, popularity, uniform_random),
    compute pairwise AUC between the positive and negatives of that source.
    """
    out = {}
    pos_mask = df_c["label"].values == 1
    for src in ["sasrec_hard", "sid_neighbor_l2", "sid_neighbor_l1", "popularity", "uniform_random"]:
        src_mask = (df_c["neg_source"].values == src)
        keep = pos_mask | src_mask
        if src_mask.sum() == 0:
            continue
        sub_y = df_c["label"].values[keep]
        sub_s = scores[keep]
        out[src] = {
            "num_neg_rows": int(src_mask.sum()),
            "overall_auc": round(float(roc_auc_score(sub_y, sub_s)), 6),
        }
    return out


def prepare_label_pred_cache(raw_dir: Path, splits_dir: Path, track_b_dir: Path, pid2idx: dict[int, int], max_pri_len: int = 100):
    lp_idx = pd.read_parquet(track_b_dir / "label_pred_test_index.parquet")
    # Build sid_tuple -> first in-vocab pid (fallback first pid) from active_pid2sid.parquet
    needed_sids = set()
    parsed = []
    for s in lp_idx["cand_sid"].values:
        m = SID_PARSE_RE.search(str(s))
        if m:
            tup = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
            needed_sids.add(tup)
            parsed.append(tup)
        else:
            parsed.append(None)

    sid2idx = {}
    pf_sid = pq.ParquetFile(splits_dir / "active_pid2sid.parquet")
    for batch in pf_sid.iter_batches(batch_size=200000):
        d = batch.to_pydict()
        for p, sa, sb, sc in zip(d["pid"], d["s_a"], d["s_b"], d["s_c"]):
            tup = (int(sa), int(sb), int(sc))
            if tup in needed_sids:
                idx = pid2idx.get(int(p), 1)
                if tup not in sid2idx or (sid2idx[tup] == 1 and idx >= 2):
                    sid2idx[tup] = idx

    n = len(lp_idx)
    cand_ids = np.ones((n, 1), dtype=np.int64)
    in_vocab = 0
    for i, tup in enumerate(parsed):
        if tup is not None and tup in sid2idx:
            cand_ids[i, 0] = sid2idx[tup]
            if sid2idx[tup] >= 2:
                in_vocab += 1

    # Load hist_longview from raw label_pred_test.parquet
    hist_pri = np.zeros((n, max_pri_len), dtype=np.int64)
    pri_bkt = np.zeros(n, dtype=np.int64)
    dense = np.zeros((n, 2), dtype=np.float32)
    lp_raw = pq.ParquetFile(raw_dir / "benchmark_data/label_pred/label_pred_test.parquet")
    row_i = 0
    for batch in lp_raw.iter_batches(batch_size=50000, columns=["hist_longview"]):
        for seq in batch.to_pydict()["hist_longview"]:
            raw_h = seq or []
            p_len = len(raw_h)
            pri_bkt[row_i] = len_to_bucket(p_len)
            dense[row_i, 0] = math.log1p(p_len)
            if p_len > 0:
                hp = [pid2idx.get(int(p), 1) for p in raw_h[-max_pri_len:]]
                L = len(hp)
                hist_pri[row_i, max_pri_len - L :] = hp
            row_i += 1

    return {
        "n": n,
        "labels": lp_idx["label"].values.astype(np.int64),
        "cand_ids": cand_ids,
        "hist_pri": hist_pri,
        "pri_bkt": pri_bkt,
        "aux_bkt": np.zeros(n, dtype=np.int64),
        "dense": dense,
        "in_vocab_ratio": round(in_vocab / max(1, n), 6),
    }


@torch.no_grad()
def eval_label_pred(model: DINDCNv2, lp_cache: dict, device: torch.device, use_aux: bool, dual_aux_len: int = 50, batch_size: int = 512) -> dict:
    model.eval()
    n = lp_cache["n"]
    scores = np.zeros(n, dtype=np.float32)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        B = end - start
        cand_ids = torch.from_numpy(lp_cache["cand_ids"][start:end]).to(device, non_blocking=True)
        hist_pri = torch.from_numpy(lp_cache["hist_pri"][start:end]).to(device, non_blocking=True)
        dom = torch.zeros(B, dtype=torch.long, device=device)
        pri_bkt = torch.from_numpy(lp_cache["pri_bkt"][start:end]).to(device, non_blocking=True)
        aux_bkt = torch.from_numpy(lp_cache["aux_bkt"][start:end]).to(device, non_blocking=True)
        dense = torch.from_numpy(lp_cache["dense"][start:end]).to(device, non_blocking=True)
        hist_aux = torch.zeros((B, dual_aux_len), dtype=torch.long, device=device) if use_aux else None
        with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
            logits = model(cand_ids, hist_pri, dom, pri_bkt, aux_bkt, dense, hist_aux)
        scores[start:end] = logits.float().squeeze(-1).cpu().numpy()
    auc = float(roc_auc_score(lp_cache["labels"], scores))
    return {"num_samples": n, "in_vocab_ratio": lp_cache["in_vocab_ratio"], "auc": round(auc, 6)}


@torch.no_grad()
def benchmark_latency(model: DINDCNv2, device: torch.device, use_aux: bool, max_pri_len: int = 100, dual_aux_len: int = 50, batch_size: int = 256, pool_size: int = 50, warmup: int = 10, iters: int = 50) -> dict:
    model.eval()
    cand = torch.randint(2, model.vocab_size, (batch_size, pool_size), device=device)
    h_pri = torch.randint(2, model.vocab_size, (batch_size, max_pri_len), device=device)
    dom = torch.ones(batch_size, dtype=torch.long, device=device)
    pb = torch.full((batch_size,), 3, dtype=torch.long, device=device)
    ab = torch.full((batch_size,), 3 if use_aux else 0, dtype=torch.long, device=device)
    dn = torch.ones((batch_size, 2), device=device)
    h_aux = torch.randint(2, model.vocab_size, (batch_size, dual_aux_len), device=device) if use_aux else None

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()

    for _ in range(warmup):
        with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
            _ = model(cand, h_pri, dom, pb, ab, dn, h_aux)
    if device.type == "cuda":
        torch.cuda.synchronize()

    times_ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
            _ = model(cand, h_pri, dom, pb, ab, dn, h_aux)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    p50 = float(np.percentile(times_ms, 50))
    p99 = float(np.percentile(times_ms, 99))
    qps = batch_size / (p50 / 1000.0)
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
    return {
        "batch_queries": batch_size,
        "pool_size": pool_size,
        "p50_ms": round(p50, 3),
        "p99_ms": round(p99, 3),
        "qps_queries_per_sec": round(qps, 1),
        "peak_vram_mb": round(peak_mb, 1),
    }


def main():
    cfg = json.loads(Path(__file__).with_name("config.json").read_text(encoding="utf-8"))
    paths = cfg["paths"]
    mcfg = cfg["model"]
    tcfg = cfg["train"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vocab_obj = torch.load(paths["vocab_path"], map_location="cpu", weights_only=False)
    idx2pid = vocab_obj["idx2pid"]
    vocab_size = len(idx2pid)
    pid2idx = {int(pid): i for i, pid in enumerate(idx2pid) if i >= 2}

    track_a_dir = Path(paths["track_a_dir"])
    modes = ["video_only", "ad_only", "mixed_naive", "mixed_dual_din"]

    # Build reusable caches
    caches_single = {
        "video_val": prepare_track_a_eval_cache(track_a_dir / "video_val_queries.parquet", track_a_dir / "video_val_top50.parquet", pid2idx, 0, int(mcfg["max_pri_len"]), int(mcfg["dual_pri_len"]), int(mcfg["dual_aux_len"]), use_aux=False),
        "video_test": prepare_track_a_eval_cache(track_a_dir / "video_test_queries.parquet", track_a_dir / "video_test_top50.parquet", pid2idx, 0, int(mcfg["max_pri_len"]), int(mcfg["dual_pri_len"]), int(mcfg["dual_aux_len"]), use_aux=False),
        "ad_val": prepare_track_a_eval_cache(track_a_dir / "ad_val_queries.parquet", track_a_dir / "ad_val_top50.parquet", pid2idx, 1, int(mcfg["max_pri_len"]), int(mcfg["dual_pri_len"]), int(mcfg["dual_aux_len"]), use_aux=False),
        "ad_test": prepare_track_a_eval_cache(track_a_dir / "ad_test_queries.parquet", track_a_dir / "ad_test_top50.parquet", pid2idx, 1, int(mcfg["max_pri_len"]), int(mcfg["dual_pri_len"]), int(mcfg["dual_aux_len"]), use_aux=False),
    }
    caches_dual = {
        "video_val": prepare_track_a_eval_cache(track_a_dir / "video_val_queries.parquet", track_a_dir / "video_val_top50.parquet", pid2idx, 0, int(mcfg["max_pri_len"]), int(mcfg["dual_pri_len"]), int(mcfg["dual_aux_len"]), use_aux=True),
        "video_test": prepare_track_a_eval_cache(track_a_dir / "video_test_queries.parquet", track_a_dir / "video_test_top50.parquet", pid2idx, 0, int(mcfg["max_pri_len"]), int(mcfg["dual_pri_len"]), int(mcfg["dual_aux_len"]), use_aux=True),
        "ad_val": prepare_track_a_eval_cache(track_a_dir / "ad_val_queries.parquet", track_a_dir / "ad_val_top50.parquet", pid2idx, 1, int(mcfg["max_pri_len"]), int(mcfg["dual_pri_len"]), int(mcfg["dual_aux_len"]), use_aux=True),
        "ad_test": prepare_track_a_eval_cache(track_a_dir / "ad_test_queries.parquet", track_a_dir / "ad_test_top50.parquet", pid2idx, 1, int(mcfg["max_pri_len"]), int(mcfg["dual_pri_len"]), int(mcfg["dual_aux_len"]), use_aux=True),
    }
    lp_cache = prepare_label_pred_cache(Path(paths["raw_dir"]), Path(paths["splits_dir"]), Path(paths["track_b_dir"]), pid2idx, int(mcfg["max_pri_len"]))

    results = {"modes": {}, "latency": {}}
    eval_bs = int(tcfg["eval_query_batch_size"])

    for mode in modes:
        ckpt_path = Path(paths["ckpt_dir"]) / mode / "best.pt"
        if not ckpt_path.exists():
            print(f"[Skip] Missing checkpoint: {ckpt_path}", flush=True)
            continue
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        use_aux = bool(ckpt["use_aux"])
        model = DINDCNv2(
            vocab_size=vocab_size,
            d_model=int(mcfg["d_model"]),
            din_hidden=int(mcfg["din_hidden"]),
            cross_layers=int(mcfg["cross_layers"]),
            cross_rank=int(mcfg["cross_rank"]),
            deep_dims=list(mcfg["deep_dims"]),
            dropout=float(mcfg["dropout"]),
            use_aux=use_aux,
        ).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        caches = caches_dual if use_aux else caches_single
        mode_res = {"best_epoch": ckpt["epoch"], "track_a": {}, "track_b": {}}

        target_splits = []
        if mode in ("video_only", "mixed_naive", "mixed_dual_din"):
            target_splits.extend(["video_val", "video_test"])
        if mode in ("ad_only", "mixed_naive", "mixed_dual_din"):
            target_splits.extend(["ad_val", "ad_test"])

        for sp in target_splits:
            cache = caches[sp]
            scores = score_track_a_cache(model, cache, device, batch_size=eval_bs, use_amp=True)
            ev = evaluate_track_a(cache["df_c"], scores)
            ev["neg_source_slices"] = eval_neg_source_slices(cache["df_c"], scores)
            if sp == "video_test":
                ev["oov_slices"] = eval_oov_slices(cache["df_c"], scores, pid2idx)
            mode_res["track_a"][sp] = ev
            print(f"[Eval {mode}] {sp}: AUC={ev['overall']['auc']:.4f} GAUC={ev['overall']['gauc']:.4f} NDCG@10={ev['overall']['ndcg@10']:.4f}", flush=True)

        if mode in ("video_only", "mixed_naive", "mixed_dual_din"):
            lp_res = eval_label_pred(model, lp_cache, device, use_aux=use_aux, dual_aux_len=int(mcfg["dual_aux_len"]))
            mode_res["track_b"]["label_pred_test"] = lp_res
            print(f"[Eval {mode}] label_pred_test: AUC={lp_res['auc']:.6f}", flush=True)

        results["modes"][mode] = mode_res
        if mode in ("mixed_naive", "mixed_dual_din"):
            results["latency"][mode] = benchmark_latency(
                model, device, use_aux=use_aux, max_pri_len=int(mcfg["max_pri_len"]), dual_aux_len=int(mcfg["dual_aux_len"])
            )

    out_path = Path(paths["output_dir"]) / "phase1_2_results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()

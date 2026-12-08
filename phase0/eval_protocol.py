import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def compute_ranking_metrics_for_group(labels: np.ndarray, scores: np.ndarray, k: int = 10) -> dict:
    order = np.argsort(-scores, kind="mergesort")
    ranked_labels = labels[order]

    # GAUC (only valid when both 0 and 1 exist)
    pos_idx = np.where(ranked_labels == 1)[0]
    n_pos = len(pos_idx)
    n_neg = len(ranked_labels) - n_pos
    gauc = float("nan")
    if n_pos > 0 and n_neg > 0:
        gauc = float(roc_auc_score(labels, scores))

    # MRR@k & NDCG@k & HR@k
    mrr = 0.0
    hr_1 = 1.0 if ranked_labels[0] == 1 else 0.0
    hr_k = 1.0 if np.any(ranked_labels[:k] == 1) else 0.0
    for idx in pos_idx:
        if idx < k:
            mrr = 1.0 / (idx + 1)
            break

    # DCG@k / IDCG@k
    dcg = 0.0
    for idx in pos_idx:
        if idx < k:
            dcg += 1.0 / math.log2(idx + 2)
    ideal_hits = min(n_pos, k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    ndcg = dcg / idcg if idcg > 0 else 0.0

    return {
        "gauc": gauc,
        "ndcg@10": ndcg,
        "mrr@10": mrr,
        "hr@1": hr_1,
        "hr@10": hr_k,
    }


def evaluate_track_a(df_cand: pd.DataFrame, scores: np.ndarray) -> dict:
    assert len(df_cand) == len(scores), f"Length mismatch: {len(df_cand)} vs {len(scores)}"
    work = df_cand[["sample_id", "label"]].copy()
    work["score"] = np.asarray(scores, dtype=np.float64)
    has_bucket = "ad_hist_bucket" in df_cand.columns
    if has_bucket:
        work["ad_hist_bucket"] = df_cand["ad_hist_bucket"].values

    def _agg_subset(sub: pd.DataFrame) -> dict:
        if len(sub) == 0:
            return {"num_samples": 0}
        global_auc = float(roc_auc_score(sub["label"].values, sub["score"].values))
        gaucs, ndcgs, mrrs, hr1s, hr10s = [], [], [], [], []
        for _, grp in sub.groupby("sample_id", sort=False):
            m = compute_ranking_metrics_for_group(grp["label"].values, grp["score"].values, k=10)
            if not math.isnan(m["gauc"]):
                gaucs.append(m["gauc"])
            ndcgs.append(m["ndcg@10"])
            mrrs.append(m["mrr@10"])
            hr1s.append(m["hr@1"])
            hr10s.append(m["hr@10"])
        return {
            "num_samples": int(sub["sample_id"].nunique()),
            "num_rows": int(len(sub)),
            "auc": round(global_auc, 6),
            "gauc": round(float(np.mean(gaucs)) if gaucs else 0.0, 6),
            "ndcg@10": round(float(np.mean(ndcgs)) if ndcgs else 0.0, 6),
            "mrr@10": round(float(np.mean(mrrs)) if mrrs else 0.0, 6),
            "hr@1": round(float(np.mean(hr1s)) if hr1s else 0.0, 6),
            "hr@10": round(float(np.mean(hr10s)) if hr10s else 0.0, 6),
        }

    result = {"overall": _agg_subset(work)}
    if has_bucket:
        slices = {}
        for bkt in ["cold_0", "sparse_1_5", "freq_gt5"]:
            sub = work[work["ad_hist_bucket"] == bkt]
            if len(sub) > 0:
                slices[bkt] = _agg_subset(sub)
        result["ad_cold_start_slices"] = slices
    return result


def evaluate_track_b_retrieval(ground_truth_list: list[list[int]], predictions_list: list[list[int]], ks=(1, 10, 32)) -> dict:
    assert len(ground_truth_list) == len(predictions_list)
    n = len(ground_truth_list)
    recalls = {k: [] for k in ks}
    ndcg10 = []
    for gt, preds in zip(ground_truth_list, predictions_list):
        gt_set = set(gt)
        if not gt_set:
            continue
        for k in ks:
            hits = len(gt_set & set(preds[:k]))
            recalls[k].append(hits / len(gt_set))
        dcg = 0.0
        for idx, p in enumerate(preds[:10]):
            if p in gt_set:
                dcg += 1.0 / math.log2(idx + 2)
        idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(gt_set), 10)))
        ndcg10.append(dcg / idcg if idcg > 0 else 0.0)

    out = {"num_samples": n, "ndcg@10": round(float(np.mean(ndcg10)) if ndcg10 else 0.0, 6)}
    for k in ks:
        out[f"recall@{k}"] = round(float(np.mean(recalls[k])) if recalls[k] else 0.0, 6)
    return out


def evaluate_track_b_label_pred(labels: np.ndarray, probs: np.ndarray) -> dict:
    return {
        "num_samples": int(len(labels)),
        "auc": round(float(roc_auc_score(labels, probs)), 6),
    }


def main():
    parser = argparse.ArgumentParser(description="Unified Track A evaluator CLI.")
    parser.add_argument("--candidates", required=True, help="Parquet file with sample_id, pid, label")
    parser.add_argument("--predictions", required=True, help="Parquet/CSV with score column aligned or keyed by sample_id,pid")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    df_cand = pd.read_parquet(args.candidates)
    if args.predictions.endswith(".parquet"):
        df_pred = pd.read_parquet(args.predictions)
    else:
        df_pred = pd.read_csv(args.predictions)

    if {"sample_id", "pid"}.issubset(df_pred.columns):
        merged = df_cand.merge(df_pred[["sample_id", "pid", "score"]], on=["sample_id", "pid"], how="left")
        if merged["score"].isna().any():
            raise ValueError("Missing scores after merging predictions with candidates!")
        scores = merged["score"].values
    else:
        scores = df_pred["score"].values

    metrics = evaluate_track_a(df_cand, scores)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    if args.out:
        Path(args.out).write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()

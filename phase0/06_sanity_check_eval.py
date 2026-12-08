import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from eval_protocol import evaluate_track_a, evaluate_track_b_label_pred, evaluate_track_b_retrieval


def check_invariants(df: pd.DataFrame, pool_size: int = 50):
    grp_sizes = df.groupby("sample_id").size()
    assert (grp_sizes == pool_size).all(), f"Some samples do not have {pool_size} candidates!"
    pos_counts = df.groupby("sample_id")["label"].sum()
    assert (pos_counts == 1).all(), "Some samples do not have exactly 1 positive!"
    dup_counts = df.groupby("sample_id")["pid"].nunique()
    assert (dup_counts == pool_size).all(), "Duplicate pids found within a sample!"


def main():
    parser = argparse.ArgumentParser(description="Sanity check unified evaluation protocol with Random/Pop/SASRec baselines.")
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.yaml")))
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    track_a_dir = Path(cfg["paths"]["track_a_dir"])
    track_b_dir = Path(cfg["paths"]["track_b_dir"])
    splits_dir = Path(cfg["paths"]["splits_dir"])
    ckpt_dir = Path(cfg["paths"]["checkpoint_dir"])
    out_dir = Path(cfg["paths"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(splits_dir / "item_vocab_stats.json", "r", encoding="utf-8") as f:
        vocab_stats = json.load(f)

    pop_map = {}
    for p, c in vocab_stats["top_video_items"] + vocab_stats["top_ad_items"]:
        pop_map[int(p)] = max(pop_map.get(int(p), 0), int(c))

    rng = np.random.default_rng(int(cfg["seed"]))
    results = {"track_a": {}, "track_b": {}}

    for dom, split in [("video", "test"), ("ad", "test"), ("ad", "val")]:
        cand_path = track_a_dir / f"{dom}_{split}_top50.parquet"
        df = pd.read_parquet(cand_path)
        check_invariants(df, pool_size=int(cfg["track_a"]["pool_size"]))
        print(f"[Invariant OK] {dom}_{split}_top50: {df['sample_id'].nunique():,} samples")

        rand_scores = rng.random(len(df))
        res_rand = evaluate_track_a(df, rand_scores)

        pop_scores = np.array([pop_map.get(int(p), 0) for p in df["pid"].values], dtype=np.float64) + rng.random(len(df)) * 1e-6
        res_pop = evaluate_track_a(df, pop_scores)

        rec_path = ckpt_dir / f"recall_{dom}_{split}.parquet"
        rec_lists = pq.ParquetFile(rec_path).read(columns=["recall_pids"])["recall_pids"].to_pylist()
        rec_rank_maps = [{int(p): 1.0 / (r + 1) for r, p in enumerate(lst)} for lst in rec_lists]
        s_indices = [int(sid.rsplit("_", 1)[-1]) for sid in df["sample_id"].values]
        sasrec_scores = np.array(
            [rec_rank_maps[sidx].get(int(pid), 0.0) for sidx, pid in zip(s_indices, df["pid"].values)],
            dtype=np.float64,
        ) + rng.random(len(df)) * 1e-9
        res_sasrec = evaluate_track_a(df, sasrec_scores)

        results["track_a"][f"{dom}_{split}"] = {
            "random": res_rand,
            "popularity": res_pop,
            "stage1_sasrec": res_sasrec,
        }

    top_v_preds = [int(x[0]) for x in vocab_stats["top_video_items"][:32]]
    top_a_preds = [int(x[0]) for x in vocab_stats["top_ad_items"][:32]]
    for dom, top_pop in [("video", top_v_preds), ("ad", top_a_preds)]:
        idx_df = pd.read_parquet(track_b_dir / f"{dom}_test_full_index.parquet")
        gt_lists = [list(map(int, x)) for x in idx_df["answer_pid"].tolist()]
        rec_lists = pq.ParquetFile(ckpt_dir / f"recall_{dom}_test.parquet").read(columns=["recall_pids"])["recall_pids"].to_pylist()
        results["track_b"][f"{dom}_test_full"] = {
            "popularity": evaluate_track_b_retrieval(gt_lists, [top_pop] * len(gt_lists)),
            "stage1_sasrec": evaluate_track_b_retrieval(gt_lists, rec_lists),
        }

    lp_df = pd.read_parquet(track_b_dir / "label_pred_test_index.parquet")
    lp_rand = rng.random(len(lp_df))
    results["track_b"]["label_pred_test"] = {
        "random": evaluate_track_b_label_pred(lp_df["label"].values, lp_rand)
    }

    out_path = out_dir / "sanity_eval_results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

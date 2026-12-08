import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import torch


def main():
    parser = argparse.ArgumentParser(description="Build unified vocabulary for Phase 1-1 SASRec experiments.")
    parser.add_argument("--config", default="/root/lixuanlin/project2/Phase0/OpenOneRec/phase1_1/config.json")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    splits_dir = Path(cfg["paths"]["splits_dir"])
    track_a_dir = Path(cfg["paths"]["track_a_dir"])
    track_b_dir = Path(cfg["paths"]["track_b_dir"])
    output_dir = Path(cfg["paths"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    top_video_hist = int(cfg["vocab"]["top_video_hist"])

    print("[1/4] Scanning video_train.parquet ...")
    video_hist_counter = Counter()
    video_target_counter = Counter()
    pf_v = pq.ParquetFile(splits_dir / "video_train.parquet")
    for batch in pf_v.iter_batches(batch_size=20000, columns=["hist_pid", "target_pid"]):
        d = batch.to_pydict()
        for h_arr, t_arr in zip(d["hist_pid"], d["target_pid"]):
            if h_arr:
                video_hist_counter.update(int(x) for x in h_arr)
            if t_arr:
                video_target_counter.update(int(x) for x in t_arr)

    print(
        f"  video_train unique hist pids={len(video_hist_counter):,}, "
        f"unique target pids={len(video_target_counter):,}"
    )

    print("[2/4] Scanning ad_train.parquet ...")
    ad_item_counter = Counter()
    ad_target_counter = Counter()
    pf_a = pq.ParquetFile(splits_dir / "ad_train.parquet")
    for batch in pf_a.iter_batches(batch_size=20000, columns=["hist_ad", "target_pid"]):
        d = batch.to_pydict()
        for h_arr, t_arr in zip(d["hist_ad"], d["target_pid"]):
            if h_arr:
                ad_item_counter.update(int(x) for x in h_arr)
            if t_arr:
                ad_item_counter.update(int(x) for x in t_arr)
                ad_target_counter.update(int(x) for x in t_arr)

    print(
        f"  ad_train unique all pids={len(ad_item_counter):,}, "
        f"unique target pids={len(ad_target_counter):,}"
    )

    print("[3/4] Merging unified vocabulary ...")
    top_v_hist_pids = [pid for pid, _ in video_hist_counter.most_common(top_video_hist)]
    selected_pids = set(top_v_hist_pids)
    if cfg["vocab"].get("include_all_video_targets", True):
        selected_pids.update(video_target_counter.keys())
    if cfg["vocab"].get("include_all_ad_items", True):
        selected_pids.update(ad_item_counter.keys())

    # Deterministic ordering: descending total freq, then ascending pid
    total_freq = {}
    for pid in selected_pids:
        total_freq[pid] = (
            video_hist_counter.get(pid, 0)
            + video_target_counter.get(pid, 0)
            + ad_item_counter.get(pid, 0)
        )
    ordered_pids = sorted(selected_pids, key=lambda p: (-total_freq[p], p))

    # 0=PAD, 1=UNK
    idx2pid = [0, 0] + ordered_pids
    pid2idx = {pid: idx for idx, pid in enumerate(idx2pid) if idx >= 2}

    vocab_size = len(idx2pid)
    video_item_mask = torch.zeros(vocab_size, dtype=torch.bool)
    ad_item_mask = torch.zeros(vocab_size, dtype=torch.bool)

    video_all_seen = set(video_hist_counter.keys()) | set(video_target_counter.keys())
    ad_all_seen = set(ad_item_counter.keys())
    for idx in range(2, vocab_size):
        p = idx2pid[idx]
        if p in video_all_seen:
            video_item_mask[idx] = True
        if p in ad_all_seen:
            ad_item_mask[idx] = True

    assert idx2pid[0] == 0 and idx2pid[1] == 0
    assert len(pid2idx) == vocab_size - 2
    assert all(p in pid2idx for p in ad_target_counter.keys()), "Ad targets must be 100% covered"
    assert all(p in pid2idx for p in video_target_counter.keys()), "Video targets must be 100% covered"

    vocab_path = output_dir / "unified_vocab.pt"
    torch.save(
        {
            "idx2pid": idx2pid,
            "video_item_mask": video_item_mask,
            "ad_item_mask": ad_item_mask,
        },
        vocab_path,
    )
    print(
        f"  Saved {vocab_path}: vocab_size={vocab_size:,} "
        f"(video_mask={int(video_item_mask.sum()):,}, ad_mask={int(ad_item_mask.sum()):,}, "
        f"overlap={int((video_item_mask & ad_item_mask).sum()):,})"
    )

    print("[4/4] Computing coverage statistics on Track A & Track B ...")
    coverage = {
        "vocab_size": vocab_size,
        "num_items": vocab_size - 2,
        "video_mask_items": int(video_item_mask.sum()),
        "ad_mask_items": int(ad_item_mask.sum()),
        "overlap_mask_items": int((video_item_mask & ad_item_mask).sum()),
        "track_a": {},
        "track_b": {},
    }

    for split_name in ["video_val_top50", "video_test_top50", "ad_val_top50", "ad_test_top50"]:
        df = pd.read_parquet(track_a_dir / f"{split_name}.parquet", columns=["pid", "label"])
        in_vocab = df["pid"].isin(pid2idx)
        pos_mask = df["label"] == 1
        neg_mask = df["label"] == 0
        coverage["track_a"][split_name] = {
            "overall_in_vocab": round(float(in_vocab.mean()), 6),
            "pos_in_vocab": round(float(in_vocab[pos_mask].mean()), 6),
            "neg_in_vocab": round(float(in_vocab[neg_mask].mean()), 6),
        }

    for name in ["video_test_full_index", "ad_test_full_index"]:
        pf = pq.ParquetFile(track_b_dir / f"{name}.parquet")
        ans_col = pf.read(columns=["answer_pid"])["answer_pid"].to_pylist()
        total_targets, covered_targets, any_covered_rows = 0, 0, 0
        for arr in ans_col:
            if not arr:
                continue
            hit = sum(1 for p in arr if int(p) in pid2idx)
            total_targets += len(arr)
            covered_targets += hit
            if hit > 0:
                any_covered_rows += 1
        coverage["track_b"][name] = {
            "target_item_in_vocab": round(covered_targets / max(total_targets, 1), 6),
            "row_any_target_in_vocab": round(any_covered_rows / max(len(ans_col), 1), 6),
        }

    lp_col = pq.ParquetFile(track_b_dir / "label_pred_test_index.parquet").read(columns=["cand_pids"])["cand_pids"].to_pylist()
    lp_hit = sum(1 for arr in lp_col if arr and any(int(p) in pid2idx for p in arr))
    coverage["track_b"]["label_pred_test_index"] = {
        "row_any_cand_in_vocab": round(lp_hit / max(len(lp_col), 1), 6),
    }

    cov_path = output_dir / "vocab_coverage.json"
    cov_path.write_text(json.dumps(coverage, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(coverage, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

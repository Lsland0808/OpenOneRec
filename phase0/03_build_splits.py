import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml


def is_val_uid(uid: int, seed: int = 42, val_ratio: float = 0.05) -> bool:
    h = hashlib.md5(f"{seed}_{uid}".encode("utf-8")).hexdigest()
    bucket = int(h[:8], 16) / 0xFFFFFFFF
    return bucket < val_ratio


def clean_pid_list(arr) -> list[int]:
    if not arr:
        return []
    return [int(x) for x in arr if x is not None and int(x) > 0]


def main():
    parser = argparse.ArgumentParser(description="Build user-disjoint train/val splits and item stats.")
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.yaml")))
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["seed"])
    raw_dir = Path(cfg["paths"]["raw_dir"])
    splits_dir = Path(cfg["paths"]["splits_dir"])
    splits_dir.mkdir(parents=True, exist_ok=True)

    pf = pq.ParquetFile(raw_dir / "onerec_bench_release.parquet")
    cols = [
        "uid",
        "hist_video_pid",
        "hist_video_longview",
        "hist_video_like",
        "hist_video_follow",
        "hist_video_forward",
        "hist_video_not_interested",
        "target_video_pid",
        "target_video_longview",
        "hist_ad_pid",
        "target_ad_pid",
        "hist_longview_video_list",
    ]

    v_train_rows, v_val_rows = [], []
    a_train_rows, a_val_rows = [], []
    video_freq = Counter()
    ad_freq = Counter()
    active_pids = set()

    for batch in pf.iter_batches(batch_size=10000, columns=cols):
        d = batch.to_pydict()
        n = len(d["uid"])
        for i in range(n):
            uid = int(d["uid"][i])
            val_flag = is_val_uid(uid, seed=seed, val_ratio=0.05)

            hv = clean_pid_list(d["hist_video_pid"][i])
            tv = clean_pid_list(d["target_video_pid"][i])
            ha = clean_pid_list(d["hist_ad_pid"][i])
            ta = clean_pid_list(d["target_ad_pid"][i])
            hlv = clean_pid_list(d["hist_longview_video_list"][i])

            active_pids.update(hv)
            active_pids.update(tv)
            active_pids.update(ha)
            active_pids.update(ta)
            active_pids.update(hlv)

            if not val_flag:
                video_freq.update(hv)
                video_freq.update(tv)
                ad_freq.update(ha)
                ad_freq.update(ta)

            if len(tv) > 0:
                row_v = {
                    "uid": uid,
                    "hist_pid": hv,
                    "hist_longview": d["hist_video_longview"][i] or [],
                    "hist_like": d["hist_video_like"][i] or [],
                    "hist_follow": d["hist_video_follow"][i] or [],
                    "hist_forward": d["hist_video_forward"][i] or [],
                    "hist_not_interested": d["hist_video_not_interested"][i] or [],
                    "target_pid": tv,
                    "target_longview": d["target_video_longview"][i] or [],
                }
                (v_val_rows if val_flag else v_train_rows).append(row_v)

            if len(ta) > 0:
                row_a = {
                    "uid": uid,
                    "hist_ad": ha,
                    "hist_longview": hlv,
                    "target_pid": ta,
                }
                (a_val_rows if val_flag else a_train_rows).append(row_a)

    print(f"Video: train={len(v_train_rows)}, val={len(v_val_rows)}")
    print(f"Ad:    train={len(a_train_rows)}, val={len(a_val_rows)}")

    def write_rows(rows: list[dict], out_path: Path):
        tbl = pa.Table.from_pylist(rows)
        pq.write_table(tbl, out_path, compression="snappy")

    write_rows(v_train_rows, splits_dir / "video_train.parquet")
    write_rows(v_val_rows, splits_dir / "video_val.parquet")
    write_rows(a_train_rows, splits_dir / "ad_train.parquet")
    write_rows(a_val_rows, splits_dir / "ad_val.parquet")

    # Collect test active_pids as well
    for rel, cnames in [
        ("benchmark_data/video/video_test.parquet", ["hist_pid", "metadata"]),
        ("benchmark_data/ad/ad_test.parquet", ["hist_longview", "hist_ad", "metadata"]),
    ]:
        tpf = pq.ParquetFile(raw_dir / rel)
        for batch in tpf.iter_batches(batch_size=20000, columns=cnames):
            bd = batch.to_pydict()
            for col in cnames:
                if col == "metadata":
                    for m_str in bd["metadata"]:
                        m = json.loads(m_str)
                        active_pids.update(clean_pid_list(m.get("answer_pid")))
                else:
                    for arr in bd[col]:
                        active_pids.update(clean_pid_list(arr))

    # Build compact active_pid2sid.parquet
    sid_pf = pq.ParquetFile(raw_dir / "video_ad_pid2sid.parquet")
    sid_rows = []
    for batch in sid_pf.iter_batches(batch_size=100000, columns=["pid", "sid"]):
        bd = batch.to_pydict()
        for p, s in zip(bd["pid"], bd["sid"]):
            pi = int(p)
            if pi in active_pids:
                sid_rows.append({"pid": pi, "s_a": int(s[0]), "s_b": int(s[1]), "s_c": int(s[2])})
    pq.write_table(pa.Table.from_pylist(sid_rows), splits_dir / "active_pid2sid.parquet", compression="snappy")

    # Save top popular items per domain + summary
    top_video = [[int(p), int(c)] for p, c in video_freq.most_common(50000)]
    top_ad = [[int(p), int(c)] for p, c in ad_freq.most_common(50000)]
    summary = {
        "video_train_rows": len(v_train_rows),
        "video_val_rows": len(v_val_rows),
        "ad_train_rows": len(a_train_rows),
        "ad_val_rows": len(a_val_rows),
        "active_pids_total": len(active_pids),
        "active_pid2sid_rows": len(sid_rows),
        "train_unique_video_pids": len(video_freq),
        "train_unique_ad_pids": len(ad_freq),
        "top_video_items": top_video,
        "top_ad_items": top_ad,
    }
    with open(splits_dir / "item_vocab_stats.json", "w", encoding="utf-8") as f:
        json.dump(summary, f)
    print(f"Saved splits and item_vocab_stats.json (active_pid2sid={len(sid_rows):,})")


if __name__ == "__main__":
    main()

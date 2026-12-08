import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

SID_RE = re.compile(r"(<\|sid_begin\|><s_a_\d+><s_b_\d+><s_c_\d+><\|sid_end\|>)")
VIDEO_FEEDBACK_COLS = [
    "hist_longview",
    "hist_like",
    "hist_follow",
    "hist_forward",
    "hist_not_interested",
]


def build_pop_sampler(top_items: list[list[int]]):
    pids = np.array([int(x[0]) for x in top_items], dtype=np.int64)
    freqs = np.array([float(x[1]) for x in top_items], dtype=np.float64)
    probs = np.power(freqs, 0.75)
    probs = probs / probs.sum()
    return pids, probs


def ad_bucket(hist_len: int) -> str:
    if hist_len == 0:
        return "cold_0"
    if hist_len <= 5:
        return "sparse_1_5"
    return "freq_gt5"


def collect_all_ad_pids(ad_train_path: Path) -> np.ndarray:
    ad_set = set()
    pf = pq.ParquetFile(ad_train_path)
    for batch in pf.iter_batches(batch_size=20000, columns=["hist_ad", "target_pid"]):
        d = batch.to_pydict()
        for seq in d["hist_ad"]:
            if seq:
                ad_set.update(int(x) for x in seq if int(x) > 0)
        for seq in d["target_pid"]:
            if seq:
                ad_set.update(int(x) for x in seq if int(x) > 0)
    return np.array(sorted(ad_set), dtype=np.int64)


def build_track_a_for_split(
    domain: str,
    split_name: str,
    samples: list[dict],
    recall_lists: list[list[int]],
    pid2sid: dict,
    sa_sb_index: dict,
    sa_index: dict,
    pop_pids: np.ndarray,
    pop_probs: np.ndarray,
    full_uniform_pids: np.ndarray,
    cfg: dict,
    rng: random.Random,
    np_rng: np.random.Generator,
    out_dir: Path,
):
    pool_size = int(cfg["track_a"]["pool_size"])
    exclude_history = bool(cfg["track_a"].get("exclude_history", False))
    n_hard = int(cfg["track_a"]["neg_composition"]["sasrec_hard"])
    n_sid = int(cfg["track_a"]["neg_composition"]["sid_neighbor"])
    n_pop = int(cfg["track_a"]["neg_composition"]["popularity"])

    cand_rows = []
    query_rows = []
    pos_positions = []
    source_counts = defaultdict(int)

    n_full_pool = len(full_uniform_pids)
    for idx, s in enumerate(samples):
        pos_pid = int(s["answer_pid"][0])
        exclude = set(int(x) for x in s["answer_pid"])
        if exclude_history:
            exclude.update(int(x) for x in s["hist_primary"])
            if s.get("hist_aux"):
                exclude.update(int(x) for x in s["hist_aux"])

        chosen = []
        chosen_set = set()

        def try_add(pid: int, source: str) -> bool:
            if pid <= 0 or pid in exclude or pid in chosen_set:
                return False
            chosen.append((pid, source))
            chosen_set.add(pid)
            return True

        # 1. SASRec hard negatives
        rec = recall_lists[idx] if idx < len(recall_lists) else []
        cnt = 0
        for p in rec:
            if cnt >= n_hard:
                break
            if try_add(int(p), "sasrec_hard"):
                cnt += 1

        # 2. SID neighbor negatives (from full domain active pool)
        cnt = 0
        sid_tuple = pid2sid.get(pos_pid)
        if sid_tuple is not None:
            sa, sb, _ = sid_tuple
            cand_l2 = sa_sb_index.get((sa, sb), [])
            if cand_l2:
                sample_pool = cand_l2 if len(cand_l2) <= 40 else rng.sample(cand_l2, 40)
                for p in sample_pool:
                    if cnt >= n_sid:
                        break
                    if try_add(p, "sid_neighbor_l2"):
                        cnt += 1
            if cnt < n_sid:
                cand_l1 = sa_index.get(sa, [])
                if cand_l1:
                    sample_pool = cand_l1 if len(cand_l1) <= 40 else rng.sample(cand_l1, 40)
                    for p in sample_pool:
                        if cnt >= n_sid:
                            break
                        if try_add(p, "sid_neighbor_l1"):
                            cnt += 1

        # 3. Popularity negatives
        if n_pop > 0:
            pop_draws = np_rng.choice(pop_pids, size=max(n_pop * 3, 10), replace=True, p=pop_probs)
            cnt = 0
            for p in pop_draws:
                if cnt >= n_pop:
                    break
                if try_add(int(p), "popularity"):
                    cnt += 1

        # 4. Full-corpus uniform random fill to pool_size - 1
        while len(chosen) < pool_size - 1:
            p = int(full_uniform_pids[rng.randrange(n_full_pool)])
            try_add(p, "uniform_random")

        items = [(pos_pid, 1, "positive")] + [(p, 0, src) for p, src in chosen]
        rng.shuffle(items)

        sample_id = f"{domain}_{split_name}_{idx}"
        bucket = s["ad_hist_bucket"]
        for pos_idx, (pid, lbl, src) in enumerate(items):
            if lbl == 1:
                pos_positions.append(pos_idx)
            source_counts[src] += 1
            cand_rows.append(
                {
                    "sample_id": sample_id,
                    "uid": s["uid"],
                    "domain": domain,
                    "pid": pid,
                    "label": lbl,
                    "neg_source": src,
                    "ad_hist_bucket": bucket,
                }
            )

        qrow = {
            "sample_id": sample_id,
            "uid": s["uid"],
            "domain": domain,
            "hist_primary": s["hist_primary"],
            "hist_aux": s.get("hist_aux", []),
            "pos_pid": pos_pid,
            "ad_hist_bucket": bucket,
        }
        if domain == "video":
            for col in VIDEO_FEEDBACK_COLS:
                qrow[col] = s.get(col, [])
        query_rows.append(qrow)

    cand_path = out_dir / f"{domain}_{split_name}_top{pool_size}.parquet"
    query_path = out_dir / f"{domain}_{split_name}_queries.parquet"
    pq.write_table(pa.Table.from_pylist(cand_rows), cand_path, compression="snappy")

    if domain == "video":
        q_schema = pa.schema(
            [
                ("sample_id", pa.string()),
                ("uid", pa.int64()),
                ("domain", pa.string()),
                ("hist_primary", pa.list_(pa.int64())),
                ("hist_aux", pa.list_(pa.int64())),
                ("pos_pid", pa.int64()),
                ("ad_hist_bucket", pa.string()),
                ("hist_longview", pa.list_(pa.int64())),
                ("hist_like", pa.list_(pa.int64())),
                ("hist_follow", pa.list_(pa.int64())),
                ("hist_forward", pa.list_(pa.int64())),
                ("hist_not_interested", pa.list_(pa.int64())),
            ]
        )
        pq.write_table(pa.Table.from_pylist(query_rows, schema=q_schema), query_path, compression="snappy")
    else:
        pq.write_table(pa.Table.from_pylist(query_rows), query_path, compression="snappy")

    mean_pos = float(np.mean(pos_positions)) if pos_positions else -1.0
    print(
        f"[Track A v2] {domain}_{split_name}: {len(samples):,} samples, {len(cand_rows):,} rows, "
        f"mean_pos_idx={mean_pos:.2f}, sources={dict(source_counts)}"
    )
    return {
        "samples": len(samples),
        "rows": len(cand_rows),
        "mean_pos_idx": round(mean_pos, 3),
        "neg_sources": dict(source_counts),
        "exclude_history": exclude_history,
        "full_uniform_pool_size": n_full_pool,
    }


def main():
    parser = argparse.ArgumentParser(description="Build frozen Track A v2 Top-50 pools and Track B evaluation indices.")
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.yaml")))
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["seed"])
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    raw_dir = Path(cfg["paths"]["raw_dir"])
    splits_dir = Path(cfg["paths"]["splits_dir"])
    ckpt_dir = Path(cfg["paths"]["checkpoint_dir"])
    track_a_dir = Path(cfg["paths"]["track_a_dir"])
    track_b_dir = Path(cfg["paths"]["track_b_dir"])
    track_a_dir.mkdir(parents=True, exist_ok=True)
    track_b_dir.mkdir(parents=True, exist_ok=True)

    with open(splits_dir / "item_vocab_stats.json", "r", encoding="utf-8") as f:
        vocab_stats = json.load(f)

    v_pop_pids, v_pop_probs = build_pop_sampler(vocab_stats["top_video_items"])
    a_pop_pids, a_pop_probs = build_pop_sampler(vocab_stats["top_ad_items"])

    # Full-corpus domain pools for uniform random & SID neighbor sampling
    all_ad_pids = collect_all_ad_pids(splits_dir / "ad_train.parquet")
    ad_domain_pids = set(int(x[0]) for x in vocab_stats['top_ad_items'])
    print(f"[Pool] Full Ad pool size: {len(all_ad_pids):,}")

    pf_sid = pq.ParquetFile(splits_dir / "active_pid2sid.parquet")
    pid2sid = {}
    all_video_pids_list = []
    v_sasb, v_sa = defaultdict(list), defaultdict(list)
    a_sasb, a_sa = defaultdict(list), defaultdict(list)
    MAX_BUCKET = 200
    for batch in pf_sid.iter_batches(batch_size=200000):
        d = batch.to_pydict()
        for p, sa, sb, sc in zip(d["pid"], d["s_a"], d["s_b"], d["s_c"]):
            pi, sai, sbi, sci = int(p), int(sa), int(sb), int(sc)
            pid2sid[pi] = (sai, sbi, sci)
            all_video_pids_list.append(pi)
            b_l2 = v_sasb[(sai, sbi)]
            if len(b_l2) < MAX_BUCKET:
                b_l2.append(pi)
            b_l1 = v_sa[sai]
            if len(b_l1) < MAX_BUCKET:
                b_l1.append(pi)
            if pi in ad_domain_pids:
                a_sasb[(sai, sbi)].append(pi)
                a_sa[sai].append(pi)

    all_video_pids = np.array(all_video_pids_list, dtype=np.int64)
    del all_video_pids_list
    print(f"[Pool] Full Video active pool size: {len(all_video_pids):,}, pid2sid={len(pid2sid):,}")

    meta_summary = {
        "protocol_version": cfg["track_a"].get("protocol_version", "v2"),
        "exclude_history": bool(cfg["track_a"].get("exclude_history", False)),
        "neg_composition": cfg["track_a"]["neg_composition"],
    }

    def load_val(fp: Path, primary_col: str, aux_col: str | None, is_ad: bool):
        tbl = pq.ParquetFile(fp).read()
        d = tbl.to_pydict()
        out = []
        for i in range(len(d["uid"])):
            hp = d[primary_col][i] or []
            ha = d[aux_col][i] if aux_col else []
            item = {
                "uid": int(d["uid"][i]),
                "hist_primary": [int(x) for x in hp],
                "hist_aux": [int(x) for x in (ha or [])],
                "answer_pid": [int(x) for x in d["target_pid"][i]],
                "ad_hist_bucket": ad_bucket(len(hp)) if is_ad else "na",
            }
            if not is_ad:
                for col in VIDEO_FEEDBACK_COLS:
                    item[col] = [int(x) for x in (d[col][i] or [])]
            out.append(item)
        return out

    def load_test(fp: Path, primary_col: str, aux_col: str | None, is_ad: bool):
        tbl = pq.ParquetFile(fp).read()
        d = tbl.to_pydict()
        out = []
        for i in range(len(d["metadata"])):
            m = json.loads(d["metadata"][i])
            hp = d[primary_col][i] or []
            ha = d[aux_col][i] if aux_col else []
            item = {
                "uid": int(m["uid"]),
                "hist_primary": [int(x) for x in hp],
                "hist_aux": [int(x) for x in (ha or [])],
                "answer_pid": [int(x) for x in m["answer_pid"]],
                "ad_hist_bucket": ad_bucket(len(hp)) if is_ad else "na",
            }
            if not is_ad:
                for col in VIDEO_FEEDBACK_COLS:
                    item[col] = [int(x) for x in (d[col][i] or [])] if col in d else []
            out.append(item)
        return out

    def load_recall(fp: Path):
        return pq.ParquetFile(fp).read(columns=["recall_pids"])["recall_pids"].to_pylist()

    v_val_samples = load_val(splits_dir / "video_val.parquet", "hist_pid", None, False)
    v_val_rec = load_recall(ckpt_dir / "recall_video_val.parquet")
    meta_summary["video_val"] = build_track_a_for_split(
        "video", "val", v_val_samples, v_val_rec, pid2sid, v_sasb, v_sa, v_pop_pids, v_pop_probs, all_video_pids, cfg, rng, np_rng, track_a_dir
    )

    v_test_samples = load_test(raw_dir / "benchmark_data/video/video_test.parquet", "hist_pid", None, False)
    v_test_rec = load_recall(ckpt_dir / "recall_video_test.parquet")
    meta_summary["video_test"] = build_track_a_for_split(
        "video", "test", v_test_samples, v_test_rec, pid2sid, v_sasb, v_sa, v_pop_pids, v_pop_probs, all_video_pids, cfg, rng, np_rng, track_a_dir
    )

    a_val_samples = load_val(splits_dir / "ad_val.parquet", "hist_ad", "hist_longview", True)
    a_val_rec = load_recall(ckpt_dir / "recall_ad_val.parquet")
    meta_summary["ad_val"] = build_track_a_for_split(
        "ad", "val", a_val_samples, a_val_rec, pid2sid, a_sasb, a_sa, a_pop_pids, a_pop_probs, a_pop_pids, cfg, rng, np_rng, track_a_dir
    )

    a_test_samples = load_test(raw_dir / "benchmark_data/ad/ad_test.parquet", "hist_ad", "hist_longview", True)
    a_test_rec = load_recall(ckpt_dir / "recall_ad_test.parquet")
    meta_summary["ad_test"] = build_track_a_for_split(
        "ad", "test", a_test_samples, a_test_rec, pid2sid, a_sasb, a_sa, a_pop_pids, a_pop_probs, a_pop_pids, cfg, rng, np_rng, track_a_dir
    )

    with open(track_a_dir / "candidate_pool_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta_summary, f, indent=2, ensure_ascii=False)

    for dom, samps in [("video", v_test_samples), ("ad", a_test_samples)]:
        rows = [
            {"sample_id": f"{dom}_test_{i}", "uid": s["uid"], "answer_pid": s["answer_pid"], "ad_hist_bucket": s["ad_hist_bucket"]}
            for i, s in enumerate(samps)
        ]
        pq.write_table(pa.Table.from_pylist(rows), track_b_dir / f"{dom}_test_full_index.parquet", compression="snappy")

    with open(raw_dir / "benchmark_data/sid2pid.json", "r", encoding="utf-8") as f:
        sid2pid_map = json.load(f)

    lp_pf = pq.ParquetFile(raw_dir / "benchmark_data/label_pred/label_pred_test.parquet")
    lp_rows = []
    idx = 0
    for batch in lp_pf.iter_batches(batch_size=50000, columns=["hist_longview", "metadata", "messages"]):
        bd = batch.to_pydict()
        for i in range(len(bd["metadata"])):
            m = json.loads(bd["metadata"][i])
            msg = bd["messages"][i]
            matches = SID_RE.findall(msg[-220:])
            cand_sid = matches[-1] if matches else ""
            raw_pids = sid2pid_map.get(cand_sid, [])
            cand_pids = [int(x[0]) if isinstance(x, list) else int(x) for x in raw_pids]
            lp_rows.append(
                {
                    "sample_id": f"label_pred_{idx}",
                    "uid": int(m["uid"]),
                    "cand_sid": cand_sid,
                    "cand_pids": cand_pids,
                    "label": 1 if m.get("answer") == "是" else 0,
                    "hist_longview_len": len(bd["hist_longview"][i] or []),
                }
            )
            idx += 1
    pq.write_table(pa.Table.from_pylist(lp_rows), track_b_dir / "label_pred_test_index.parquet", compression="snappy")
    print(f"[Track B] Exported video_test_full_index, ad_test_full_index, label_pred_test_index ({len(lp_rows):,} rows)")


if __name__ == "__main__":
    main()

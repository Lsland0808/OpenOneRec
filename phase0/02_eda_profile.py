import argparse
import json
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml

SID_RE = re.compile(r"<\|sid_begin\|><s_a_(\d+)><s_b_(\d+)><s_c_(\d+)><\|sid_end\|>")


def quantiles(arr):
    if len(arr) == 0:
        return {}
    a = np.asarray(arr, dtype=np.float64)
    return {
        "count": int(len(a)),
        "mean": float(np.mean(a)),
        "min": float(np.min(a)),
        "p25": float(np.percentile(a, 25)),
        "p50": float(np.percentile(a, 50)),
        "p75": float(np.percentile(a, 75)),
        "p95": float(np.percentile(a, 95)),
        "max": float(np.max(a)),
    }


def inspect_schema(fp: Path) -> dict:
    pf = pq.ParquetFile(fp)
    return {
        "num_rows": pf.metadata.num_rows,
        "num_row_groups": pf.metadata.num_row_groups,
        "columns": {name: str(pf.schema_arrow.field(name).type) for name in pf.schema_arrow.names},
    }


def analyze_release(raw_dir: Path) -> tuple[dict, set[int]]:
    fp = raw_dir / "onerec_bench_release.parquet"
    pf = pq.ParquetFile(fp)
    cols = [
        "uid", "split",
        "hist_video_pid", "target_video_pid",
        "hist_video_longview", "hist_video_like", "hist_video_follow", "hist_video_forward", "hist_video_not_interested",
        "hist_ad_pid", "target_ad_pid", "hist_longview_video_list",
    ]
    avail_cols = [c for c in cols if c in pf.schema_arrow.names]
    split_counts = {}
    uid_set = set()

    hist_video_lens, target_video_lens = [], []
    hist_ad_lens, target_ad_lens, hist_lv_for_ad_lens = [], [], []
    ad_cold_0 = ad_sparse_1_5 = ad_freq_gt5 = 0
    has_target_ad = 0
    has_target_video = 0
    video_pos_sum, video_neg_sum, video_total_hist = 0, 0, 0

    release_video_pids = set()
    release_ad_pids = set()

    for batch in pf.iter_batches(batch_size=20000, columns=avail_cols):
        d = batch.to_pydict()
        n = len(d["uid"])
        for i in range(n):
            uid = int(d["uid"][i])
            sp = str(d["split"][i]) if "split" in d else "unknown"
            uid_set.add(uid)
            split_counts[sp] = split_counts.get(sp, 0) + 1

            hv = d.get("hist_video_pid", [None] * n)[i] or []
            tv = d.get("target_video_pid", [None] * n)[i] or []
            ha = d.get("hist_ad_pid", [None] * n)[i] or []
            ta = d.get("target_ad_pid", [None] * n)[i] or []
            hlv = d.get("hist_longview_video_list", [None] * n)[i] or []

            hist_video_lens.append(len(hv))
            target_video_lens.append(len(tv))
            hist_ad_lens.append(len(ha))
            target_ad_lens.append(len(ta))
            hist_lv_for_ad_lens.append(len(hlv))

            if len(tv) > 0:
                has_target_video += 1
            if len(ta) > 0:
                has_target_ad += 1

            if len(ha) == 0:
                ad_cold_0 += 1
            elif len(ha) <= 5:
                ad_sparse_1_5 += 1
            else:
                ad_freq_gt5 += 1

            for p in hv:
                release_video_pids.add(int(p))
            for p in tv:
                release_video_pids.add(int(p))
            for p in ha:
                release_ad_pids.add(int(p))
            for p in ta:
                release_ad_pids.add(int(p))

            if "hist_video_longview" in d and d["hist_video_longview"][i]:
                lv_arr = d["hist_video_longview"][i]
                ni_arr = d["hist_video_not_interested"][i] if "hist_video_not_interested" in d and d["hist_video_not_interested"][i] else []
                video_total_hist += len(lv_arr)
                video_pos_sum += sum(1 for x in lv_arr if x)
                video_neg_sum += sum(1 for x in ni_arr if x)

    total_rows = sum(split_counts.values())
    stats = {
        "total_rows": total_rows,
        "unique_uids": len(uid_set),
        "split_counts": split_counts,
        "has_target_video_rows": has_target_video,
        "has_target_ad_rows": has_target_ad,
        "hist_video_len": quantiles(hist_video_lens),
        "target_video_len": quantiles(target_video_lens),
        "hist_ad_len": quantiles(hist_ad_lens),
        "target_ad_len": quantiles(target_ad_lens),
        "hist_longview_video_list_len": quantiles(hist_lv_for_ad_lens),
        "ad_cold_start_buckets": {
            "cold_0": ad_cold_0,
            "cold_0_pct": round(ad_cold_0 / max(total_rows, 1) * 100, 2),
            "sparse_1_5": ad_sparse_1_5,
            "sparse_1_5_pct": round(ad_sparse_1_5 / max(total_rows, 1) * 100, 2),
            "freq_gt5": ad_freq_gt5,
            "freq_gt5_pct": round(ad_freq_gt5 / max(total_rows, 1) * 100, 2),
        },
        "video_feedback_rates": {
            "total_hist_events": video_total_hist,
            "longview_rate": round(video_pos_sum / max(video_total_hist, 1), 4),
            "not_interested_rate": round(video_neg_sum / max(video_total_hist, 1), 4),
        },
        "unique_video_pids": len(release_video_pids),
        "unique_ad_pids": len(release_ad_pids),
        "video_ad_pid_overlap": len(release_video_pids & release_ad_pids),
    }
    return stats, uid_set


def analyze_benchmark_tests(raw_dir: Path, release_uids: set[int]) -> dict:
    res = {}

    # 1. video_test
    v_fp = raw_dir / "benchmark_data/video/video_test.parquet"
    v_pf = pq.ParquetFile(v_fp)
    v_hist_lens, v_ans_lens = [], []
    v_ans_pids, v_uids = set(), set()
    for batch in v_pf.iter_batches(batch_size=20000, columns=["hist_pid", "metadata"]):
        d = batch.to_pydict()
        for hp, m_str in zip(d["hist_pid"], d["metadata"]):
            m = json.loads(m_str)
            v_uids.add(int(m["uid"]))
            v_hist_lens.append(len(hp) if hp is not None else 0)
            ans = m.get("answer_pid") or []
            v_ans_lens.append(len(ans))
            for p in ans:
                v_ans_pids.add(int(p))
    res["video_test"] = {
        "rows": v_pf.metadata.num_rows,
        "unique_uids": len(v_uids),
        "uid_overlap_with_release": len(v_uids & release_uids),
        "hist_pid_len": quantiles(v_hist_lens),
        "answer_pid_len": quantiles(v_ans_lens),
        "unique_answer_pids": len(v_ans_pids),
    }

    # 2. ad_test
    a_fp = raw_dir / "benchmark_data/ad/ad_test.parquet"
    a_pf = pq.ParquetFile(a_fp)
    a_hist_lens, a_lv_lens, a_ans_lens = [], [], []
    a_ans_pids, a_uids = set(), set()
    cold_0 = sparse_1_5 = freq_gt5 = has_lv = 0
    for batch in a_pf.iter_batches(batch_size=20000, columns=["hist_longview", "hist_ad", "metadata"]):
        d = batch.to_pydict()
        for hlv, ha, m_str in zip(d["hist_longview"], d["hist_ad"], d["metadata"]):
            m = json.loads(m_str)
            a_uids.add(int(m["uid"]))
            ha_len = len(ha) if ha is not None else 0
            hlv_len = len(hlv) if hlv is not None else 0
            ans = m.get("answer_pid") or []
            a_hist_lens.append(ha_len)
            a_lv_lens.append(hlv_len)
            a_ans_lens.append(len(ans))
            if hlv_len > 0:
                has_lv += 1
            if ha_len == 0:
                cold_0 += 1
            elif ha_len <= 5:
                sparse_1_5 += 1
            else:
                freq_gt5 += 1
            for p in ans:
                a_ans_pids.add(int(p))
    n_ad = a_pf.metadata.num_rows
    res["ad_test"] = {
        "rows": n_ad,
        "unique_uids": len(a_uids),
        "uid_overlap_with_release": len(a_uids & release_uids),
        "hist_ad_len": quantiles(a_hist_lens),
        "hist_longview_len": quantiles(a_lv_lens),
        "has_hist_longview_pct": round(has_lv / max(n_ad, 1) * 100, 2),
        "answer_pid_len": quantiles(a_ans_lens),
        "unique_answer_pids": len(a_ans_pids),
        "ad_cold_start_buckets": {
            "cold_0": cold_0,
            "cold_0_pct": round(cold_0 / max(n_ad, 1) * 100, 2),
            "sparse_1_5": sparse_1_5,
            "sparse_1_5_pct": round(sparse_1_5 / max(n_ad, 1) * 100, 2),
            "freq_gt5": freq_gt5,
            "freq_gt5_pct": round(freq_gt5 / max(n_ad, 1) * 100, 2),
        },
    }

    # 3. label_pred_test
    lp_fp = raw_dir / "benchmark_data/label_pred/label_pred_test.parquet"
    lp_pf = pq.ParquetFile(lp_fp)
    ans_dist = {}
    lp_uids = set()
    cand_sid_parsed = 0
    for batch in lp_pf.iter_batches(batch_size=20000, columns=["metadata", "messages"]):
        d = batch.to_pydict()
        for m_str, msg_str in zip(d["metadata"], d["messages"]):
            m = json.loads(m_str)
            lp_uids.add(int(m["uid"]))
            ans = str(m.get("answer", ""))
            ans_dist[ans] = ans_dist.get(ans, 0) + 1
            if SID_RE.search(msg_str[-220:]):
                cand_sid_parsed += 1
    res["label_pred_test"] = {
        "rows": lp_pf.metadata.num_rows,
        "unique_uids": len(lp_uids),
        "uid_overlap_with_release": len(lp_uids & release_uids),
        "answer_distribution": ans_dist,
        "candidate_sid_parsed": cand_sid_parsed,
    }

    # 4. Auxiliary coverage check (video_ad_pid2sid & pid2caption)
    sid_pf = pq.ParquetFile(raw_dir / "video_ad_pid2sid.parquet")
    sid_pids = set()
    for batch in sid_pf.iter_batches(batch_size=100000, columns=["pid"]):
        for p in batch.to_pydict()["pid"]:
            sid_pids.add(int(p))

    cap_pf = pq.ParquetFile(raw_dir / "pid2caption.parquet")
    cap_pids = set()
    for batch in cap_pf.iter_batches(batch_size=100000, columns=["pid"]):
        for p in batch.to_pydict()["pid"]:
            cap_pids.add(int(p))

    res["aux_coverage"] = {
        "video_ad_pid2sid_count": len(sid_pids),
        "pid2caption_count": len(cap_pids),
        "video_test_ans_sid_cov_pct": round(len(v_ans_pids & sid_pids) / max(len(v_ans_pids), 1) * 100, 2),
        "video_test_ans_cap_cov_pct": round(len(v_ans_pids & cap_pids) / max(len(v_ans_pids), 1) * 100, 2),
        "ad_test_ans_sid_cov_pct": round(len(a_ans_pids & sid_pids) / max(len(a_ans_pids), 1) * 100, 2),
        "ad_test_ans_cap_cov_pct": round(len(a_ans_pids & cap_pids) / max(len(a_ans_pids), 1) * 100, 2),
    }
    return res


def format_markdown(schemas: dict, release_stats: dict, bench_stats: dict) -> str:
    lines = [
        "# OpenOneRec-RecIF 数据剖析报告 (Phase 0 EDA)",
        "",
        "## 1. 核心数据表体量与 Schema",
        "",
    ]
    for name, info in schemas.items():
        cols = list(info["columns"].keys())
        nrows = info['num_rows']
        lines.append(f'- **{name}**: `{nrows:,}` 行, 列 `{cols}`')

    lines += [
        "",
        "## 2. 主数据表 (`onerec_bench_release.parquet`) 分布",
        f"- 总行数 / 唯一用户 `uid`: `{release_stats[total_rows]:,}` / `{release_stats[unique_uids]:,}` (全部 `split=0`)",
        f"- 含目标视频样本: `{release_stats[has_target_video_rows]:,}` | 含目标广告样本: `{release_stats[has_target_ad_rows]:,}`",
        f"- Video 历史长度 (`hist_video_pid`): `p50={release_stats[hist_video_len].get(p50)}`, `p95={release_stats[hist_video_len].get(p95)}`, `max={release_stats[hist_video_len].get(max)}`",
        f"- Ad 历史长度 (`hist_ad_pid`): `p50={release_stats[hist_ad_len].get(p50)}`, `p95={release_stats[hist_ad_len].get(p95)}`, `max={release_stats[hist_ad_len].get(max)}`",
        f"- 迁移长播序列 (`hist_longview_video_list`): `p50={release_stats[hist_longview_video_list_len].get(p50)}`, `p95={release_stats[hist_longview_video_list_len].get(p95)}`, `max={release_stats[hist_longview_video_list_len].get(max)}`",
        f"- Ad 冷启动切片: `cold_0={release_stats[ad_cold_start_buckets][cold_0_pct]}%`, `sparse_1_5={release_stats[ad_cold_start_buckets][sparse_1_5_pct]}%`, `freq_gt5={release_stats[ad_cold_start_buckets][freq_gt5_pct]}%`",
        f"- 词表统计: Video `pid` `{release_stats[unique_video_pids]:,}`, Ad `pid` `{release_stats[unique_ad_pids]:,}`, 跨域重叠 `{release_stats[video_ad_pid_overlap]:,}`",
        "",
        "## 3. Benchmark 测试集分布 & 防泄漏校验 (`video_test`, `ad_test`, `label_pred_test`)",
        f"- `video_test`: `{bench_stats[video_test][rows]:,}` 行, 与 release 重叠 UID=`{bench_stats[video_test][uid_overlap_with_release]}`, `hist_pid` p50=`{bench_stats[video_test][hist_pid_len].get(p50)}`, `answer_pid` p50=`{bench_stats[video_test][answer_pid_len].get(p50)}`, 唯一正样本 `{bench_stats[video_test][unique_answer_pids]:,}`",
        f"- `ad_test`: `{bench_stats[ad_test][rows]:,}` 行, 与 release 重叠 UID=`{bench_stats[ad_test][uid_overlap_with_release]}`, `hist_ad` p50=`{bench_stats[ad_test][hist_ad_len].get(p50)}`, `hist_longview` p50=`{bench_stats[ad_test][hist_longview_len].get(p50)}` (非空率 `{bench_stats[ad_test][has_hist_longview_pct]}%`)",
        f"  - `ad_test` 冷启动切片: `cold_0={bench_stats[ad_test][ad_cold_start_buckets][cold_0_pct]}%`, `sparse_1_5={bench_stats[ad_test][ad_cold_start_buckets][sparse_1_5_pct]}%`, `freq_gt5={bench_stats[ad_test][ad_cold_start_buckets][freq_gt5_pct]}%`",
        f"- `label_pred_test`: `{bench_stats[label_pred_test][rows]:,}` 行, 与 release 重叠 UID=`{bench_stats[label_pred_test][uid_overlap_with_release]}`, 标签分布 `{bench_stats[label_pred_test][answer_distribution]}`, SID 可解析率 `{bench_stats[label_pred_test][candidate_sid_parsed]}/{bench_stats[label_pred_test][rows]}`",
        "",
        "## 4. 辅助表（SID & Caption）对测试正样本覆盖率",
        f"- `video_ad_pid2sid` 总条目: `{bench_stats[aux_coverage][video_ad_pid2sid_count]:,}` | `pid2caption` 总条目: `{bench_stats[aux_coverage][pid2caption_count]:,}`",
        f"- `video_test` 正样本 SID 覆盖率: `{bench_stats[aux_coverage][video_test_ans_sid_cov_pct]}%` | Caption 覆盖率: `{bench_stats[aux_coverage][video_test_ans_cap_cov_pct]}%`",
        f"- `ad_test` 正样本 SID 覆盖率: `{bench_stats[aux_coverage][ad_test_ans_sid_cov_pct]}%` | Caption 覆盖率: `{bench_stats[aux_coverage][ad_test_ans_cap_cov_pct]}%`",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Run memory-safe EDA on OpenOneRec-RecIF.")
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.yaml")))
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw_dir = Path(cfg["paths"]["raw_dir"])
    eda_dir = Path(cfg["paths"]["eda_dir"])
    output_dir = Path(cfg["paths"]["output_dir"])
    eda_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    target_parquets = [
        "onerec_bench_release.parquet",
        "benchmark_data/video/video_test.parquet",
        "benchmark_data/ad/ad_test.parquet",
        "benchmark_data/label_pred/label_pred_test.parquet",
        "video_ad_pid2sid.parquet",
        "pid2caption.parquet",
    ]
    schemas = {rel: inspect_schema(raw_dir / rel) for rel in target_parquets}
    with open(eda_dir / "schema_inspect.json", "w", encoding="utf-8") as f:
        json.dump(schemas, f, indent=2, ensure_ascii=False)

    release_stats, release_uids = analyze_release(raw_dir)
    bench_stats = analyze_benchmark_tests(raw_dir, release_uids)

    stats = {"schemas": schemas, "release": release_stats, "benchmark": bench_stats}
    with open(eda_dir / "eda_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    md = format_markdown(schemas, release_stats, bench_stats)
    (eda_dir / "eda_report.md").write_text(md, encoding="utf-8")
    (output_dir / "eda_report.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()

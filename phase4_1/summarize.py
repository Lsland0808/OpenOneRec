from common import *
from select_best import metrics
import torch, numpy as np


def slices(data, x):
    freq = data.freq[data.y == 1]
    groups = {
        "unseen": freq == 0,
        "tail_1_5": (freq >= 1) & (freq <= 5),
        "head_gt5": freq > 5,
    }
    if data.d == "ad":
        for k in ["cold_0", "sparse_1_5", "freq_gt5"]:
            groups[k] = data.q.ad_hist_bucket.values == k
    else:
        ids = torch.load(
            BASE["phase1_vocab_path"], map_location="cpu", weights_only=False
        )["idx2pid"][2:]
        mask = np.isin(data.q.pos_pid.values, np.asarray(ids, dtype=np.int64))
        groups.update(in_vocab=mask, oov=~mask)
    return {
        k: {
            name: metrics(data.y[ix], v[ix])
            for name, v in [("baseline", data.base), ("selected", x)]
        }
        for k, ix in groups.items()
        if ix.any()
    }


def summary(results, eff, cuts, ci, rows, version):
    for name, obj in [
        ("efficiency", eff),
        ("slice_metrics", cuts),
        ("bootstrap_ci", ci),
    ]:
        write(O / (name + ".json"), obj)
    tiger = read(T / "outputs/phase2_1_results.json")
    write(
        O / "phase4_1_results.json",
        dict(
            version=version,
            revision=os.environ["REV"],
            domains=results,
            validation=rows,
            ci=ci,
            slices=cuts,
            efficiency=eff,
        ),
    )
    lines = [
        "# Phase 4-1 双域 Track A v2",
        "",
        f"Git `{os.environ['REV']}`",
        "",
        "|模型|Video GAUC / NDCG@10|Ad GAUC / NDCG@10|",
        "|---|---|---|",
        "|SASRec|0.6683 / 0.2770|0.8363 / 0.4751|",
        "|PLE + Dual-DIN|0.6091 / 0.2445|0.8647 / 0.4318|",
    ]

    def fmt(m):
        return f"{m['gauc']:.6f} / {m['ndcg@10']:.6f}"

    for mode in ["single", "mixed"]:
        cells = [
            fmt(
                tiger[d + "_only" if mode == "single" else mode]["metrics"][d + "_a"][
                    "overall"
                ]
            )
            for d in ("video", "ad")
        ]
        lines.append("|TIGER " + mode + "|" + "|".join(cells) + "|")
    for name, key in [("OneRec", "baseline"), ("Phase 4-1", "test")]:
        lines.append(
            "|"
            + name
            + "|"
            + "|".join(fmt(results[d][key]) for d in ("video", "ad"))
            + "|"
        )
    for d, r in results.items():
        c = r["selected"]
        lines.extend(["", f"## {d} · P{c['p']} S{c['s']} α={c['alpha']}"])
        for key, v in ci[d].items():
            lo, hi = v["ci95"]
            lines.append(
                f"- Δ{key} {v['delta']:+.6f}，用户聚类 95% CI [{lo:+.6f}, {hi:+.6f}]"
            )
        lines.append(
            f"- 推理 P50 / P99 为 {eff[d+'_test']['p50_ms']:.2f} / {eff[d+'_test']['p99_ms']:.2f} ms"
        )
        if r["failures"]:
            lines.append(
                "- GAUC 降幅最大的请求（sample_id，ΔGAUC）为 "
                + "、".join(
                    f"{f['sample_id']} ({f['delta_gauc']:+.4f})" for f in r["failures"]
                )
            )
        for k, v in cuts[d + "_test"].items():
            lines.append(
                f"- {k}，{v['selected']['num_samples']} 条，{fmt(v['baseline'])} → {fmt(v['selected'])}"
            )
        lines += ["", "|验证组|α|GAUC / NDCG@10|", "|---|---|---|"]
        for row in rows:
            if row["domain"] == d:
                lines.append(f"|P{row['p']} S{row['s']}|{row['alpha']}|{fmt(row)}|")
    lines += [
        "",
        "P4/P5 仅用于 Video 验证诊断。OOV 按 idx2pid 重算。热门度按训练目标 SID 频次分桶。",
    ]
    (O / "phase4_1_summary.md").write_text("\n".join(lines) + "\n")

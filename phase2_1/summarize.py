import json
from common import ROOT, OUT, CKROOT, ASSET, write


def read(p):
    return json.loads(p.read_text())


def summarize():
    results = {
        "run": read(ROOT / "status.json"),
        "beauty": read(OUT / "upstream_reproduction.json"),
        "coverage": read(ASSET / "coverage.json"),
    }
    perf = {}
    lines = [
        "# Phase 2-1 TIGER 实测",
        "",
        f"Git `{results['run']['revision']}` · 上游 `{results['run']['upstream']}`",
        "",
        "Beauty NDCG@20 实测 %.6f，上游报告 0.03940。"
        % results["beauty"]["measured"]["ndcg@20"],
        "",
        "| 模型 | 域 | GAUC | NDCG@10 | SID Pass@32 | SID Recall@32 | PID Recall@32 | PID 缺映射率 | Label AUC |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in ["video_only", "ad_only", "mixed"]:
        metrics = read(OUT / f"{mode}.json")
        results[mode] = dict(
            metrics=metrics, training=read(CKROOT / mode / "done.json")
        )
        perf[mode] = {
            key: v["efficiency"] for key, v in metrics.items() if "efficiency" in v
        }
        for d in ["video", "ad"]:
            if d + "_a" not in metrics:
                continue
            a = metrics[d + "_a"]["overall"]
            b = metrics[d + "_b"]
            label = (
                metrics.get("label_pred", {}).get("auc", "—") if d == "video" else "—"
            )
            lines.append(
                f"| {mode} | {d} | {a['gauc']} | {a['ndcg@10']} | {b['sid']['pass@32']:.6f} | {b['sid']['recall@32']:.6f} | {b['pid']['recall@32']:.6f} | {b['unmapped_rate']:.2%} | {label} |"
            )
    write(OUT / "efficiency.json", perf)
    write(OUT / "phase2_1_results.json", results)
    (OUT / "phase2_1_summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    summarize()

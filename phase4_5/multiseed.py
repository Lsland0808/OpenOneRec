import csv
from statistics import mean, stdev


def report(summary, out):
    rows = []
    for name in ("T3", "T3_ad_only", "T3_biz"):
        runs = [summary[name + suffix] for suffix in ("", "_seed2025", "_seed2026")]
        for split, metrics in runs[0]["metrics"].items():
            for key in metrics:
                vals = [r["metrics"][split][key] for r in runs]
                for base in (["T3", "T3_ad_only"] if name == "T3_biz" else ["T3"]):
                    ref = [summary[base+s]["metrics"][split][key] for s in ("", "_seed2025", "_seed2026")]
                    diff = [a-b for a,b in zip(vals,ref)]
                    rows.append([name,split,key,*vals,mean(vals),stdev(vals),base,*diff,mean(diff),sum(x>0 for x in diff)])
    header = "model split metric s42 s2025 s2026 mean sd reference d42 d2025 d2026 mean_delta wins".split()
    with (out/"t3_multiseed_summary.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerows([header,*rows])
    lines = ["# GRPO 三种子对照", "|".join(header), "|".join(["---"]*len(header))]
    lines.extend("|".join(f"{x:.6f}" if isinstance(x,float) else str(x) for x in row) for row in rows)
    lines += ["", "## 负奖励触发比例"]
    for k,v in summary.items():
        t = v["training"]
        if t.get("neg_hits") is not None:
            lines.append(f"- {k} {t['neg_hits']/t['rollouts']:.4%}")
    (out/"t3_multiseed_summary.md").write_text("\n".join(lines)+"\n")

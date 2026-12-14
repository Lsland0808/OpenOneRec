import pandas as pd


def summarize(results, folder):
    rows = []
    lat = []
    cal = []
    for label, r in results.items():
        row = dict(
            run=label,
            seed=r["seed"],
            checkpoint=r["key"],
            val_gauc=r["monitor"],
            track_b=r["track_b"]["auc"],
            coverage=r["track_b"]["coverage"],
        )
        for dom in ["video", "ad"]:
            v = r[dom]
            for key in ["auc", "gauc", "ndcg", "mrr", "hr"]:
                row[dom + "_" + key] = v[key]
            if dom + "_val" in r:
                for bucket, values in r[dom + "_val"]["slices"].items():
                    if bucket in ("cold_0", "sparse_1_5", "freq_gt5"):
                        for metric in ("n", "gauc", "ndcg", "hr"):
                            row[dom + "_val_" + bucket + "_" + metric] = values[metric]
            for key, m in v["slices"].items():
                row[dom + "_" + key] = m.get("gauc", m.get("auc"))
            scaled = label.startswith(
                ("D6_", "final_", "minus_")
            ) and not label.startswith("minus_temperature")
            for mode in ["raw", "scaled"]:
                cal.append(
                    dict(
                        run=label,
                        domain=dom,
                        mode=mode,
                        temperature=v["temperature"] if mode == "scaled" else 1.0,
                        **v[mode],
                    )
                )
            row[dom + "_ece"] = v["scaled" if scaled else "raw"]["ece"]
        rows.append(row)
        lat.append(dict(run=label, **r["latency"]))
    df = pd.DataFrame(rows)
    times = pd.DataFrame(lat)
    for name, frame in [
        ("ablation", df),
        ("latency", times),
        ("scaling", df[df.run.str.startswith("Scale_")].merge(times, on="run")),
        ("calibration", pd.DataFrame(cal)),
    ]:
        frame.to_csv(folder / f"phase3_{name}.csv", index=False)
    with (folder / "phase3_summary.md").open("w") as out:
        print(
            "# Phase 3 全量 Top-50 评测\n\n历史各项最佳来自不同模型。延迟按本次 Ad 批量 256 测量。\n",
            file=out,
        )
        print(
            "|实验|Video GAUC|Video NDCG@10|Ad GAUC|Ad NDCG@10|P50 ms|\n|---|---:|---:|---:|---:|---:|\n|历史参照|0.6683|0.2770|0.8647|0.4751|22.76|",
            file=out,
        )
        for r in df.merge(times, on="run").itertuples():
            print(
                f"|{r.run}|{r.video_gauc:.5f}|{r.video_ndcg:.5f}|{r.ad_gauc:.5f}|{r.ad_ndcg:.5f}|{r.p50:.2f}|",
                file=out,
            )
        print("\n## 相对同种子基线的平均变化（百分点）\n", file=out)
        cols = ["video_gauc", "video_ndcg", "ad_gauc", "ad_ndcg"]
        ref = df[df.run.str.startswith("baseline_")].set_index("seed")
        for name, group in df.groupby(df.run.str.rsplit("_", n=1).str[0]):
            change = group[cols].to_numpy() - ref.loc[group.seed, cols].to_numpy()
            print(
                "-",
                name,
                len(group),
                "次",
                ", ".join(f"{k} {v:+.3f}" for k, v in zip(cols, change.mean(0) * 100)),
                file=out,
            )

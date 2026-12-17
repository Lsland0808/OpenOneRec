from settings import *


def main():
    results = {
        "revision": REV,
        "parent": CFG["parent_revision"],
        "training": {},
        "groups": {},
    }
    lines = [
        "# Phase 4-2 双域 LoRA",
        "",
        f"Git `{REV}`，对照为同协议 A0。A3 按域路由 A1、A2，A4 共享与分域联合训练。",
        "",
        "|组别|打分|域|A0 GAUC|GAUC|ΔGAUC [95% CI]|NDCG@10|QPS|",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for name in DOMAINS:
        train = read(CK / "train" / name / "done.json")
        require(train["revision"] == REV, name)
        results["training"][name] = train
    for g in ("A3", "A4"):
        data = {d: read(OUT / f"{g}_{d}.json") for d in DOMAINS["A4"]}
        results["groups"][g] = data
        for protocol in ("native", "selected"):
            diff = {}
            for d, r in data.items():
                require(r["revision"] == REV, d)
                t = r["test"][protocol]
                m = t["metrics"]
                require(m["num_samples"] == (38781 if d == "video" else 27677), d)
                ci = t["ci"]["gauc"]
                diff[d] = ci["delta"]
                lo, hi = ci["ci95"]
                lines.append(
                    f"|{g}|{protocol}|{d}|{t['A0']['gauc']:.6f}|{m['gauc']:.6f}|{diff[d]:+.6f} [{lo:+.6f}, {hi:+.6f}]|{m['ndcg@10']:.6f}|{t['performance']['qps']:.2f}|"
                )
            results.setdefault("criterion", {})[g + "_" + protocol] = (
                diff["ad"] > 0 and diff["video"] >= -0.001
            )
    lines += ["", "业务判据为广告 GAUC 提升且视频 GAUC 降幅不超过 0.001。"]
    lines.extend(
        f"- {k} {'通过' if v else '未通过'}" for k, v in results["criterion"].items()
    )
    write(OUT / "phase4_2_results.json", results)
    (OUT / "phase4_2_summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

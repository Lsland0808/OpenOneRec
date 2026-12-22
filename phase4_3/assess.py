from dpo import *
from phase4_2.evaluate import rows, perf, Split, adjust, bootstrap, metrics, slices


def old(data, c):
    root = ROOT / "cache" / PARENT / hashlib.sha256(A4.read_bytes()).hexdigest() / "A4"
    # The existing reader validates PID order on every chunk.
    return rows(data, c["p"], root, True, None, None, data.n)


def adjusted(a, data, c):
    return adjust(a[:, 50:100] if c["s"] >= 2 else a[:, :50], data.lp, c["alpha"])


def neg_rate(data, x):
    if data.d != "video" or "hist_not_interested" not in data.q:
        return None
    top = np.argsort(-x, axis=1, kind="stable")[:, :10]
    hits = []
    for k, (_, row) in enumerate(data.q.iterrows()):
        history = set(p for p, b in zip(row.hist_primary, row.hist_not_interested) if b)
        if history:
            hits.append(bool(history.intersection(data.pids[k, top[k]])))
    return dict(eligible=len(hits), hit10=sum(hits) / len(hits) if hits else None)


def evaluate(group, d):
    path = (
        A4 if group == "D0" else R / "checkpoints" / REV / "train" / group / "final.pt"
    )
    model, tok = create("A4", False)
    state = load(model, path, PARENT if group == "D0" else REV)
    if group != "D0":
        require(state["group"] == group and state["step"] == state["total"], path)
    model.set_domain(d)
    model.requires_grad_(False).eval()
    m = mapping()
    c = read(ROOT / "outputs/selected_config.json")[d]
    parent = read(ROOT / "outputs" / f"A4_{d}.json")
    require(parent["selected"] == c and parent["revision"] == PARENT, "A4 mismatch")
    result = dict(revision=REV, group=group, domain=d, selected=c)
    for part in ("val", "test"):
        data = Split(m, d, part)
        a0 = old(data, c)
        base = adjusted(a0, data, c)
        ref = parent[part]["selected"]["metrics"]
        require(
            abs(metrics(data.y, base)["gauc"] - ref["gauc"]) < 1e-7, "cache mismatch"
        )
        if group == "D0" and part == "test":
            continue
        n = 128 if group == "D0" else data.n
        a = rows(
            data,
            c["p"],
            CACHE / group / hashlib.sha256(path.read_bytes()).hexdigest(),
            model,
            tok,
            META,
            n,
        )
        if group == "D0":
            delta = float(abs(a[:, :50] - a0[:n, :50]).max())
            require(delta < 0.2, "D0 drift")
            result[part] = dict(delta=delta, n=n)
        else:
            x = adjusted(a, data, c)
            data.base = base
            result[part] = dict(
                metrics=metrics(data.y, x),
                A4=ref,
                performance=perf(a),
                A4_perf=perf(a0),
                slices=slices(data, x),
                negative=neg_rate(data, x),
                A4_negative=neg_rate(data, base),
            )
            if part == "test":
                result[part]["ci"] = bootstrap(
                    data.q.uid.values, data.y, x, base, 2000, 42
                )
        print(group, d, part, result[part].get("metrics", result[part].get("delta")))
    write(OUT / f"{group}_{d}.json", result)


def report():
    allrows = {}
    lines = [
        "# A4 + DPO",
        "",
        f"Git {REV}",
        "",
        "|组别|域|GAUC|ΔGAUC [95% CI]|NDCG@10|平均延迟变化|",
        "|---|---|---|---|---|---|",
    ]
    for g in ("D1", "D2"):
        ok = True
        for d in ("video", "ad"):
            r = read(OUT / f"{g}_{d}.json")
            require(r["revision"] == REV, "mixed runs")
            allrows[g + "_" + d] = r
            a = r["test"]
            ci = a["ci"]["gauc"]
            ratio = a["performance"]["mean_ms"] / a["A4_perf"]["mean_ms"] - 1
            ok &= (
                ci["delta"] > 0 if d == "ad" else ci["delta"] >= -0.001
            ) and ratio <= 0.05
            lines.append(
                f"|{g}|{d}|{a['metrics']['gauc']:.6f}|{ci['delta']:+.6f} {ci['ci95']}|{a['metrics']['ndcg@10']:.6f}|{ratio:+.2%}|"
            )
        allrows[g + "_pass"] = bool(ok)
    write(OUT / "phase4_3_results.json", allrows)
    (OUT / "phase4_3_summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report()
    else:
        evaluate(*sys.argv[1:])

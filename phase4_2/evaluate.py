from settings import *
import time, hashlib
import numpy as np
import torch
from phase4_1.evaluate import Split
from prepare_priors import mapping
from scoring import score, tokens
from prompts import prompt
from select_best import metrics, adjust, bootstrap
from summarize import slices
from train import create, restore, route, load_model_v100


def rows(data, p, root, model, tok, meta, n):
    parts = []
    for start in range(0, n, 200):
        end = min(n, start + 200)
        f = root / data.key / f"P{p}" / f"{start}-{end}.npz"
        if not f.exists():
            require(model is not None, f)
            f.parent.mkdir(parents=True, exist_ok=True)
            buf = []
            for i in range(start, end):
                t = time.perf_counter()
                ids, _ = prompt(data.d, p, data.q.iloc[i], data.m, tok, data.raw[i])
                ll, tr, size = score(model, ids, tokens(data.m, data.pids[i], meta))
                buf.append(np.r_[ll, tr, 1000 * (time.perf_counter() - t), size])
            tmp = f.with_suffix(".tmp.npz")
            np.savez(tmp, rows=buf, pid=data.pids[start:end])
            tmp.replace(f)
            print(root.name, data.key, p, end, n)
        with np.load(f) as z:
            require(np.array_equal(z["pid"], data.pids[start:end]), f)
            a = z["rows"]
            require(
                a.shape == (end - start, 102 if model is not None else 104)
                and np.isfinite(a).all(),
                f,
            )
            parts.append(a)
    return np.concatenate(parts)


def perf(a):
    ms = a[:, 100]
    return dict(
        mean_ms=ms.mean(),
        p50_ms=np.median(ms),
        p99_ms=np.percentile(ms, 99),
        qps=1000 / ms.mean(),
        chunks=np.unique(a[:, -1]).tolist(),
    )


def baseline(data, choice, prev):
    p, s = choice["p"], choice["s"]
    if p == 0 and s < 2:
        raw = data.base
    else:
        a = rows(data, p, PREV / "cache" / prev["version"], None, None, None, data.n)
        raw = a[:, 50:100] if s >= 2 else a[:, :50]
    x = adjust(raw, data.lp, choice["alpha"])
    ref = prev["domains"][data.d]["test"]
    for k, v in metrics(data.y, x).items():
        require(abs(ref[k] - v) < 1e-6, k)
    return x


def replay(m, meta, prev):
    model, tok = load_model_v100(BASE["model_path"], str(LORA))
    out = {}
    for d in DOMAINS["A4"]:
        data = Split(m, d, "val")
        n = CFG["smoke_requests"]
        a = rows(data, 0, ROOT / "cache" / REV / "A0", model, tok, meta, n)
        delta = float(abs(a[:, :50] - data.base[:n]).max())
        agree = float((a[:, :50].argmax(1) == data.base[:n].argmax(1)).mean())
        print(d, delta, agree)
        require(delta < 0.2 and agree >= 0.97, d)
        out[d] = dict(max_delta=delta, top1=agree)
        for part in ("val", "test"):
            data = Split(m, d, part)
            choice = prev["domains"][d]["selected"]
            if part == "test":
                baseline(data, choice, prev)
    write(OUT / "A0_replay.json", dict(revision=REV, checks=out))


def evaluate(group, d, m, meta, prev):
    mode = {"video": "A1", "ad": "A2"}[d] if group == "A3" else "A4"
    path = CK / "train" / mode / "best.pt"
    model, tok = create(mode, False)
    step = restore(model, path)["step"]
    route(model, d)
    model.requires_grad_(False).eval()
    choice = prev["domains"][d]["selected"]
    root = ROOT / "cache" / REV / hashlib.sha256(path.read_bytes()).hexdigest() / mode
    result = dict(revision=REV, mode=mode, step=step, selected=choice)
    for part in ("val", "test"):
        data = Split(m, d, part)
        selected_base = baseline(data, choice, prev) if part == "test" else None
        runs = {}
        result[part] = {}
        for name, c in [("native", dict(p=0, s=0, alpha=0)), ("selected", choice)]:
            p = c["p"]
            if p not in runs:
                runs[p] = rows(data, p, root, model, tok, meta, data.n)
            a = runs[p]
            x = adjust(a[:, 50:100] if c["s"] >= 2 else a[:, :50], data.lp, c["alpha"])
            if name == "native":
                base = data.base
            elif part == "test":
                base = selected_base
            else:
                old = rows(
                    data, p, PREV / "cache" / prev["version"], None, None, None, data.n
                )
                raw = (
                    old[:, 50:100]
                    if c["s"] >= 2
                    else (data.base if p == 0 else old[:, :50])
                )
                base = adjust(raw, data.lp, c["alpha"])
            row = dict(
                metrics=metrics(data.y, x),
                A0=metrics(data.y, base),
                performance=perf(a),
            )
            if part == "test":
                row["ci"] = bootstrap(
                    data.q.uid.values, data.y, x, base, CFG["bootstrap"], BASE["seed"]
                )
                native = data.base
                data.base = base
                row["slices"] = slices(data, x)
                data.base = native
            result[part][name] = row
            print(group, d, part, name, row["metrics"])
    result["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
    write(OUT / f"{group}_{d}.json", result)


if __name__ == "__main__":
    prev = read(PREV / "outputs/phase4_1_results.json")
    require(read(OUT / "selected_config.json") == gate(), "selection drift")
    m = mapping()
    meta = read(B / "outputs/token_meta.json")
    if sys.argv[1] == "A0":
        replay(m, meta, prev)
    else:
        evaluate(sys.argv[1], sys.argv[2], m, meta, prev)

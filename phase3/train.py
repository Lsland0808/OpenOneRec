import gc, math, time, json, hashlib, traceback, subprocess
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from data import ROOT, P, HERE, load, atomic, Data, semantics
from objectives import loss, temperature, evaluate, metrics
from ranker import Ranker, PLEDIN

DOMAINS = ("video", "ad")
DEVICE = "cuda"
REPORT = ROOT / "reports"
BASE = P["ckpt_dir"] / "ple_dual_din/best.pt"


def write(path, value):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
    tmp.replace(path)


def subset(x, i, j):
    return {k: v[i:j].to(DEVICE) for k, v in x.items()}


@torch.no_grad()
def score(m, x, mask=False, bs=64):
    m.eval()
    scores = []
    for i in range(0, len(x["c"]), bs):
        batch = subset(x, i, i + bs)
        if mask:
            batch["f"] = torch.zeros_like(batch["f"])
        with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
            scores.append(m(**batch).float().cpu())
    z = torch.cat(scores).numpy()
    if not np.isfinite(z).all():
        raise FloatingPointError("nonfinite predictions")
    return z


def validation(m, data):
    results = {}
    for name in DOMAINS:
        ev = data.ev[name + "_val"]
        keep = ~ev["cal"]
        z = score(m, ev["x"], True)
        results[name] = metrics(ev["y"][keep], z[keep])
    return sum(v["gauc"] for v in results.values()) / 2, results


@torch.no_grad()
def regression(data):
    state = load(BASE)["model_state_dict"]
    old = PLEDIN(data.n).to(DEVICE).eval()
    new = Ranker(data.n, {}).to(DEVICE).eval()
    old.load_state_dict(state)
    new.load_state_dict(state)
    for name in DOMAINS:
        x = subset(data.ev[name + "_val"]["x"], 0, 8)

        def ids(a):
            return x[a].masked_fill(x[a] >= data.n, 1)

        z = old(
            ids("c"), ids("h"), x["d"], x["b"][:, 0], x["b"][:, 1], x["l"], ids("a")
        )
        torch.testing.assert_close(new(**x), z)
    print("Phase 1-3 checkpoint regression passed")


def fit(m, data, seed, cfg, folder, micro):
    best = folder / "best.pt"
    last = folder / "last.pt"
    emb = m.item_emb.weight
    opt = torch.optim.AdamW(
        [
            dict(params=[emb], weight_decay=1e-5),
            dict(params=[p for p in m.parameters() if p is not emb], weight_decay=1e-4),
        ],
        lr=0.001,
    )
    scaler = torch.amp.GradScaler(DEVICE, enabled=DEVICE == "cuda")
    history = []
    if last.exists():
        ck = load(last)
        m.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scale"])
        history = ck["history"]
        del ck
    steps = math.ceil(len(data.targets) / 256)
    for epoch in range(len(history), 15):
        if history and len(history) - 1 - np.argmax(history) >= 3:
            break
        torch.manual_seed(seed + epoch)
        m.train()
        total = 0.0
        for j, x in enumerate(data.batches(seed + epoch)):
            progress = (epoch * steps + j + 1) / (steps * 15)
            lr = (
                0.001 * progress / 0.05
                if progress < 0.05
                else 0.00001
                + 0.00099 * (1 + math.cos(math.pi * (progress - 0.05) / 0.95)) / 2
            )
            for group in opt.param_groups:
                group["lr"] = lr
            opt.zero_grad(set_to_none=True)
            size = len(x["d"])
            for i in range(0, size, micro):
                a = subset(x, i, i + micro)
                with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                    z = m(**a)
                    value = loss(z, a["d"], cfg.get("loss", "bce"))
                    if hasattr(m, "mixer"):
                        value = value + 0.01 * m.mixer.balance
                    value = value * len(a["d"]) / size
                if not torch.isfinite(value):
                    raise FloatingPointError("nonfinite loss")
                total += value.item()
                scaler.scale(value).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            if j % 200 == 0:
                print("step", epoch, j, round(total / (j + 1), 5))
        monitor, res = validation(m, data)
        print("epoch", epoch, "validation", res)
        if not history or monitor > max(history):
            atomic(best, m.state_dict())
        history.append(monitor)
        atomic(
            last,
            dict(
                model=m.state_dict(),
                scale=scaler.state_dict(),
                opt=opt.state_dict(),
                history=history,
            ),
        )
    m.load_state_dict(load(best))
    return history


@torch.no_grad()
def benchmark(m, x):
    m.eval()
    a = subset(x, 0, 256)
    times = []
    with torch.autocast(DEVICE):
        for i in range(60):
            torch.cuda.synchronize()
            start = time.perf_counter()
            m(**a)
            torch.cuda.synchronize()
            if i >= 10:
                times.append((time.perf_counter() - start) * 1000)
    out = dict(
        p50=float(np.median(times)),
        p95=float(np.percentile(times, 95)),
        qps=float(len(a["d"]) * 1000 / np.mean(times)),
        parameters=sum(p.numel() for p in m.parameters()),
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
    )
    if hasattr(m, "mixer") and hasattr(m.mixer.blocks[0], "load"):
        out["expert_load"] = [b.load.tolist() for b in m.mixer.blocks]
    return out


def experiment(data, table, cfg, seed, folder, micro):
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    m = Ranker(data.n, cfg, *table).to(DEVICE)
    hist = fit(m, data, seed, cfg, folder, micro)
    monitor, val = validation(m, data)
    result = dict(
        config=cfg, seed=seed, micro=micro, monitor=monitor, selection=val, history=hist
    )
    for domain in DOMAINS:
        ev = data.ev[domain + "_val"]
        z = score(m, ev["x"], True)
        cal = ev["cal"]
        t = temperature(ev["y"][cal], z[cal])
        result[domain + "_val"] = evaluate(ev, z, data.n, data.covered, t)
        if domain == "video":
            result["video_val_feedback"] = metrics(ev["y"], score(m, ev["x"]))
        test = data.ev[domain + "_test"]
        result[domain] = evaluate(test, score(m, test["x"]), data.n, data.covered, t)
    x, y = data.lp
    ids = x["c"].numpy()
    result["track_b"] = dict(
        auc=float(roc_auc_score(y, score(m, x, bs=512).ravel())),
        coverage=float(((ids >= 2) & (ids < data.n)).mean()),
    )
    result["latency"] = benchmark(m, data.ev["ad_test"]["x"])
    result["latency"]["caption_device"] = (
        str(table[1].device) if cfg.get("cap") else "off"
    )
    return result


def run(data, table, cfg, seed, revision):
    key = hashlib.sha256(
        json.dumps([revision, data.fingerprint, cfg, seed], sort_keys=True).encode()
    ).hexdigest()[:20]
    folder = ROOT / "checkpoints" / key
    folder.mkdir(exist_ok=True)
    output = ROOT / "outputs" / f"{key}.json"
    if output.exists() and (folder / "best.pt").is_file():
        r = json.loads(output.read_text())
        if r["config"] == cfg and r["seed"] == seed and r["key"] == key:
            if (folder / "best.pt").stat().st_size == r.get("weight_bytes"):
                return r
    for micro in (256, 128, 64):
        gc.collect()
        torch.cuda.empty_cache()
        try:
            r = experiment(data, table, cfg, seed, folder, micro)
            r.update(
                key=key,
                commit=revision,
                weight_bytes=(folder / "best.pt").stat().st_size,
            )
            write(output, r)
            return r
        except torch.cuda.OutOfMemoryError:
            if micro == 64:
                raise
            print("OOM, retry with microbatch", micro // 2)


def schedule(execute):
    base = {}
    for stage, variants in [
        (
            "A",
            [
                {},
                dict(sid=True),
                dict(cap=True),
                dict(sid=True, cap=True, concat=True),
                dict(sid=True, cap=True),
            ],
        ),
        ("B", [{}, dict(fb=1), dict(fb=2), dict(gate=True), dict(gate=True, fb=2)]),
        (
            "C",
            [
                dict(kind="dcn"),
                {},
                dict(kind="dense"),
                dict(kind="moe"),
                dict(kind="domain"),
            ],
        ),
        (
            "D",
            [{}]
            + [
                dict(loss=l)
                for l in ["focal", "pair", "list", "focal_pair", "focal_list"]
            ],
        ),
    ]:
        rows = []
        for j, variant in enumerate(variants):
            row = execute(stage + str(j), base | variant, 42)
            rows.append(row)
        if stage == "C":
            for name, width, depth in [
                ("Small", 64, 2),
                ("Base", 128, 2),
                ("Large", 128, 4),
                ("XL", 256, 4),
            ]:
                cfg = base | dict(kind="domain")
                if width != 128:
                    cfg["width"] = width
                if depth != 2:
                    cfg["depth"] = depth
                execute("Scale_" + name, cfg, 42, True)
            rows.insert(0, rows.pop(1))
        base = max((r for r in rows if r), key=lambda r: r["monitor"])["config"]
        print("selected", stage, base)
    execute("D6", base, 42)
    for seed in [42, 2025, 2026]:
        execute("baseline", {}, seed)
        execute("final", base, seed)
        for k in ["sid", "cap", "fb", "gate", "kind", "loss", "temperature"]:
            cfg = base.copy()
            if k == "kind":
                if cfg.get("kind") == "domain":
                    cfg["kind"] = "moe"
            else:
                cfg.pop(k, None)
            if not (cfg.get("sid") or cfg.get("cap")):
                cfg.pop("concat", None)
            execute("minus_" + k, cfg, seed, True)


def main():
    from report import summarize
    from smoke import smoke

    assert torch.cuda.device_count() == 1
    smoke("cuda")
    data = Data()
    regression(data)
    sid, cap = semantics(data, DEVICE)
    data.covered = np.concatenate(
        [part.ne(0).any(1).numpy() for part in cap.split(65536)]
    )
    resident = (
        cap.nbytes + sid.nbytes < torch.cuda.get_device_properties(0).total_memory * 0.5
    )
    table = sid.cuda(), cap.cuda() if resident else cap
    print("caption placement", table[1].device, "coverage", data.covered.mean())
    del cap, sid
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=HERE, text=True
    ).strip()
    results = {}
    errors = []

    def execute(name, cfg, seed, optional=False):
        label = f"{name}_{seed}"
        print("experiment", label, cfg)
        try:
            r = run(data, table, cfg, seed, revision)
        except Exception as exc:
            if not optional and not (
                isinstance(exc, FloatingPointError)
                and cfg
                and name[0] in "ABCD"
                and name != "D6"
            ):
                raise
            errors.append(label)
            with (REPORT / "phase3_failures.md").open("a") as f:
                print(label, traceback.format_exc(), file=f)
            return
        results[label] = r
        write(REPORT / "phase3_results.json", results)
        return r

    schedule(execute)
    summarize(results, REPORT)
    if errors:
        raise RuntimeError(f"partial completion: {errors}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        with (REPORT / "phase3_failures.md").open("a") as f:
            print(traceback.format_exc(), file=f)
        raise

from common import *
import hashlib, time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from phase0.eval_protocol import evaluate_track_a
from phase2_2.engine_utils import load_model_v100, score_candidates_shared_kv
from prepare_priors import mapping, prepare, prior
from prompts import prompt, feedback
from scoring import score, tokens, independent, forward
from select_best import metrics, best, adjust, bootstrap
from summarize import summary, slices


def signature(files):
    h = hashlib.sha256()
    h.update(os.environ["REV"].encode())
    for f in files:
        h.update(str(f).encode())
        with f.open("rb") as src:
            for buf in iter(lambda: src.read(2**20), b""):
                h.update(buf)
    return h.hexdigest()


class Split:
    def __init__(self, m, d, part):
        self.m = m
        self.d = d
        self.key = k = d + "_" + part
        self.n = n = CFG["sizes"][k]
        root = D / "processed/track_a"
        q = pd.read_parquet(root / f"{k}_queries.parquet")
        c = pd.read_parquet(root / f"{k}_top50.parquet")
        assert len(q) == n and len(c) == 50 * n and q.sample_id.is_unique
        for name in ("sample_id", "uid"):
            assert np.array_equal(c[name].values, np.repeat(q[name].values, 50))
        self.q = q
        self.pids = c.pid.values.reshape(n, 50)
        self.y = c.label.values.astype(int).reshape(n, 50)
        assert (self.y.sum(1) == 1).all() and np.array_equal(
            self.pids[self.y == 1], q.pos_pid.values
        )
        self.freq, self.lp = prior(m, d, self.pids)
        self.raw = [None] * n
        if part == "test":
            path = D / f"raw/benchmark_data/{d}/{d}_test.parquet"
            tab = pq.read_table(path, columns=["metadata", "messages"])
            assert np.array_equal(
                [int(json.loads(x)["uid"]) for x in tab["metadata"].to_pylist()],
                q.uid.values,
            )
            self.raw = tab["messages"].to_pylist()
        if k == "video_val":
            for _, r in q.iterrows():
                feedback(r)
        src = B / f"outputs/cache/b5_standard_lora/track_a_{k}_rank0.jsonl"
        rec = [json.loads(x) for x in src.open()]
        assert len(rec) == n and sorted(x["q_idx"] for x in rec) == list(range(n))
        self.base = np.array(
            [x["scores"] for x in sorted(rec, key=lambda x: x["q_idx"])]
        )
        assert self.base.shape == (n, 50) and np.isfinite(self.base).all()
        expected = read(B / "outputs/b5_standard_lora_track_a.json")["track_a"][k][
            "overall"
        ]
        for ref, actual in [
            (expected, metrics(self.y, self.base)),
            (
                evaluate_track_a(c.iloc[:500], self.base[:10].flatten())["overall"],
                metrics(self.y[:10], self.base[:10]),
            ),
        ]:
            for key in actual:
                assert abs(ref[key] - actual[key]) < 1e-6, (k, key, actual, ref)
        print("verified", k, n)

    def run(self, p, limit=None):
        n = limit or self.n
        root = R / "cache" / version / self.key / f"P{p}"
        root.mkdir(parents=True, exist_ok=True)
        parts = []
        for start in range(0, n, CFG["checkpoint"]):
            end = min(start + CFG["checkpoint"], n)
            f = root / f"{start}-{end}.npz"
            if not f.exists():
                rows = []
                for i in range(start, end):
                    t = time.perf_counter()
                    ids, cut = prompt(
                        self.d, p, self.q.iloc[i], self.m, tok, self.raw[i]
                    )
                    paths = tokens(self.m, self.pids[i], meta)
                    ll, tr, chunk = score(model, ids, paths)
                    elapsed = (time.perf_counter() - t) * 1000
                    if limit and i == 0:
                        ref = score_candidates_shared_kv(
                            model, ids, paths, "cuda:0", cand_chunk_size=10
                        )
                        np.testing.assert_allclose(ll, ref, atol=0.05, rtol=0.002)
                        for j in [0, 24, 49]:
                            np.testing.assert_allclose(
                                ll[j],
                                independent(model, ids, paths[j]),
                                atol=0.15,
                                rtol=0.005,
                            )
                    rows.append(
                        np.r_[
                            ll,
                            tr,
                            elapsed,
                            int(cut),
                            torch.cuda.max_memory_allocated() / 2**20,
                            chunk,
                        ]
                    )
                tmp = f.with_suffix(".tmp")
                with tmp.open("wb") as stream:
                    np.savez(stream, rows=rows, pid=self.pids[start:end])
                tmp.replace(f)
                print(self.key, p, end, n)
            with np.load(f) as z:
                assert np.array_equal(z["pid"], self.pids[start:end])
                part = z["rows"]
                assert part.shape == (end - start, 104) and np.isfinite(part).all()
                parts.append(part)
        a = np.concatenate(parts)
        if p == 0:
            delta = abs(a[:, :50] - self.base[:n])
            agree = (a[:, :50].argmax(1) == self.base[:n].argmax(1)).mean()
            print("replay", self.key, delta.max(), agree)
            i, j = np.unravel_index(delta.argmax(), delta.shape)
            report = dict(
                revision=os.environ["REV"],
                signature=version,
                requests=n,
                max_delta=float(delta[i, j]),
                worst_query=int(i),
                worst_candidate=int(j),
                worst_pid=int(self.pids[i, j]),
                top1_agreement=float(agree),
                percentiles=dict(
                    zip(
                        ["p50", "p95", "p99", "p999"],
                        np.percentile(delta, [50, 95, 99, 99.9]).tolist(),
                    )
                ),
                over_limit=int((delta >= 0.2).sum()),
                over_limit_queries=np.flatnonzero(delta.max(axis=1) >= 0.2).tolist(),
                top1_changed=np.flatnonzero(
                    a[:, :50].argmax(1) != self.base[:n].argmax(1)
                ).tolist(),
                chunks={str(k): int((a[:, 103] == k).sum()) for k in CFG["chunks"]},
            )
            write(O / f"replay_{self.key}_{n}.json", report)
            if not (delta.max() < 0.2 and agree >= 0.97):
                raise RuntimeError(
                    f"Replay mismatch: {self.key}, query={i}, candidate={j}, max={delta.max()}, agree={agree}"
                )
        ms = a[:, 100]
        perf = dict(
            mean_ms=ms.mean(),
            p50_ms=np.median(ms),
            p99_ms=np.percentile(ms, 99),
            qps=1000 / ms.mean(),
            truncated=a[:, 101].mean(),
            peak_mb=a[:, 102].max(),
        )
        return (self.base[:n] if p == 0 else a[:, :50], a[:, 50:100]), perf


def diagnose(data):
    from importlib import import_module

    ref = import_module("phase2_2.03_eval_track_a_ddp")
    cfg = BASE["track_a"]
    reports = []
    for i in (2486, 6727, 7043, 3044, 3565, 2530):
        row = data.q.iloc[i]
        ids, _ = prompt("video", 0, row, data.m, tok)
        text = ref.build_native_video_prompt(
            data.m, list(row.hist_primary), max_hist=cfg["val_video_max_hist"]
        )
        assert ids == ref.truncate_prompt_ids_keep_tail(
            tok.encode(text, add_special_tokens=False), cfg["max_prompt_tokens"]
        )
        paths = tokens(data.m, data.pids[i], meta)
        assert paths == [
            tuple(ref.sid_tuple_to_5toks(data.m.get_tuple(int(pid)), meta))
            for pid in data.pids[i]
        ]
        baseline = score_candidates_shared_kv(
            model, ids, paths, "cuda:0", cand_chunk_size=cfg["cand_chunk_size"]
        )
        unique = list(dict.fromkeys(paths))
        old, _ = forward(model, ids, unique, 10)
        old = old[[unique.index(path) for path in paths]]
        new, _, chunk = score(model, ids, paths)
        report = dict(
            query=i,
            unique=len(unique),
            chunk=chunk,
            old_max=float(abs(old - data.base[i]).max()),
            new_max=float(abs(new - data.base[i]).max()),
            reference_delta=float(abs(new - baseline).max()),
            top1_same=bool(new.argmax() == data.base[i].argmax()),
        )
        print("diagnostic", report)
        reports.append(report)
        write(O / "diagnostics.json", dict(revision=os.environ["REV"], samples=reports))
        np.testing.assert_allclose(new, baseline, atol=1e-5, rtol=0)
        if report["new_max"] >= 0.2 or not report["top1_same"]:
            raise RuntimeError(report)


def experiment(m):
    rows = []
    grid = []
    selected = {}
    eff = {}
    cuts = {}
    ci = {}
    results = {}
    for d in CFG["prompts"]:
        status("replay_" + d)
        split = Split(m, d, "val")
        if d == "video":
            diagnose(split)
        split.run(0, 128)
        split.run(0)
        del split
    for d, ps in CFG["prompts"].items():
        candidates = []
        data = Split(m, d, "val")
        for p in ps:
            status(f"{d}_val_P{p}")
            pair, perf = data.run(p)
            eff[f"{d}_val_P{p}"] = perf
            for s in range(1 if p >= 4 else 4):
                options = []
                for alpha in CFG["alphas"] if s % 2 else [0]:
                    x = adjust(pair[s // 2], data.lp, alpha)
                    row = dict(
                        domain=d,
                        p=p,
                        s=s,
                        alpha=alpha,
                        mean_ms=perf["mean_ms"],
                        **metrics(data.y, x),
                    )
                    options.append(row)
                    candidates.append(row)
                    if s % 2:
                        grid.append(row)
                rows.append(best(options) if p < 4 else options[0])
        chosen = selected[d] = best(candidates)
        for idx, row in enumerate(rows):
            if (row["domain"], row["p"], row["s"]) == (d, chosen["p"], chosen["s"]):
                rows[idx] = chosen
        pair, _ = data.run(chosen["p"])
        x = adjust(pair[chosen["s"] // 2], data.lp, chosen["alpha"])
        cuts[data.key] = slices(data, x)
        del data
    pd.DataFrame(rows).to_csv(O / "validation_ablation.csv", index=False)
    pd.DataFrame(grid).to_csv(O / "prior_alpha_search.csv", index=False)
    write(O / "selected_config.json", selected)
    for d, r in read(O / "selected_config.json").items():
        status(d + "_test")
        data = Split(m, d, "test")
        if r["p"] == 0 and r["s"] < 2:
            raw = data.base
            eff[data.key] = dict(
                source="Phase2_2 cache",
                **read(B / "outputs/b5_standard_lora_track_a.json")["track_a"][
                    data.key
                ]["latency_rank0"],
            )
        else:
            pair, eff[data.key] = data.run(r["p"])
            raw = pair[r["s"] // 2]
        x = adjust(raw, data.lp, r["alpha"])
        cuts[data.key] = slices(data, x)
        ci[d] = bootstrap(
            data.q.uid.values, data.y, x, data.base, CFG["bootstrap"], CFG["seed"]
        )
        from select_best import perquery

        delta = perquery(data.y, x)[:, 0] - perquery(data.y, data.base)[:, 0]
        failures = [
            dict(sample_id=str(data.q.sample_id.iloc[i]), delta_gauc=float(delta[i]))
            for i in np.argsort(delta)[:5]
            if delta[i] < 0
        ]
        results[d] = dict(
            failures=failures,
            selected=r,
            baseline=metrics(data.y, data.base),
            test=metrics(data.y, x),
        )
        write(O / f"{d}_test_results.json", results[d])
        del data
    summary(results, eff, cuts, ci, rows, version)


if __name__ == "__main__":
    m = mapping()
    prepare(m)
    if "--cpu" in sys.argv:
        for d in CFG["prompts"]:
            Split(m, d, "val")
        sys.exit(0)
    O.mkdir(parents=True, exist_ok=True)
    status("model")
    files = [
        HERE / "config.yaml",
        HERE.parent / "phase2_2/config.yaml",
        B / "outputs/token_meta.json",
        D / "processed/splits/active_pid2sid.parquet",
    ]
    for folder in [Path(BASE["model_path"]), LORA, D / "processed/track_a"]:
        files.extend(sorted(f for f in folder.iterdir() if f.is_file()))
    for d in CFG["prompts"]:
        files.append(D / f"raw/benchmark_data/{d}/{d}_test.parquet")
    version = signature(files)
    meta = read(B / "outputs/token_meta.json")
    torch.manual_seed(42)
    model, tok = load_model_v100(BASE["model_path"], str(LORA))
    model.requires_grad_(False)
    experiment(m)

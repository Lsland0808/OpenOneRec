import json, random, re
import torch, numpy as np, pyarrow.parquet as pq
from common import ROOT, DATA, P, OUT, CKROOT, DEVICE, clock, restore, write
from .dataset import inputs, tokens
from .sid_mapping import OFFSET, encode
from .trainer import generate, resources, make_model
import utils_by_pid as official
from eval_protocol import evaluate_track_a, evaluate_track_b_label_pred

RAW = DATA / "raw/benchmark_data"
SID = re.compile(r"<s_a_(\d+)><s_b_(\d+)><s_c_(\d+)>")


def performance(times, n):
    return dict(
        qps=n / sum(times),
        batch_ms_p50=float(np.median(times) * 1000),
        batch_ms_p99=float(np.percentile(times, 99) * 1000),
    )


def query(domain):
    q = pq.read_table(
        P / f"track_a/{domain}_test_queries.parquet",
        columns=["sample_id", "uid", "hist_primary", "hist_aux"],
    )
    return q, list(
        zip(
            [domain] * len(q),
            *[q[k].to_numpy() for k in ("uid", "hist_primary", "hist_aux")],
        )
    )


@torch.inference_mode()
def rank(model, domain, mapping, mixed, limit):
    q, rows = query(domain)
    df = pq.read_table(P / f"track_a/{domain}_test_top50.parquet").to_pandas()
    assert len(df) == 50 * len(q)
    assert np.array_equal(
        df.sample_id.to_numpy(), np.repeat(q["sample_id"].to_numpy(), 50)
    )
    rows = rows[:limit]
    df = df.iloc[: len(rows) * 50]
    cand = df.pid.to_numpy().reshape(-1, 50)
    scores, times = [], []
    for i in range(0, len(rows), 16):
        t = clock()
        x = inputs(rows[i : i + 16], mapping, mixed)
        y = torch.as_tensor(tokens(mapping, cand[i : i + 16]), device=DEVICE)
        scores.append(model.score(x, y).cpu().numpy())
        times.append(clock() - t)
    scores = np.concatenate(scores).ravel()
    assert np.isfinite(scores).all()
    result = evaluate_track_a(df, scores)
    if domain == "video":
        vocab = torch.load(
            ROOT.parent / "Phase1_1/outputs/unified_vocab.pt",
            map_location="cpu",
            weights_only=False,
        )["idx2pid"]
        known = np.zeros(len(mapping), dtype=bool)
        known[np.asarray(vocab[2:], dtype=np.int64)] = True
        mask = np.repeat(known[df.loc[df.label == 1, "pid"].to_numpy()], 50)
        for name, m in [("in_vocab", mask), ("oov", ~mask)]:
            if m.any():
                result[name] = evaluate_track_a(df[m], scores[m])["overall"]
    result["efficiency"] = dict(batch=16, **performance(times, len(rows)))
    return result


def retrieve(model, domain, mapping, trie, mixed, by_pid, limit):
    q, rows = query(domain)
    idx = pq.read_table(P / f"track_b/{domain}_test_full_index.parquet")
    assert q["sample_id"].equals(idx["sample_id"]) and q["uid"].equals(idx["uid"])
    meta = pq.read_table(RAW / f"{domain}/{domain}_test.parquet", columns=["metadata"])[
        0
    ]
    assert len(meta) == len(q)
    rows = rows[:limit]
    pred, times = [], []
    for i in range(0, len(rows), 32):
        t = clock()
        pred.append(generate(model, rows[i : i + 32], mapping, trie, mixed))
        times.append(clock() - t)
    pred = np.concatenate(pred)
    assert np.array_equal(
        trie.codes.cpu().numpy()[np.searchsorted(trie.codes.cpu().numpy(), pred)], pred
    )
    totals = {"sid": {}, "pid": {}}
    unmapped = 0
    random.seed(42)
    for i, codes in enumerate(pred.tolist()):
        m = json.loads(meta[i].as_py())
        assert int(m["uid"]) == q["uid"][i].as_py()
        truth = set(int(x) for x in m["answer_pid"])
        assert truth == set(idx["answer_pid"][i].as_py())
        sid_truth = {
            official.encode_sid(*map(int, s)) for s in SID.findall(m["answer"])
        }
        assert sid_truth and truth
        pids = [
            official.apply_sid_to_pid_strategy(
                by_pid.get(x, []), "most_popular_after_downsampling"
            )
            for x in codes
        ]
        unmapped += sum(x not in by_pid for x in codes)
        for name, answers, gt in [("sid", codes, sid_truth), ("pid", pids, truth)]:
            for k in (1, 10, 32):
                hits = len((set(answers[:k]) - ({0} if name == "pid" else set())) & gt)
                for key, v in [
                    (f"pass@{k}", int(hits > 0)),
                    (f"recall@{k}", hits / len(gt)),
                ]:
                    totals[name][key] = totals[name].get(key, 0.0) + v
    return dict(
        samples=len(rows),
        unmapped_rate=unmapped / pred.size,
        efficiency=dict(batch=32, **performance(times, len(rows))),
        **{
            name: {k: v / len(rows) for k, v in metrics.items()}
            for name, metrics in totals.items()
        },
    )


@torch.inference_mode()
def label(model, mapping, mixed, limit):
    idx = pq.read_table(P / "track_b/label_pred_test_index.parquet").to_pydict()
    raw = pq.ParquetFile(RAW / "label_pred/label_pred_test.parquet")
    assert raw.metadata.num_rows == len(idx["label"])
    scores = []
    for chunk in raw.iter_batches(
        256, columns=["hist_longview", "metadata", "messages"]
    ):
        rows, y = [], []
        for r in chunk.to_pylist():
            i = len(scores) + len(rows)
            m = json.loads(r["metadata"])
            hist = r["hist_longview"] or []
            cand = SID.findall(idx["cand_sid"][i])
            assert len(cand) == 1 and cand[0] == SID.findall(r["messages"][-220:])[-1]
            assert (
                int(m["uid"]) == idx["uid"][i]
                and len(hist) == idx["hist_longview_len"][i]
            )
            assert (m["answer"] == "是") == idx["label"][i]
            rows.append(("video", int(m["uid"]), hist, []))
            y.append(list(map(int, cand[0])))
        x = inputs(rows, mapping, mixed)
        scores.extend(
            model.score(
                x, torch.as_tensor(np.array(y) + OFFSET, device=DEVICE)[:, None, :]
            )
            .flatten()
            .tolist()
        )
        if limit and len(scores) >= limit:
            break
    return evaluate_track_b_label_pred(
        np.array(idx["label"][: len(scores)]), np.array(scores)
    )


def evaluate(mode, smoke):
    cfg, mapping, trie = resources(mode)
    model = make_model().eval()
    restore(CKROOT / ("smoke/test.pt" if smoke else mode + "/best.pt"), model)
    mixed = mode == "mixed"
    limit = 128 if smoke else None
    by_pid = official.load_pid_mapping(str(RAW / "sid2pid.json"))
    results = {}
    for domain in cfg["domains"]:
        for name, func, args in [
            ("a", rank, (mixed,)),
            ("b", retrieve, (trie, mixed, by_pid)),
        ]:
            path = OUT / f"{mode}_{domain}_{name}.json"
            key = domain + "_" + name
            if smoke or not path.exists():
                results[key] = func(model, domain, mapping, *args, limit)
                print(key, results[key])
                if not smoke:
                    write(path, results[key])
            else:
                results[key] = json.loads(path.read_text())
    if "video" in cfg["domains"]:
        results["label_pred"] = label(model, mapping, mixed, limit)
        print("label_pred", results["label_pred"])
    write(OUT / ("smoke_eval.json" if smoke else mode + ".json"), results)

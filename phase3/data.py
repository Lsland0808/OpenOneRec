from pathlib import Path
import sys, json, hashlib, subprocess, shutil, os
import warnings
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / p) for p in ("phase1_2", "phase1_3", "phase0")]
from dataset_din import QueryBatchCollator, len_to_bucket

ROOT = Path("/root/lixuanlin/project2/Phase3")
P = {
    k: Path(v)
    for k, v in json.loads((HERE.parent / "phase1_3/config.json").read_text())[
        "paths"
    ].items()
}
BGE = "/root/lixuanlin/models/bge-m3"
FLAGS = [
    "hist_longview",
    "hist_like",
    "hist_follow",
    "hist_forward",
    "hist_not_interested",
]


def atomic(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def load(p):
    return torch.load(p, map_location="cpu", weights_only=False)


def feedback(row, n):
    f = np.zeros((2, 100), bool)
    lengths = tuple(len(row[k]) if row.get(k) is not None else 0 for k in FLAGS)
    if not any(lengths):
        return f
    # Never assume a missing event is at the beginning or end of the sequence.
    if any(size != n for size in lengths):
        warnings.warn(
            f"Masking unaligned video feedback: uid={row.get('uid')}, "
            f"history={n}, feedback={lengths}", RuntimeWarning
        )
        return f
    a = np.asarray([row[k][-100:] for k in FLAGS], bool)
    f[0, -n:] = a[:4].any(0) & ~a[4]
    f[1, -n:] = a[4]
    return f


def pack(rows, domain, lookup, train=False):
    n = len(rows)
    pri = np.zeros((n, 100), np.int64)
    aux = np.zeros((n, 50), np.int64)
    lengths = np.zeros((n, 2), np.int64)
    flags = np.zeros((n, 2, 100), bool)
    targets = []
    for i, r in enumerate(rows):
        h = r["hist_ad" if domain else "hist_pid"] if train else r["hist_primary"]
        a = (r["hist_longview"] if train else r["hist_aux"]) if domain else []
        if h is None:
            h = []
        if a is None:
            a = []
        lengths[i] = len(h), len(a)
        if not domain and any(k in r for k in FLAGS):
            flags[i] = feedback(r, len(h))
        h = h[-50 if domain else -100 :]
        if len(h):
            pri[i, -len(h) :] = [lookup(int(p)) for p in h]
        if len(a):
            aux[i, -len(a) :] = [lookup(int(p)) for p in a[-50:]]
        if train:
            targets.append([lookup(int(p)) for p in r["target_pid"]])
    x = dict(
        h=pri,
        a=aux,
        d=np.full(n, domain, np.int64),
        b=np.vectorize(len_to_bucket)(lengths),
        l=np.log1p(lengths).astype("f"),
        f=flags,
    )
    return {k: torch.from_numpy(v) for k, v in x.items()}, targets


def track_a(name, lookup):
    path = P["track_a_dir"]
    q = pd.read_parquet(path / f"{name}_queries.parquet")
    c = pd.read_parquet(path / f"{name}_top50.parquet")
    assert q.sample_id.is_unique and len(c) == 50 * len(q)
    order = pd.Index(q.sample_id).get_indexer(c.sample_id)
    assert (order >= 0).all() and (np.bincount(order) == 50).all()
    c = c.iloc[order.argsort(kind="stable")]
    y = c.label.to_numpy().reshape(-1, 50).astype(int)
    assert np.array_equal(
        c.uid.to_numpy().reshape(-1, 50),
        np.broadcast_to(q.uid.to_numpy()[:, None], y.shape),
    )
    assert (y.sum(1) == 1).all() and np.array_equal(
        c.pid.to_numpy()[y.ravel() == 1], q.pos_pid.to_numpy()
    )
    x, _ = pack(q.to_dict("records"), int(name.startswith("ad")), lookup)
    x["c"] = torch.tensor([lookup(int(p)) for p in c.pid], dtype=torch.long).view(
        -1, 50
    )
    return dict(
        x=x,
        y=y,
        source=c.neg_source.to_numpy().reshape(-1, 50),
        bucket=q.ad_hist_bucket.to_numpy(),
        cal=(pd.util.hash_pandas_object(q.uid, index=False).to_numpy() % 5 == 0),
    )


def track_b(mapping, lookup, vocab):
    idx = pd.read_parquet(P["track_b_dir"] / "label_pred_test_index.parquet").set_index(
        "sample_id"
    )
    import re

    def parse(value):
        return tuple(map(int, re.findall(r"<s_[abc]_([0-9]+)>", str(value))))

    wanted = {parse(v) for v in idx.cand_sid}
    reverse = {}
    for batch in pq.ParquetFile(
        P["splits_dir"] / "active_pid2sid.parquet"
    ).iter_batches(100000, columns=["pid", "s_a", "s_b", "s_c"]):
        for pid, a, b, c in zip(*(col.to_pylist() for col in batch.columns)):
            key = (a, b, c)
            if key in wanted and (
                key not in reverse
                or (
                    mapping.get(reverse[key], vocab) >= vocab
                    and mapping.get(pid, vocab) < vocab
                )
            ):
                reverse[key] = pid
    pieces = []
    cand = []
    labels = []
    for batch in pq.ParquetFile(
        P["raw_dir"] / "benchmark_data/label_pred/label_pred_test.parquet"
    ).iter_batches(4096, columns=["hist_longview", "metadata"]):
        rows = []
        for r in batch.to_pylist():
            m = json.loads(r["metadata"])
            t = idx.loc[f"label_pred_{len(cand)}"]
            assert (
                int(m["uid"]) == t.uid
                and int(m.get("answer") == "是") == t.label
                and len(r["hist_longview"] or []) == t.hist_longview_len
            )
            rows.append(dict(hist_primary=r["hist_longview"] or []))
            pid = reverse.get(parse(t.cand_sid))
            cand.append(lookup(pid) if pid is not None else 1)
            labels.append(t.label)
        pieces.append(pack(rows, 0, lookup)[0])
    assert len(cand) == len(idx)
    x = {k: torch.cat([part[k] for part in pieces]) for k in pieces[0]}
    x["c"] = torch.tensor(cand).view(-1, 1)
    return x, np.array(labels)


class Data:
    def __init__(self):
        pids = load(P["vocab_path"])["idx2pid"]
        self.n = len(pids)
        mapping = {int(p): i for i, p in enumerate(pids) if i >= 2}
        assert len(mapping) == self.n - 2

        def lookup(pid):
            return mapping.setdefault(pid, len(mapping) + 2)

        self.stats = load(P["stats_path"])
        self.ev = {}
        self.targets = []
        xs = []
        for d, domain in enumerate(["video", "ad"]):
            pf = pq.ParquetFile(P["splits_dir"] / f"{domain}_train.parquet")
            print("loading training split", domain)
            for batch in pf.iter_batches(4096):
                rows = [r for r in batch.to_pylist() if r["target_pid"]]
                if rows:
                    x, t = pack(rows, d, lookup, True)
                    xs.append(x)
                    self.targets.extend(t)
            for split in ["val", "test"]:
                name = domain + "_" + split
                print("loading",name)
                self.ev[name] = track_a(name, lookup)
        self.train = {k: torch.cat([x[k] for x in xs]) for k in xs[0]}
        print("loading Track B")
        self.lp = track_b(mapping, lookup, self.n)
        self.mapping = mapping
        self.ids = np.array(list(mapping.keys()), dtype=np.int64)
        self.fingerprint = hashlib.sha256(self.ids.tobytes()).hexdigest()[:16]
        print("vocab, active, train", self.n, len(mapping), len(self.targets))

    def batches(self, seed):
        sampler = QueryBatchCollator(self.stats, seed=seed)
        rng = sampler.rng
        for start in self.groups(rng):
            x = {k: v[start] for k, v in self.train.items()}
            pos = [self.targets[i][0] for i in start]
            domains = x["d"].tolist()
            pools = [[p for p, d in zip(pos, domains) if d == j] for j in range(2)]
            cand = []
            for i, d, p in zip(start, domains, pos):
                forbidden = set(self.targets[i])
                pool = pools[d]
                ib = [
                    pool[j]
                    for j in rng.integers(len(pool), size=10)
                    if pool[j] not in forbidden
                ][:3]
                neg = ib
                for popular, count in [(True, 5), (False, 15 - len(ib) - 5)]:
                    left = count
                    while left:
                        raw = sampler._sample_from_domain(
                            d, left if popular else 0, 0 if popular else left
                        )
                        good = [v for v in raw if v not in forbidden]
                        neg.extend(good)
                        left -= len(good)
                cand.append([p] + neg)
            x["c"] = torch.tensor(cand)
            x["f"] &= torch.from_numpy(rng.random(len(start)) >= 0.5)[:, None, None]
            yield x

    def groups(self, rng):
        order = rng.permutation(len(self.targets))
        for i in range(0, len(order), 256):
            yield order[i : i + 256]


def safe_bge():
    src = Path(BGE) / "pytorch_model.bin"
    folder = ROOT / "cache" / f"bge-m3-{src.stat().st_mtime_ns}"
    folder.mkdir(exist_ok=True)
    shutil.copyfile(Path(BGE) / "config.json", folder / "config.json")
    weights = folder / "model.safetensors"
    if not weights.exists():
        subprocess.run(
            ["/root/venvs/qilin-rec/bin/python", HERE / "convert_bge.py", src, weights],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
            check=True,
        )
    return folder


@torch.no_grad()
def semantics(data, device):
    from transformers import AutoModel, AutoTokenizer

    folder = ROOT / "cache" / data.fingerprint
    folder.mkdir(parents=True, exist_ok=True)
    n = len(data.mapping) + 2
    sid = torch.zeros(n, 3, dtype=torch.long)
    cap = torch.zeros(n, 1024, dtype=torch.float16)
    model = None
    for kind, file in [("sid", "video_ad_pid2sid"), ("caption", "pid2caption")]:
        src = P["raw_dir"] / (file + ".parquet")
        for i, b in enumerate(pq.ParquetFile(src).iter_batches(65536)):
            out = folder / f"{kind}-{src.stat().st_mtime_ns}-{i}.pt"
            if not out.exists():
                ids = np.array(
                    [data.mapping.get(int(p), 0) for p in b.column("pid").to_numpy()]
                )
                keep = np.flatnonzero(ids)
                col = (
                    b.column("sid" if kind == "sid" else "dense_caption")
                    .take(keep)
                    .to_pylist()
                )
                pairs = [
                    (int(ids[j]), v)
                    for j, v in zip(keep, col)
                    if v and (kind == "sid" or v.strip())
                ]
                if pairs:
                    ix, vals = zip(*pairs)
                    if kind == "sid":
                        vec = torch.tensor(vals, dtype=torch.long) + 1
                        assert vec.shape == (len(ix), 3) and vec.min() > 0
                    else:
                        if model is None:
                            tok = AutoTokenizer.from_pretrained(
                                BGE, local_files_only=True
                            )
                            model = (
                                AutoModel.from_pretrained(
                                    safe_bge(),
                                    use_safetensors=True,
                                    local_files_only=True,
                                    torch_dtype=torch.float16,
                                )
                                .eval()
                                .to(device)
                            )
                        chunks = []
                        for j in range(0, len(vals), 128):
                            tokens = tok(
                                list(vals[j : j + 128]),
                                padding=True,
                                truncation=True,
                                max_length=128,
                                return_tensors="pt",
                            ).to(device)
                            z = model(**tokens).last_hidden_state[:, 0].float()
                            chunks.append(torch.nn.functional.normalize(z).half().cpu())
                        vec = torch.cat(chunks)
                        assert torch.isfinite(vec).all()
                    atomic(out, (torch.tensor(ix), vec))
                else:
                    atomic(out, None)
            part = load(out)
            if part is not None:
                ix, vec = part
                (sid if kind == "sid" else cap)[ix] = vec
            if i % 10 == 0:
                print("cache", kind, i)
    assert sid.any() and cap.any()
    return sid, cap

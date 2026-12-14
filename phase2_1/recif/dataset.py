import numpy as np, pyarrow.parquet as pq, murmurhash, torch
from common import P, DEVICE
from .sid_mapping import K, OFFSET


class Prefixes:
    def __init__(self, domain):
        self.domain = domain
        t = pq.read_table(
            P / f"splits/{domain}_train.parquet",
            columns=[
                "uid",
                "hist_pid" if domain == "video" else "hist_ad",
                "target_pid",
                "hist_longview",
            ],
        )
        self.uid = t[0].to_numpy()
        self.h, self.targets, self.aux = [t[i].to_numpy() for i in (1, 2, 3)]
        self.ends = np.cumsum(
            [max(0, len(h) - 1) + len(y) for h, y in zip(self.h, self.targets)]
        )
        print(domain, "sequences", len(t), "prefixes+targets", self.ends[-1])

    def __getitem__(self, i):
        j = int(self.ends.searchsorted(i, side="right"))
        pos = i - (self.ends[j - 1] if j else 0)
        h = self.h[j]
        if pos < len(h) - 1:
            return (self.domain, self.uid[j], h[: pos + 1], []), h[pos + 1]
        return (self.domain, self.uid[j], h, self.aux[j]), self.targets[j][
            pos - max(0, len(h) - 1)
        ]


def inputs(rows, mapping, mixed):
    seq = []
    for domain, uid, h, aux in rows:
        ids = np.asarray(h[-19:], dtype=np.int64)
        chunks = []
        if mixed:
            ids = np.asarray(h[-(80 if domain == "video" else 30) :], dtype=np.int64)
            chunks.append([3 * K + 2000 + int(domain == "ad")])
            if domain == "ad":
                chunks.extend(
                    [
                        tokens(mapping, np.asarray(aux[-30:], dtype=np.int64)).ravel(),
                        [3 * K + 2002],
                    ]
                )
        chunks.extend(
            [tokens(mapping, ids).ravel(), [3 * K + murmurhash.hash(str(uid)) % 2000]]
        )
        seq.append(np.concatenate(chunks))
    x = np.full((len(seq), max(map(len, seq))), 3 * K + 2009, dtype=np.int64)
    for i, s in enumerate(seq):
        x[i, -len(s) :] = s
    return torch.as_tensor(x, device=DEVICE)


def tokens(mapping, ids):
    s = mapping[ids]
    if s.size and (s.min() < 0 or np.min(ids) < 0):
        raise ValueError("unmapped PID")
    return s + OFFSET

"""Build both arms from the same train-only request and PID pool."""

import random
from collections import defaultdict
import pyarrow.parquet as pq


def negatives(row, sid, pool, near, rng):
    blocked = set()
    for k in (
        "target_pid",
        "hist_like",
        "hist_longview",
        "hist_follow",
        "hist_forward",
        "hist_ad",
    ):
        blocked.update(sid(int(p)) for p in row.get(k) or [])
    blocked.add(None)

    def draw(src, n):
        got = []
        for _ in range(256):
            if not src or len(got) >= n:
                break
            pid = rng.choice(src)
            code = sid(pid)
            if code not in blocked:
                blocked.add(code)
                got.append(pid)
        return got

    feedback = [
        int(p)
        for p in (row.get("hist_not_interested") or [])
        if sid(int(p)) not in blocked
    ]
    explicit = rng.choice(feedback) if feedback and rng.random() < 0.25 else None
    ordinary = draw(pool, 1)
    close = draw(near, 8)
    hard = close + draw(pool, 16 - len(close))
    if not ordinary or len(hard) != 16:
        return
    return ordinary[0], hard, len(close), explicit


def build(d, root, m, limit=20000):
    rng = random.Random(42)
    table = pq.read_table(root / "processed/splits" / f"{d}_train.parquet")
    targets = table["target_pid"].to_pylist()
    pool = sorted({int(p) for items in targets for p in items})
    by_prefix = defaultdict(list)
    for pid in pool:
        code = m.get_tuple(pid)
        if code:
            by_prefix[code[0]].append(pid)
    indices = list(range(len(targets)))
    rng.shuffle(indices)
    rows = []
    for i in indices:
        if not targets[i]:
            continue
        pos = int(rng.choice(targets[i]))
        code = m.get_tuple(pos)
        if not code:
            continue
        row = table.slice(i, 1).to_pylist()[0]
        neg = negatives(row, m.get_tuple, pool, by_prefix[code[0]], rng)
        if not neg:
            continue
        normal, hard, n, explicit = neg
        rows.append(
            dict(
                domain=d,
                index=i,
                uid=int(row["uid"]),
                positive=pos,
                normal=normal,
                hard=hard,
                near=n,
                explicit=explicit,
                primary=row["hist_pid" if d == "video" else "hist_ad"],
                aux=row["hist_longview"] if d == "ad" else [],
            )
        )
        if len(rows) == limit:
            break
    if not rows:
        raise ValueError(d)
    print(d, len(rows), "explicit", sum(r["explicit"] is not None for r in rows))
    return rows


def dataset(root, m):
    rows = build("ad", root, m) + build("video", root, m)
    random.Random(42).shuffle(rows)
    return rows

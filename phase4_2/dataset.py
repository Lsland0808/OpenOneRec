import random
from settings import DOMAINS


def batches(samples, mode, seed):
    ids = {d: [] for d in DOMAINS[mode]}
    for i, row in enumerate(samples):
        if row[0] in ids:
            ids[row[0]].append(i)
    for d, v in ids.items():
        random.Random(f"{seed}-{d}").shuffle(v)
    assert len(set(map(len, ids.values()))) == 1
    step = 64 // len(ids)
    return [
        {d: v[i : i + step] for d, v in ids.items()}
        for i in range(0, len(next(iter(ids.values()))), step)
    ]

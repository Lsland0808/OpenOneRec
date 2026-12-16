from common import *
import numpy as np
import pyarrow.parquet as pq
from phase2_2.engine_utils import FastPid2Sid


def mapping():
    m = FastPid2Sid(D / "processed/splits/active_pid2sid.parquet")
    m.codes = (m.sa.astype("int64") * 8192 + m.sb) * 8192 + m.sc
    return m


def codes(m, pids):
    i = np.searchsorted(m.pids, pids)
    assert (i < m.n).all() and np.array_equal(
        m.pids[i], pids
    ), "unmapped candidate/target"
    return m.codes[i]


def prepare(m):
    A.mkdir(exist_ok=True, parents=True)
    for d in CFG["prompts"]:
        col = pq.read_table(
            D / f"processed/splits/{d}_train.parquet", columns=["target_pid"]
        ).column(0)
        targets = np.concatenate([x.flatten().to_numpy() for x in col.chunks])
        k, n = np.unique(codes(m, targets), return_counts=True)
        print(d, len(targets), len(k))
        np.savez(A / f"{d}.npz", k=k, n=n)


def prior(m, d, pids):
    with np.load(A / f"{d}.npz") as z:
        k, n = z["k"], z["n"]
    v = codes(m, pids)
    i = np.searchsorted(k, v).clip(max=len(k) - 1)
    freq = np.where(k[i] == v, n[i], 0)
    return freq, np.log(freq + 1) - np.log(n.sum() + 8192**3)


if __name__ == "__main__":
    prepare(mapping())

import numpy as np
import pyarrow.parquet as pq
from common import ASSET, DATA, P, write

K = 8192
OFFSET = np.arange(3) * K


def encode(s):
    return np.asarray(s, dtype=np.int64) @ np.array([K * K, K, 1])


def build():
    ASSET.mkdir(exist_ok=True, parents=True)
    raw = pq.read_table(DATA / "raw/video_ad_pid2sid.parquet")
    pid = raw["pid"].to_numpy()
    sid = raw["sid"].combine_chunks().flatten().to_numpy().reshape(-1, 3)
    assert pid.min() >= 0 and sid.min() >= 0 and sid.max() < K and len(pid) == len(sid)
    mapping = np.full((pid.max() + 1, 3), -1, dtype=np.int16)
    mapping[pid] = sid
    conflicts = int(np.any(mapping[pid] != sid, axis=1).sum())
    print("conflicting rows (last PID mapping wins)", conflicts)
    codes = np.unique(encode(sid))
    np.save(ASSET / "mapping.npy", mapping)
    np.save(ASSET / "codes.npy", codes)
    info = dict(
        conflicting_rows=conflicts,
        items=len(pid),
        codes=len(codes),
        collisions=len(pid) - len(codes),
    )
    for domain in ("video", "ad"):
        for split in ("val", "test"):
            ids = pq.read_table(
                P / f"track_a/{domain}_{split}_top50.parquet", columns=["pid"]
            )["pid"].to_numpy()
            assert ids.min() >= 0 and mapping[ids].min() >= 0
            info[f"{domain}_{split}_covered"] = len(ids)
    print(info)
    write(ASSET / "coverage.json", info)

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pyarrow.parquet as pq
import yaml

SID_RE = re.compile(r"<\|sid_begin\|><s_a_(\d+)><s_b_(\d+)><s_c_(\d+)><\|sid_end\|>")
THINK_SID_RE = re.compile(
    r"<think>(.*?)</think>\s*<\|sid_begin\|><s_a_(\d+)><s_b_(\d+)><s_c_(\d+)><\|sid_end\|>",
    re.DOTALL,
)

SID_BEGIN_ID = 176245
SID_END_ID = 176246
SA_OFFSET = 151669
SB_OFFSET = 159861
SC_OFFSET = 168053
CODEBOOK_SIZE = 8192


def load_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def sid_tuple_to_str(sa: int, sb: int, sc: int) -> str:
    return f"<|sid_begin|><s_a_{sa}><s_b_{sb}><s_c_{sc}><|sid_end|>"


def sid_tuple_to_token_ids(sa: int, sb: int, sc: int) -> List[int]:
    return [SID_BEGIN_ID, SA_OFFSET + int(sa), SB_OFFSET + int(sb), SC_OFFSET + int(sc), SID_END_ID]


def parse_sid_tuple(text: str) -> Optional[Tuple[int, int, int]]:
    m = SID_RE.search(text)
    if not m:
        return None
    sa, sb, sc = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if 0 <= sa < CODEBOOK_SIZE and 0 <= sb < CODEBOOK_SIZE and 0 <= sc < CODEBOOK_SIZE:
        return (sa, sb, sc)
    return None


def parse_think_and_sid(text: str) -> Tuple[Optional[str], Optional[Tuple[int, int, int]]]:
    m = THINK_SID_RE.search(text)
    if not m:
        return None, None
    think_body = m.group(1).strip()
    sa, sb, sc = int(m.group(2)), int(m.group(3)), int(m.group(4))
    if 0 <= sa < CODEBOOK_SIZE and 0 <= sb < CODEBOOK_SIZE and 0 <= sc < CODEBOOK_SIZE:
        return think_body, (sa, sb, sc)
    return think_body, None


class FastPid2Sid:
    """Compact sorted-numpy lookup for 14.5M active_pid2sid rows (~250MB RAM)."""

    def __init__(self, parquet_path: str | Path):
        tbl = pq.read_table(parquet_path, columns=["pid", "s_a", "s_b", "s_c"])
        pids = tbl["pid"].to_numpy(zero_copy_only=False).astype(np.int64)
        sa = tbl["s_a"].to_numpy(zero_copy_only=False).astype(np.int32)
        sb = tbl["s_b"].to_numpy(zero_copy_only=False).astype(np.int32)
        sc = tbl["s_c"].to_numpy(zero_copy_only=False).astype(np.int32)
        order = np.argsort(pids)
        self.pids = pids[order]
        self.sa = sa[order]
        self.sb = sb[order]
        self.sc = sc[order]
        self.n = len(self.pids)

    def get_tuple(self, pid: int) -> Optional[Tuple[int, int, int]]:
        idx = int(np.searchsorted(self.pids, pid))
        if idx < self.n and self.pids[idx] == pid:
            return (int(self.sa[idx]), int(self.sb[idx]), int(self.sc[idx]))
        return None

    def get_str(self, pid: int) -> Optional[str]:
        t = self.get_tuple(pid)
        return sid_tuple_to_str(*t) if t is not None else None

    def get_token_ids(self, pid: int) -> Optional[List[int]]:
        t = self.get_tuple(pid)
        return sid_tuple_to_token_ids(*t) if t is not None else None

    def pids_to_sid_str_concat(self, pids: List[int], max_len: int) -> str:
        if not pids:
            return ""
        # Take most recent max_len valid pids
        out = []
        for p in pids[-max_len * 2 :]:
            s = self.get_str(int(p))
            if s is not None:
                out.append(s)
        return "".join(out[-max_len:])

    def build_sid2pids(self, valid_pids: Optional[set] = None) -> Dict[Tuple[int, int, int], List[int]]:
        mapping: Dict[Tuple[int, int, int], List[int]] = defaultdict(list)
        if valid_pids is None:
            for i in range(self.n):
                mapping[(int(self.sa[i]), int(self.sb[i]), int(self.sc[i]))].append(int(self.pids[i]))
        else:
            for p in valid_pids:
                t = self.get_tuple(int(p))
                if t is not None:
                    mapping[t].append(int(p))
        return mapping


def build_or_load_sid_priors(
    splits_dir: str | Path,
    pid2sid: FastPid2Sid,
    cache_path: str | Path,
) -> Dict[str, Dict[str, float]]:
    """Compute smoothed log P_prior(sid_tuple) for video and ad from train splits only."""
    cache_path = Path(cache_path)
    if cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)

    splits_dir = Path(splits_dir)
    priors = {}
    for domain, fname in [("video", "video_train.parquet"), ("ad", "ad_train.parquet")]:
        pf = pq.ParquetFile(splits_dir / fname)
        cnt = Counter()
        total = 0
        for batch in pf.iter_batches(batch_size=20000, columns=["target_pid"]):
            for lst in batch["target_pid"].to_pylist():
                if not lst:
                    continue
                for p in lst:
                    t = pid2sid.get_tuple(int(p))
                    if t is not None:
                        cnt[f"{t[0]}_{t[1]}_{t[2]}"] += 1
                        total += 1
        # Laplace-smoothed log prob + default floor for unseen SIDs
        vocab_n = max(len(cnt), 1)
        denom = float(total + vocab_n)
        log_probs = {k: round(math.log((v + 1.0) / denom), 5) for k, v in cnt.items()}
        log_probs["__default__"] = round(math.log(1.0 / denom), 5)
        priors[domain] = log_probs
        print(f"[Prior] {domain}: {total} target occurrences, {vocab_n} unique SIDs")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(priors), encoding="utf-8")
    return priors


def get_sid_log_prior(priors_domain: Dict[str, float], sid_tuple: Optional[Tuple[int, int, int]]) -> float:
    if sid_tuple is None:
        return priors_domain["__default__"]
    key = f"{sid_tuple[0]}_{sid_tuple[1]}_{sid_tuple[2]}"
    return priors_domain.get(key, priors_domain["__default__"])

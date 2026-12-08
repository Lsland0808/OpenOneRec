import math
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset


def len_to_bucket(L: int) -> int:
    if L <= 0:
        return 0
    if L <= 5:
        return 1
    if L <= 20:
        return 2
    if L <= 50:
        return 3
    if L <= 100:
        return 4
    return 5


class QueryTrainDataset(Dataset):
    """
    Stores per-user training records for Query-Level negative sampling.
    Tier 1 information boundary: ONLY IDs, history sequences, domain_id, and sequence lengths.
    """

    def __init__(self, records: list[dict]):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        return self.records[idx]


def load_train_records(
    mode: str,
    splits_dir: Path,
    pid2idx: dict[int, int],
    max_pri_len: int = 100,
    dual_pri_len: int = 50,
    dual_aux_len: int = 50,
    use_aux: bool = False,
) -> list[dict]:
    records = []

    if mode in ("video_only", "mixed_naive", "mixed_dual_din", "ple_single_din", "ple_dual_din"):
        pf_v = pq.ParquetFile(splits_dir / "video_train.parquet")
        for batch in pf_v.iter_batches(batch_size=20000, columns=["hist_pid", "target_pid"]):
            d = batch.to_pydict()
            for h_arr, t_arr in zip(d["hist_pid"], d["target_pid"]):
                if not t_arr:
                    continue
                t_pos = pid2idx.get(int(t_arr[0]), 1)
                t_set = frozenset(pid2idx.get(int(p), 1) for p in t_arr)
                raw_h = h_arr or []
                pri_len = len(raw_h)
                h_pri = [pid2idx.get(int(p), 1) for p in raw_h[-max_pri_len:]]
                records.append(
                    {
                        "domain": 0,
                        "hist_pri": h_pri,
                        "hist_aux": [],
                        "pos": t_pos,
                        "t_set": t_set,
                        "pri_len": pri_len,
                        "aux_len": 0,
                    }
                )

    if mode in ("ad_only", "mixed_naive", "mixed_dual_din", "ple_single_din", "ple_dual_din"):
        cols = ["hist_ad", "hist_longview", "target_pid"] if use_aux else ["hist_ad", "target_pid"]
        pf_a = pq.ParquetFile(splits_dir / "ad_train.parquet")
        ad_pri_cap = dual_pri_len if use_aux else max_pri_len
        for batch in pf_a.iter_batches(batch_size=20000, columns=cols):
            d = batch.to_pydict()
            h_lv_col = d["hist_longview"] if use_aux else [None] * len(d["target_pid"])
            for h_ad, h_lv, t_arr in zip(d["hist_ad"], h_lv_col, d["target_pid"]):
                if not t_arr:
                    continue
                t_pos = pid2idx.get(int(t_arr[0]), 1)
                t_set = frozenset(pid2idx.get(int(p), 1) for p in t_arr)
                raw_ad = h_ad or []
                raw_lv = (h_lv or []) if use_aux else []
                pri_len = len(raw_ad)
                aux_len = len(raw_lv)
                h_pri = [pid2idx.get(int(p), 1) for p in raw_ad[-ad_pri_cap:]]
                h_aux = [pid2idx.get(int(p), 1) for p in raw_lv[-dual_aux_len:]] if use_aux else []
                records.append(
                    {
                        "domain": 1,
                        "hist_pri": h_pri,
                        "hist_aux": h_aux,
                        "pos": t_pos,
                        "t_set": t_set,
                        "pri_len": pri_len,
                        "aux_len": aux_len,
                    }
                )

    return records


class QueryBatchCollator:
    """
    Symmetrical negative sampling aligned with Track A v2 (exclude_history=False):
    Filters ONLY target_pid set, NEVER filters hist_primary/hist_aux.
    Composition per query: pop_neg + unif_neg + inbatch_neg = num_neg.
    """

    def __init__(
        self,
        stats: dict,
        max_pri_len: int = 100,
        dual_aux_len: int = 50,
        use_aux: bool = False,
        pop_neg: int = 5,
        unif_neg: int = 7,
        inbatch_neg: int = 3,
        seed: int = 42,
    ):
        self.v_pool = stats["video_pool_ids"].numpy()
        self.v_cdf = stats["video_pop_cdf"].numpy()
        self.a_pool = stats["ad_pool_ids"].numpy()
        self.a_cdf = stats["ad_pop_cdf"].numpy()
        self.max_pri_len = max_pri_len
        self.dual_aux_len = dual_aux_len
        self.use_aux = use_aux
        self.pop_neg = pop_neg
        self.unif_neg = unif_neg
        self.inbatch_neg = inbatch_neg
        self.num_neg = pop_neg + unif_neg + inbatch_neg
        self.rng = np.random.default_rng(seed)

    def _sample_from_domain(self, domain: int, n_pop: int, n_unif: int):
        pool = self.v_pool if domain == 0 else self.a_pool
        cdf = self.v_cdf if domain == 0 else self.a_cdf
        out = []
        if n_pop > 0:
            u = self.rng.random(n_pop)
            idx = np.searchsorted(cdf, u, side="right")
            idx = np.clip(idx, 0, len(pool) - 1)
            out.extend(pool[idx].tolist())
        if n_unif > 0:
            idx = self.rng.integers(0, len(pool), size=n_unif)
            out.extend(pool[idx].tolist())
        return out

    def __call__(self, batch: list[dict]) -> dict[str, torch.Tensor]:
        B = len(batch)
        K = 1 + self.num_neg

        hist_pri = np.zeros((B, self.max_pri_len), dtype=np.int64)
        hist_aux = np.zeros((B, self.dual_aux_len), dtype=np.int64) if self.use_aux else None
        cand_ids = np.zeros((B, K), dtype=np.int64)
        labels = np.zeros((B, K), dtype=np.float32)
        domains = np.zeros(B, dtype=np.int64)
        pri_bkt = np.zeros(B, dtype=np.int64)
        aux_bkt = np.zeros(B, dtype=np.int64)
        dense = np.zeros((B, 2), dtype=np.float32)

        dom_pos = {0: [], 1: []}
        for r in batch:
            dom_pos[r["domain"]].append(r["pos"])

        for i, r in enumerate(batch):
            dom = r["domain"]
            domains[i] = dom
            pri_bkt[i] = len_to_bucket(r["pri_len"])
            aux_bkt[i] = len_to_bucket(r["aux_len"])
            dense[i, 0] = math.log1p(r["pri_len"])
            dense[i, 1] = math.log1p(r["aux_len"])

            hp = r["hist_pri"]
            if hp:
                L = min(len(hp), self.max_pri_len)
                hist_pri[i, self.max_pri_len - L :] = hp[-L:]

            if self.use_aux:
                ha = r["hist_aux"]
                if ha:
                    La = min(len(ha), self.dual_aux_len)
                    hist_aux[i, self.dual_aux_len - La :] = ha[-La:]

            pos = r["pos"]
            t_set = r["t_set"]
            cand_ids[i, 0] = pos
            labels[i, 0] = 1.0

            negs = []
            # 1) In-batch same-domain hard negatives
            ib_pool = dom_pos[dom]
            if self.inbatch_neg > 0 and len(ib_pool) > 1:
                picks = self.rng.integers(0, len(ib_pool), size=self.inbatch_neg * 2)
                for p_i in picks:
                    cand = ib_pool[int(p_i)]
                    if cand not in t_set:
                        negs.append(cand)
                        if len(negs) >= self.inbatch_neg:
                            break

            # 2) Domain popularity + uniform random negatives
            need_pop = self.pop_neg
            need_unif = self.num_neg - len(negs) - need_pop
            if need_unif < 0:
                need_pop = self.num_neg - len(negs)
                need_unif = 0
            raw_negs = self._sample_from_domain(dom, need_pop + 2, need_unif + 2)
            for cand in raw_negs:
                if cand not in t_set:
                    negs.append(cand)
                    if len(negs) >= self.num_neg:
                        break

            # Fallback fill if rare collision occurred
            pool = self.v_pool if dom == 0 else self.a_pool
            while len(negs) < self.num_neg:
                cand = int(pool[self.rng.integers(0, len(pool))])
                if cand not in t_set:
                    negs.append(cand)

            cand_ids[i, 1:] = negs[: self.num_neg]

        out = {
            "cand_ids": torch.from_numpy(cand_ids),
            "labels": torch.from_numpy(labels),
            "hist_pri": torch.from_numpy(hist_pri),
            "domain_id": torch.from_numpy(domains),
            "pri_len_bkt": torch.from_numpy(pri_bkt),
            "aux_len_bkt": torch.from_numpy(aux_bkt),
            "dense": torch.from_numpy(dense),
        }
        if self.use_aux:
            out["hist_aux"] = torch.from_numpy(hist_aux)
        return out


def prepare_track_a_eval_cache(
    queries_path: Path,
    cand_path: Path,
    pid2idx: dict[int, int],
    domain_id: int,
    max_pri_len: int = 100,
    dual_pri_len: int = 50,
    dual_aux_len: int = 50,
    use_aux: bool = False,
) -> dict:
    """
    Packs Track A queries and Top-50 candidates into query-aligned tensors [N_q, 50]
    so scoring broadcasts query history across all 50 candidates in one forward pass.
    """
    df_q = pd.read_parquet(queries_path)
    df_c = pd.read_parquet(cand_path)

    n_q = len(df_q)
    pri_cap = dual_pri_len if (use_aux and domain_id == 1) else max_pri_len

    hist_pri = np.zeros((n_q, max_pri_len), dtype=np.int64)
    hist_aux = np.zeros((n_q, dual_aux_len), dtype=np.int64) if use_aux else None
    pri_bkt = np.zeros(n_q, dtype=np.int64)
    aux_bkt = np.zeros(n_q, dtype=np.int64)
    dense = np.zeros((n_q, 2), dtype=np.float32)

    sid_to_qidx = {}
    for i, row in enumerate(df_q.itertuples(index=False)):
        sid_to_qidx[row.sample_id] = i
        raw_pri = row.hist_primary if row.hist_primary is not None else []
        raw_aux = (row.hist_aux if row.hist_aux is not None else []) if (use_aux and domain_id == 1) else []
        p_len = len(raw_pri)
        a_len = len(raw_aux)
        pri_bkt[i] = len_to_bucket(p_len)
        aux_bkt[i] = len_to_bucket(a_len)
        dense[i, 0] = math.log1p(p_len)
        dense[i, 1] = math.log1p(a_len)

        if p_len > 0:
            hp = [pid2idx.get(int(p), 1) for p in raw_pri[-pri_cap:]]
            L = len(hp)
            hist_pri[i, max_pri_len - L :] = hp
        if use_aux and a_len > 0:
            ha = [pid2idx.get(int(p), 1) for p in raw_aux[-dual_aux_len:]]
            La = len(ha)
            hist_aux[i, dual_aux_len - La :] = ha

    # Map rows of df_c into [n_q, 50] and keep row-order mapping
    pool_size = len(df_c) // n_q
    assert len(df_c) == n_q * pool_size, f"Expected exact multiple: {len(df_c)} vs {n_q}*{pool_size}"

    cand_ids = np.zeros((n_q, pool_size), dtype=np.int64)
    row_to_flat = np.zeros(len(df_c), dtype=np.int64)
    counts = np.zeros(n_q, dtype=np.int64)

    for r_idx, (sid, pid) in enumerate(zip(df_c["sample_id"].values, df_c["pid"].values)):
        qi = sid_to_qidx[sid]
        pos = counts[qi]
        counts[qi] = pos + 1
        cand_ids[qi, pos] = pid2idx.get(int(pid), 1)
        row_to_flat[r_idx] = qi * pool_size + pos

    return {
        "df_c": df_c,
        "domain_id": domain_id,
        "n_q": n_q,
        "pool_size": pool_size,
        "hist_pri": hist_pri,
        "hist_aux": hist_aux,
        "pri_bkt": pri_bkt,
        "aux_bkt": aux_bkt,
        "dense": dense,
        "cand_ids": cand_ids,
        "row_to_flat": row_to_flat,
    }

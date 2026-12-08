import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class SeqDataset(Dataset):
    def __init__(self, sequences: list[list[int]], targets: list[int], max_len: int = 50):
        self.sequences = sequences
        self.targets = targets
        self.max_len = max_len

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq = self.sequences[idx][-self.max_len :]
        pad_len = self.max_len - len(seq)
        padded = [0] * pad_len + seq
        return torch.tensor(padded, dtype=torch.long), torch.tensor(self.targets[idx], dtype=torch.long)


class SASRec(nn.Module):
    def __init__(self, vocab_size: int, max_len: int = 50, d_model: int = 64, n_heads: int = 2, n_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.item_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.drop = nn.Dropout(dropout)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.max_len = max_len

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen = x.shape
        pos = torch.arange(seqlen, device=x.device).unsqueeze(0).expand(bsz, seqlen)
        h = self.drop(self.item_emb(x) + self.pos_emb(pos))
        pad_mask = x == 0
        causal_mask = torch.triu(torch.ones(seqlen, seqlen, device=x.device, dtype=torch.bool), diagonal=1)
        h = self.encoder(h, mask=causal_mask, src_key_padding_mask=pad_mask)
        h = self.norm(h)
        # Last token representation
        return F.normalize(h[:, -1, :], dim=-1)


def build_vocab(top_items: list[list[int]], max_vocab: int) -> tuple[dict[int, int], list[int]]:
    pid2idx = {}
    idx2pid = [0, 0]  # 0=PAD, 1=UNK
    for pid, _ in top_items[:max_vocab]:
        p = int(pid)
        if p not in pid2idx:
            pid2idx[p] = len(idx2pid)
            idx2pid.append(p)
    return pid2idx, idx2pid


def train_domain_sasrec(
    domain: str,
    train_parquet: Path,
    hist_col: str,
    pid2idx: dict[int, int],
    idx2pid: list[int],
    ckpt_dir: Path,
    device: torch.device,
    max_len: int = 50,
    max_samples: int = 150000,
    epochs: int = 3,
    batch_size: int = 512,
    lr: float = 1e-3,
):
    print(f"[{domain}] Loading training sequences from {train_parquet} ...")
    pf = pq.ParquetFile(train_parquet)
    seqs, tgts = [], []
    for batch in pf.iter_batches(batch_size=20000, columns=[hist_col, "target_pid"]):
        d = batch.to_pydict()
        for h_arr, t_arr in zip(d[hist_col], d["target_pid"]):
            if not t_arr:
                continue
            t_pid = int(t_arr[0])
            t_idx = pid2idx.get(t_pid, 0)
            if t_idx == 0:
                continue
            h_idx = [pid2idx.get(int(p), 1) for p in (h_arr or [])[-max_len:]]
            if not h_idx:
                h_idx = [1]
            seqs.append(h_idx)
            tgts.append(t_idx)
            if len(seqs) >= max_samples:
                break
        if len(seqs) >= max_samples:
            break

    print(f"[{domain}] Training samples: {len(seqs):,}, vocab_size: {len(idx2pid):,}")
    ds = SeqDataset(seqs, tgts, max_len=max_len)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=2)

    model = SASRec(vocab_size=len(idx2pid), max_len=max_len, d_model=64, n_heads=2, n_layers=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    temp = 0.07

    model.train()
    for ep in range(1, epochs + 1):
        total_loss = 0.0
        steps = 0
        for x, y in dl:
            x = x.to(device)
            y = y.to(device)
            u_vec = model.encode(x)  # [B, D]
            pos_vec = F.normalize(model.item_emb(y), dim=-1)  # [B, D]
            logits = torch.matmul(u_vec, pos_vec.T) / temp  # [B, B]
            labels = torch.arange(x.size(0), device=device)
            loss = F.cross_entropy(logits, labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()
            steps += 1
        print(f"[{domain}] Epoch {ep}/{epochs} loss={total_loss / max(steps, 1):.4f}")

    ckpt_path = ckpt_dir / f"sasrec_{domain}.pt"
    torch.save({"model_state": model.state_dict(), "idx2pid": idx2pid, "max_len": max_len}, ckpt_path)
    print(f"[{domain}] Saved checkpoint to {ckpt_path}")
    return model


@torch.no_grad()
def export_topk_recall(
    model: SASRec,
    pid2idx: dict[int, int],
    idx2pid: list[int],
    histories: list[list[int]],
    out_parquet: Path,
    device: torch.device,
    max_len: int = 50,
    topk: int = 64,
    batch_size: int = 512,
):
    model.eval()
    item_vecs = F.normalize(model.item_emb.weight.detach(), dim=-1)  # [V, D]
    item_vecs[0] = 0.0
    item_vecs[1] = 0.0

    recalls = []
    for start in range(0, len(histories), batch_size):
        chunk = histories[start : start + batch_size]
        x_arr = []
        for h in chunk:
            h_idx = [pid2idx.get(int(p), 1) for p in (h or [])[-max_len:]]
            if not h_idx:
                h_idx = [1]
            pad_len = max_len - len(h_idx)
            x_arr.append([0] * pad_len + h_idx)
        x = torch.tensor(x_arr, dtype=torch.long, device=device)
        u_vec = model.encode(x)  # [B, D]
        scores = torch.matmul(u_vec, item_vecs.T)  # [B, V]
        _, top_indices = torch.topk(scores, k=topk, dim=-1)
        for row_idx in top_indices.cpu().tolist():
            recalls.append([idx2pid[i] for i in row_idx if i >= 2])

    tbl = pa.Table.from_pydict({"sample_idx": list(range(len(recalls))), "recall_pids": recalls})
    pq.write_table(tbl, out_parquet, compression="snappy")
    print(f"Exported top-{topk} recall to {out_parquet} ({len(recalls):,} rows)")


def main():
    parser = argparse.ArgumentParser(description="Train Stage-1 SASRec per domain and export top-K recall.")
    parser.add_argument("--splits-dir", default="/root/lixuanlin/data/OpenOneRec-RecIF/processed/splits")
    parser.add_argument("--raw-dir", default="/root/lixuanlin/data/OpenOneRec-RecIF/raw")
    parser.add_argument("--ckpt-dir", default="/root/lixuanlin/project2/Phase0/checkpoints/stage1_sasrec")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    splits_dir = Path(args.splits_dir)
    raw_dir = Path(args.raw_dir)
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    with open(splits_dir / "item_vocab_stats.json", "r", encoding="utf-8") as f:
        vocab_stats = json.load(f)

    # 1. Video domain
    v_pid2idx, v_idx2pid = build_vocab(vocab_stats["top_video_items"], max_vocab=50000)
    v_model = train_domain_sasrec(
        "video",
        splits_dir / "video_train.parquet",
        "hist_pid",
        v_pid2idx,
        v_idx2pid,
        ckpt_dir,
        device,
        epochs=3,
        max_samples=150000,
    )
    v_val_hist = pq.ParquetFile(splits_dir / "video_val.parquet").read(columns=["hist_pid"])["hist_pid"].to_pylist()
    export_topk_recall(v_model, v_pid2idx, v_idx2pid, v_val_hist, ckpt_dir / "recall_video_val.parquet", device)

    v_test_hist = pq.ParquetFile(raw_dir / "benchmark_data/video/video_test.parquet").read(columns=["hist_pid"])["hist_pid"].to_pylist()
    export_topk_recall(v_model, v_pid2idx, v_idx2pid, v_test_hist, ckpt_dir / "recall_video_test.parquet", device)

    # 2. Ad domain
    a_pid2idx, a_idx2pid = build_vocab(vocab_stats["top_ad_items"], max_vocab=50000)
    a_model = train_domain_sasrec(
        "ad",
        splits_dir / "ad_train.parquet",
        "hist_ad",
        a_pid2idx,
        a_idx2pid,
        ckpt_dir,
        device,
        epochs=4,
        max_samples=150000,
    )
    a_val_hist = pq.ParquetFile(splits_dir / "ad_val.parquet").read(columns=["hist_ad"])["hist_ad"].to_pylist()
    export_topk_recall(a_model, a_pid2idx, a_idx2pid, a_val_hist, ckpt_dir / "recall_ad_val.parquet", device)

    a_test_hist = pq.ParquetFile(raw_dir / "benchmark_data/ad/ad_test.parquet").read(columns=["hist_ad"])["hist_ad"].to_pylist()
    export_topk_recall(a_model, a_pid2idx, a_idx2pid, a_test_hist, ckpt_dir / "recall_ad_test.parquet", device)


if __name__ == "__main__":
    main()

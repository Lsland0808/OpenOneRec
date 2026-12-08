import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, "/root/lixuanlin/project2/Phase0/OpenOneRec/phase0")
sys.path.insert(0, "/root/lixuanlin/project2/Phase0/OpenOneRec/phase1_1")
from eval_protocol import evaluate_track_a
from model_sasrec import SASRec


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ShiftedSeqDataset(Dataset):
    """
    Each item stores an already-indexed sequence (hist + [target]) of length >= 2 (or [1, target]).
    Returns right-aligned inp [max_len], pos [max_len].
    """

    def __init__(self, seqs: list[list[int]], max_len: int = 100):
        self.seqs = seqs
        self.max_len = max_len

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, idx):
        full = self.seqs[idx][-(self.max_len + 1) :]
        inp = full[:-1]
        pos = full[1:]
        pad_len = self.max_len - len(inp)
        if pad_len > 0:
            inp = [0] * pad_len + inp
            pos = [0] * pad_len + pos
        return torch.tensor(inp, dtype=torch.long), torch.tensor(pos, dtype=torch.long)


def load_train_sequences(mode: str, splits_dir: Path, pid2idx: dict[int, int], max_len: int) -> list[list[int]]:
    seqs = []

    if mode in ("video_only", "mixed_naive", "mixed_concat"):
        pf_v = pq.ParquetFile(splits_dir / "video_train.parquet")
        for batch in pf_v.iter_batches(batch_size=20000, columns=["hist_pid", "target_pid"]):
            d = batch.to_pydict()
            for h_arr, t_arr in zip(d["hist_pid"], d["target_pid"]):
                if not t_arr:
                    continue
                t_idx = pid2idx.get(int(t_arr[0]), 1)
                h_idx = [pid2idx.get(int(p), 1) for p in (h_arr or [])[-max_len:]]
                if not h_idx:
                    h_idx = [1]
                seqs.append(h_idx + [t_idx])

    if mode in ("ad_only", "mixed_naive", "mixed_concat"):
        cols = ["hist_ad", "target_pid"] if mode != "mixed_concat" else ["hist_ad", "hist_longview", "target_pid"]
        pf_a = pq.ParquetFile(splits_dir / "ad_train.parquet")
        half = max_len // 2
        for batch in pf_a.iter_batches(batch_size=20000, columns=cols):
            d = batch.to_pydict()
            h_lv_col = d["hist_longview"] if mode == "mixed_concat" else [None] * len(d["target_pid"])
            for h_ad, h_lv, t_arr in zip(d["hist_ad"], h_lv_col, d["target_pid"]):
                if not t_arr:
                    continue
                t_idx = pid2idx.get(int(t_arr[0]), 1)
                if mode == "mixed_concat":
                    lv_part = [pid2idx.get(int(p), 1) for p in (h_lv or [])[-half:]]
                    ad_part = [pid2idx.get(int(p), 1) for p in (h_ad or [])[-half:]]
                    h_idx = lv_part + ad_part
                else:
                    h_idx = [pid2idx.get(int(p), 1) for p in (h_ad or [])[-max_len:]]
                if not h_idx:
                    h_idx = [1]
                seqs.append(h_idx + [t_idx])

    return seqs


def prepare_track_a_eval_cache(
    queries_path: Path,
    cand_path: Path,
    pid2idx: dict[int, int],
    max_len: int,
    concat_aux: bool = False,
):
    df_q = pd.read_parquet(queries_path)
    df_c = pd.read_parquet(cand_path)

    # Map sample_id -> indexed history
    half = max_len // 2
    seq_tensor = np.zeros((len(df_q), max_len), dtype=np.int64)
    sample_id_to_row = {}
    for i, row in enumerate(df_q.itertuples(index=False)):
        sample_id_to_row[row.sample_id] = i
        if concat_aux:
            aux = row.hist_aux if row.hist_aux is not None else []
            pri = row.hist_primary if row.hist_primary is not None else []
            h_idx = [pid2idx.get(int(p), 1) for p in list(aux)[-half:]] + [
                pid2idx.get(int(p), 1) for p in list(pri)[-half:]
            ]
        else:
            pri = row.hist_primary if row.hist_primary is not None else []
            h_idx = [pid2idx.get(int(p), 1) for p in list(pri)[-max_len:]]
        if not h_idx:
            h_idx = [1]
        seq_tensor[i, max_len - len(h_idx) :] = h_idx

    # Group candidates by sample_id (Track A strictly 50 per group, aligned order)
    # Verify fast reshape assumption
    n_groups = len(df_q)
    assert len(df_c) == n_groups * 50, f"Expected {n_groups * 50} rows, got {len(df_c)}"
    cand_pids = df_c["pid"].values
    cand_idx = np.array([pid2idx.get(int(p), 1) for p in cand_pids], dtype=np.int64)
    cand_sids = df_c["sample_id"].values
    # Check if df_c sample_id order matches df_q order in blocks of 50
    block_sids = cand_sids[::50]
    if np.array_equal(block_sids, df_q["sample_id"].values):
        cand_mat = cand_idx.reshape(n_groups, 50)
        order_aligned = True
    else:
        # Fallback: reorder seq_tensor to match block_sids
        row_order = [sample_id_to_row[s] for s in block_sids]
        seq_tensor = seq_tensor[row_order]
        cand_mat = cand_idx.reshape(n_groups, 50)
        order_aligned = True

    return {
        "df_cand": df_c,
        "seq_tensor": torch.from_numpy(seq_tensor),
        "cand_mat": torch.from_numpy(cand_mat),
        "order_aligned": order_aligned,
    }


@torch.no_grad()
def eval_track_a_cached(model: SASRec, cache: dict, device: torch.device, batch_size: int = 512, amp: bool = True) -> dict:
    model.eval()
    seq_t = cache["seq_tensor"]
    cand_t = cache["cand_mat"]
    n = seq_t.size(0)
    all_scores = np.empty((n, cand_t.size(1)), dtype=np.float32)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        x = seq_t[start:end].to(device, non_blocking=True)
        c = cand_t[start:end].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=amp, dtype=torch.float16):
            s = model.score_candidates(x, c)
        all_scores[start:end] = s.float().cpu().numpy()

    return evaluate_track_a(cache["df_cand"], all_scores.reshape(-1))


def compute_sampled_softmax_loss(
    model: SASRec,
    inp: torch.Tensor,
    pos: torch.Tensor,
    neg_pool: torch.Tensor,
    num_neg: int,
    temperature: float,
    max_hist_steps: int,
    final_step_weight: float,
) -> torch.Tensor:
    """
    Shifted next-item sampled softmax over valid positions (pos >= 2),
    subsampling up to max_hist_steps historical positions + always keeping final step.
    """
    h = model.encode_all(inp)  # [B, L, D]
    bsz, seqlen, dim = h.shape

    valid = pos >= 2  # [B, L]
    is_final = torch.zeros_like(valid)
    is_final[:, -1] = True

    # Subsample non-final valid positions if needed
    hist_valid = valid & (~is_final)
    if max_hist_steps > 0 and seqlen > 1:
        # Random priority per position to pick up to max_hist_steps per row
        rand_score = torch.rand((bsz, seqlen - 1), device=inp.device)
        rand_score = rand_score.masked_fill(~hist_valid[:, :-1], -1.0)
        k = min(max_hist_steps, seqlen - 1)
        topk_vals, topk_idx = torch.topk(rand_score, k=k, dim=1)
        keep_hist = torch.zeros_like(hist_valid[:, :-1])
        keep_hist.scatter_(1, topk_idx, topk_vals >= 0.0)
        sel_mask = torch.cat([keep_hist, valid[:, -1:]], dim=1)
    else:
        sel_mask = valid

    if not sel_mask.any():
        return (h.sum() * 0.0)

    u_sel = h[sel_mask]  # [M, D]
    pos_sel = pos[sel_mask]  # [M]
    final_sel = is_final[sel_mask]  # [M]
    weights = torch.where(final_sel, final_step_weight, 1.0)

    pos_emb = model.get_normalized_item_emb(pos_sel)  # [M, D]
    pos_logit = (u_sel * pos_emb).sum(dim=-1, keepdim=True) / temperature  # [M, 1]

    # Sample shared negatives from active pool
    neg_idx_pos = torch.randint(0, neg_pool.numel(), (num_neg,), device=inp.device)
    neg_ids = neg_pool[neg_idx_pos]  # [K]
    neg_emb = model.get_normalized_item_emb(neg_ids)  # [K, D]
    neg_logits = torch.matmul(u_sel, neg_emb.T) / temperature  # [M, K]

    # Mask accidental collisions
    collision = pos_sel.unsqueeze(1) == neg_ids.unsqueeze(0)
    if collision.any():
        neg_logits = neg_logits.masked_fill(collision, -1e4)

    logits = torch.cat([pos_logit, neg_logits], dim=1)  # [M, 1+K]
    targets = torch.zeros(u_sel.size(0), dtype=torch.long, device=inp.device)
    per_step_loss = F.cross_entropy(logits.float(), targets, reduction="none")
    return (per_step_loss * weights).sum() / weights.sum()


def main():
    parser = argparse.ArgumentParser(description="Train Phase 1-1 ID-only SASRec baseline.")
    parser.add_argument("--config", default="/root/lixuanlin/project2/Phase0/OpenOneRec/phase1_1/config.json")
    parser.add_argument("--mode", required=True, choices=["video_only", "ad_only", "mixed_naive", "mixed_concat"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    set_seed(int(cfg["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    splits_dir = Path(cfg["paths"]["splits_dir"])
    track_a_dir = Path(cfg["paths"]["track_a_dir"])
    ckpt_dir = Path(cfg["paths"]["ckpt_dir"]) / args.mode
    output_dir = Path(cfg["paths"]["output_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Phase 1-1 SASRec Training | mode={args.mode} | device={device} ===", flush=True)
    vocab_obj = torch.load(output_dir / "unified_vocab.pt", map_location="cpu", weights_only=False)
    idx2pid = vocab_obj["idx2pid"]
    pid2idx = {pid: idx for idx, pid in enumerate(idx2pid) if idx >= 2}
    vocab_size = len(idx2pid)

    if args.mode == "video_only":
        neg_pool = torch.nonzero(vocab_obj["video_item_mask"], as_tuple=False).squeeze(-1).to(device)
    elif args.mode == "ad_only":
        neg_pool = torch.nonzero(vocab_obj["ad_item_mask"], as_tuple=False).squeeze(-1).to(device)
    else:
        neg_pool = torch.nonzero(vocab_obj["video_item_mask"] | vocab_obj["ad_item_mask"], as_tuple=False).squeeze(-1).to(device)

    mcfg = cfg["model"]
    tcfg = cfg["train"]
    max_len = int(mcfg["max_seq_len"])
    epochs = int(args.epochs if args.epochs is not None else tcfg["epochs"])

    t0 = time.time()
    train_seqs = load_train_sequences(args.mode, splits_dir, pid2idx, max_len)
    print(f"Loaded {len(train_seqs):,} train sequences in {time.time() - t0:.1f}s (neg_pool={neg_pool.numel():,})", flush=True)

    ds = ShiftedSeqDataset(train_seqs, max_len=max_len)
    dl = DataLoader(
        ds,
        batch_size=int(tcfg["batch_size"]),
        shuffle=True,
        drop_last=True,
        num_workers=int(tcfg["num_workers"]),
        pin_memory=True,
    )

    model = SASRec(
        vocab_size=vocab_size,
        max_len=max_len,
        d_model=int(mcfg["d_model"]),
        num_heads=int(mcfg["num_heads"]),
        num_layers=int(mcfg["num_layers"]),
        dropout=float(mcfg["dropout"]),
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params:,} (vocab={vocab_size:,}, d={mcfg['d_model']}, L={mcfg['num_layers']}, H={mcfg['num_heads']})", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=float(tcfg["lr"]), weight_decay=float(tcfg["weight_decay"]))
    amp = bool(tcfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    if args.dry_run:
        # Causal mask invariance check + 1-batch forward/backward check
        model.eval()
        x1 = torch.randint(2, 100, (4, max_len), device=device)
        x2 = x1.clone()
        x2[:, -1] = 101  # perturb last token only
        with torch.no_grad():
            h1 = model.encode_all(x1)[:, :-1, :]
            h2 = model.encode_all(x2)[:, :-1, :]
            max_diff = (h1 - h2).abs().max().item()
        assert max_diff < 1e-5, f"Causal mask leakage detected! max_diff={max_diff}"
        print(f"[DRY-RUN] Causal mask check PASSED (max_diff={max_diff:.2e})", flush=True)

        model.train()
        torch.cuda.reset_peak_memory_stats(device)
        inp, pos = next(iter(dl))
        inp, pos = inp.to(device), pos.to(device)
        with torch.amp.autocast("cuda", enabled=amp, dtype=torch.float16):
            loss = compute_sampled_softmax_loss(
                model, inp, pos, neg_pool,
                int(tcfg["num_neg"]), float(tcfg["temperature"]),
                int(tcfg["max_hist_steps_per_seq"]), float(tcfg["final_step_weight"]),
            )
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        assert torch.isfinite(loss).item(), f"Non-finite loss: {loss.item()}"
        print(f"[DRY-RUN] 1-batch train PASSED | loss={loss.item():.4f} | peak_vram={peak_mb:.1f} MB", flush=True)
        return

    # Prepare validation caches
    val_caches = {}
    if args.mode in ("video_only", "mixed_naive", "mixed_concat"):
        val_caches["video_val"] = prepare_track_a_eval_cache(
            track_a_dir / "video_val_queries.parquet",
            track_a_dir / "video_val_top50.parquet",
            pid2idx,
            max_len,
            concat_aux=False,
        )
    if args.mode in ("ad_only", "mixed_naive", "mixed_concat"):
        val_caches["ad_val"] = prepare_track_a_eval_cache(
            track_a_dir / "ad_val_queries.parquet",
            track_a_dir / "ad_val_top50.parquet",
            pid2idx,
            max_len,
            concat_aux=(args.mode == "mixed_concat"),
        )

    best_score = -1.0
    best_epoch = 0
    bad_epochs = 0
    patience = int(tcfg["patience"])
    history = []
    torch.cuda.reset_peak_memory_stats(device)
    train_start = time.time()

    for ep in range(1, epochs + 1):
        ep_start = time.time()
        model.train()
        total_loss = 0.0
        steps = 0

        for inp, pos in dl:
            inp = inp.to(device, non_blocking=True)
            pos = pos.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp, dtype=torch.float16):
                loss = compute_sampled_softmax_loss(
                    model,
                    inp,
                    pos,
                    neg_pool,
                    int(tcfg["num_neg"]),
                    float(tcfg["temperature"]),
                    int(tcfg["max_hist_steps_per_seq"]),
                    float(tcfg["final_step_weight"]),
                )
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

            total_loss += float(loss.item())
            steps += 1

        avg_loss = total_loss / max(steps, 1)
        ep_metrics = {"epoch": ep, "train_loss": round(avg_loss, 5), "epoch_sec": round(time.time() - ep_start, 2)}

        val_gaucs = []
        for name, cache in val_caches.items():
            res = eval_track_a_cached(model, cache, device, batch_size=512, amp=amp)
            ep_metrics[name] = res["overall"]
            val_gaucs.append(res["overall"]["gauc"])

        monitor = float(np.mean(val_gaucs))
        ep_metrics["monitor_gauc"] = round(monitor, 6)
        history.append(ep_metrics)

        msg = f"[{args.mode}] Ep {ep:02d}/{epochs} | loss={avg_loss:.4f} | time={ep_metrics['epoch_sec']:.1f}s | monitor_gauc={monitor:.6f}"
        if "video_val" in ep_metrics:
            msg += f" | v_gauc={ep_metrics['video_val']['gauc']:.6f} v_ndcg10={ep_metrics['video_val']['ndcg@10']:.6f}"
        if "ad_val" in ep_metrics:
            msg += f" | a_gauc={ep_metrics['ad_val']['gauc']:.6f} a_ndcg10={ep_metrics['ad_val']['ndcg@10']:.6f}"
        print(msg, flush=True)

        if monitor > best_score:
            best_score = monitor
            best_epoch = ep
            bad_epochs = 0
            torch.save(
                {
                    "mode": args.mode,
                    "epoch": ep,
                    "best_monitor_gauc": best_score,
                    "model_config": mcfg,
                    "vocab_size": vocab_size,
                    "model_state": model.state_dict(),
                },
                ckpt_dir / "best.pt",
            )
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"[{args.mode}] Early stopping at epoch {ep} (best_epoch={best_epoch}, best_gauc={best_score:.6f})", flush=True)
                break

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    summary = {
        "mode": args.mode,
        "best_epoch": best_epoch,
        "best_monitor_gauc": round(best_score, 6),
        "total_train_sec": round(time.time() - train_start, 2),
        "peak_vram_mb": round(peak_mb, 2),
        "num_params": n_params,
        "num_train_samples": len(train_seqs),
        "history": history,
    }
    (ckpt_dir / "train_history.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"=== Finished {args.mode} | best_ep={best_epoch} | best_gauc={best_score:.6f} | "
        f"total_sec={summary['total_train_sec']:.1f}s | peak_vram={peak_mb:.1f} MB ===",
        flush=True,
    )


if __name__ == "__main__":
    main()

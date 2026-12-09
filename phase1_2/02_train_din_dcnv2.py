import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, "/root/lixuanlin/project2/Phase0/OpenOneRec/phase0")
sys.path.insert(0, "/root/lixuanlin/project2/Phase0/OpenOneRec/phase1_2")
from dataset_din import QueryBatchCollator, QueryTrainDataset, load_train_records, prepare_track_a_eval_cache
from eval_protocol import evaluate_track_a
from model_din_dcnv2 import DINDCNv2


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def score_track_a_cache(model: DINDCNv2, cache: dict, device: torch.device, batch_size: int = 64, use_amp: bool = True) -> np.ndarray:
    model.eval()
    n_q = cache["n_q"]
    pool_size = cache["pool_size"]
    scores_flat = np.zeros(n_q * pool_size, dtype=np.float32)

    for start in range(0, n_q, batch_size):
        end = min(start + batch_size, n_q)
        B = end - start
        cand_ids = torch.from_numpy(cache["cand_ids"][start:end]).to(device, non_blocking=True)
        hist_pri = torch.from_numpy(cache["hist_pri"][start:end]).to(device, non_blocking=True)
        dom = torch.full((B,), cache["domain_id"], dtype=torch.long, device=device)
        pri_bkt = torch.from_numpy(cache["pri_bkt"][start:end]).to(device, non_blocking=True)
        aux_bkt = torch.from_numpy(cache["aux_bkt"][start:end]).to(device, non_blocking=True)
        dense = torch.from_numpy(cache["dense"][start:end]).to(device, non_blocking=True)
        hist_aux = (
            torch.from_numpy(cache["hist_aux"][start:end]).to(device, non_blocking=True)
            if cache["hist_aux"] is not None
            else None
        )
        with torch.amp.autocast(device_type="cuda", enabled=(use_amp and device.type == "cuda")):
            logits = model(cand_ids, hist_pri, dom, pri_bkt, aux_bkt, dense, hist_aux)
        scores_flat[start * pool_size : end * pool_size] = logits.float().cpu().numpy().reshape(-1)

    return scores_flat[cache["row_to_flat"]]


def main():
    parser = argparse.ArgumentParser(description="Train Phase 1-2 DIN + DCN-V2 Baseline")
    parser.add_argument("--mode", required=True, choices=["video_only", "ad_only", "mixed_naive", "mixed_dual_din"])
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.json")))
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    set_seed(int(cfg["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_aux = args.mode == "mixed_dual_din"

    paths = cfg["paths"]
    mcfg = cfg["model"]
    tcfg = cfg["train"]

    ckpt_dir = Path(paths["ckpt_dir"]) / args.mode
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Phase 1-2 DIN+DCN-V2 Training: mode={args.mode}, use_aux={use_aux}, device={device} ===", flush=True)
    vocab_obj = torch.load(paths["vocab_path"], map_location="cpu", weights_only=False)
    idx2pid = vocab_obj["idx2pid"]
    vocab_size = len(idx2pid)
    pid2idx = {int(pid): i for i, pid in enumerate(idx2pid) if i >= 2}

    stats_path = Path(paths["output_dir"]) / "train_item_stats.pt"
    stats = torch.load(stats_path, map_location="cpu", weights_only=False)

    t0 = time.time()
    records = load_train_records(
        mode=args.mode,
        splits_dir=Path(paths["splits_dir"]),
        pid2idx=pid2idx,
        max_pri_len=int(mcfg["max_pri_len"]),
        dual_pri_len=int(mcfg["dual_pri_len"]),
        dual_aux_len=int(mcfg["dual_aux_len"]),
        use_aux=use_aux,
    )
    print(f"[Data] Loaded {len(records):,} training queries in {time.time() - t0:.1f}s", flush=True)

    dataset = QueryTrainDataset(records)
    collator = QueryBatchCollator(
        stats=stats,
        max_pri_len=int(mcfg["max_pri_len"]),
        dual_aux_len=int(mcfg["dual_aux_len"]),
        use_aux=use_aux,
        pop_neg=int(tcfg["pop_neg"]),
        unif_neg=int(tcfg["unif_neg"]),
        inbatch_neg=int(tcfg["inbatch_neg"]),
        seed=int(cfg["seed"]),
    )
    loader = DataLoader(
        dataset,
        batch_size=int(tcfg["batch_size"]),
        shuffle=True,
        num_workers=int(tcfg["num_workers"]),
        collate_fn=collator,
        pin_memory=True,
        drop_last=False,
    )

    track_a_dir = Path(paths["track_a_dir"])
    val_caches = {}
    if args.mode in ("video_only", "mixed_naive", "mixed_dual_din"):
        val_caches["video"] = prepare_track_a_eval_cache(
            track_a_dir / "video_val_queries.parquet",
            track_a_dir / "video_val_top50.parquet",
            pid2idx,
            domain_id=0,
            max_pri_len=int(mcfg["max_pri_len"]),
            dual_pri_len=int(mcfg["dual_pri_len"]),
            dual_aux_len=int(mcfg["dual_aux_len"]),
            use_aux=use_aux,
        )
    if args.mode in ("ad_only", "mixed_naive", "mixed_dual_din"):
        val_caches["ad"] = prepare_track_a_eval_cache(
            track_a_dir / "ad_val_queries.parquet",
            track_a_dir / "ad_val_top50.parquet",
            pid2idx,
            domain_id=1,
            max_pri_len=int(mcfg["max_pri_len"]),
            dual_pri_len=int(mcfg["dual_pri_len"]),
            dual_aux_len=int(mcfg["dual_aux_len"]),
            use_aux=use_aux,
        )

    model = DINDCNv2(
        vocab_size=vocab_size,
        d_model=int(mcfg["d_model"]),
        din_hidden=int(mcfg["din_hidden"]),
        cross_layers=int(mcfg["cross_layers"]),
        cross_rank=int(mcfg["cross_rank"]),
        deep_dims=list(mcfg["deep_dims"]),
        dropout=float(mcfg["dropout"]),
        use_aux=use_aux,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Model] DINDCNv2 params={n_params:,}", flush=True)

    emb_params = []
    other_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "item_emb" in name:
            emb_params.append(p)
        else:
            other_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": emb_params, "weight_decay": float(tcfg["emb_weight_decay"])},
            {"params": other_params, "weight_decay": float(tcfg["weight_decay"])},
        ],
        lr=float(tcfg["lr"]),
    )

    epochs = int(tcfg["epochs"])
    total_steps = epochs * len(loader)
    warmup_steps = max(1, int(total_steps * float(tcfg["warmup_ratio"])))
    base_lr = float(tcfg["lr"])
    min_lr = float(tcfg["min_lr"])

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return (min_lr + (base_lr - min_lr) * cosine) / base_lr

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = bool(tcfg["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_score = -1.0
    best_epoch = -1
    no_improve = 0
    patience = int(tcfg["patience"])
    history = []
    train_start = time.time()

    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        total_loss = 0.0
        n_steps = 0

        for batch in loader:
            cand_ids = batch["cand_ids"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            hist_pri = batch["hist_pri"].to(device, non_blocking=True)
            dom = batch["domain_id"].to(device, non_blocking=True)
            pri_bkt = batch["pri_len_bkt"].to(device, non_blocking=True)
            aux_bkt = batch["aux_len_bkt"].to(device, non_blocking=True)
            dense = batch["dense"].to(device, non_blocking=True)
            hist_aux = batch["hist_aux"].to(device, non_blocking=True) if use_aux else None

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                logits = model(cand_ids, hist_pri, dom, pri_bkt, aux_bkt, dense, hist_aux)
                loss = F.binary_cross_entropy_with_logits(logits.float(), labels.float())

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg["max_grad_norm"]))
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            total_loss += float(loss.item())
            n_steps += 1

        avg_loss = total_loss / max(1, n_steps)
        val_metrics = {}
        for dom_name, cache in val_caches.items():
            scores = score_track_a_cache(model, cache, device, batch_size=int(tcfg["eval_query_batch_size"]), use_amp=use_amp)
            res = evaluate_track_a(cache["df_c"], scores)
            val_metrics[dom_name] = res["overall"]

        if args.mode == "video_only":
            monitor = val_metrics["video"]["gauc"]
        elif args.mode == "ad_only":
            monitor = val_metrics["ad"]["gauc"]
        else:
            monitor = 0.5 * (val_metrics["video"]["gauc"] + val_metrics["ad"]["gauc"])

        ep_sec = time.time() - ep_t0
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
        rec = {
            "epoch": ep,
            "train_loss": round(avg_loss, 6),
            "monitor_gauc": round(monitor, 6),
            "val": val_metrics,
            "epoch_sec": round(ep_sec, 1),
            "peak_vram_mb": round(peak_mb, 1),
        }
        history.append(rec)

        v_str = f"v_gauc={val_metrics['video']['gauc']:.4f}" if "video" in val_metrics else ""
        a_str = f"a_gauc={val_metrics['ad']['gauc']:.4f}" if "ad" in val_metrics else ""
        print(
            f"[Ep {ep:02d}/{epochs}] loss={avg_loss:.4f} {v_str} {a_str} monitor={monitor:.4f} "
            f"time={ep_sec:.1f}s vram={peak_mb:.1f}MB",
            flush=True,
        )

        if monitor > best_score:
            best_score = monitor
            best_epoch = ep
            no_improve = 0
            torch.save(
                {
                    "mode": args.mode,
                    "use_aux": use_aux,
                    "epoch": ep,
                    "best_monitor_gauc": best_score,
                    "model_state_dict": model.state_dict(),
                    "config": cfg,
                },
                ckpt_dir / "best.pt",
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"[EarlyStop] No improvement for {patience} epochs. Best ep={best_epoch} ({best_score:.4f})", flush=True)
                break

    total_sec = time.time() - train_start
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
    summary = {
        "mode": args.mode,
        "best_epoch": best_epoch,
        "best_monitor_gauc": round(best_score, 6),
        "total_train_sec": round(total_sec, 1),
        "peak_vram_mb": round(peak_mb, 1),
        "params": n_params,
        "history": history,
    }
    (ckpt_dir / "train_history.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Done] {args.mode}: best_ep={best_epoch}, best_gauc={best_score:.4f}, total={total_sec:.1f}s, vram={peak_mb:.1f}MB", flush=True)


if __name__ == "__main__":
    main()

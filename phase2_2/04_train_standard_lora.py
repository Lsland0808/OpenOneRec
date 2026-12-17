import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import yaml
from peft import LoraConfig, TaskType, get_peft_model
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from phase0.eval_protocol import evaluate_track_a
from phase2_2.engine_utils import (
    FastPid2Sid,
    build_native_ad_prompt,
    build_native_video_prompt,
    score_candidates_shared_kv,
    truncate_prompt_ids_keep_tail,
)


def init_dist():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        return rank, world_size, local_rank
    torch.cuda.set_device(0)
    return 0, 1, 0


class TargetOnlyCausalLM(nn.Module):
    """DDP-safe wrapper that slices ONLY target positions before lm_head to save 4-6 GB VRAM."""

    def __init__(self, peft_model):
        super().__init__()
        self.peft_model = peft_model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        base_lm = self.peft_model.base_model.model
        out = base_lm.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        h = out.last_hidden_state[:, :-1, :]  # [B, L-1, H]
        shift_labels = labels[:, 1:]  # [B, L-1]
        mask = shift_labels != -100
        h_sel = h[mask]  # [N_tgt, H]
        t_sel = shift_labels[mask]  # [N_tgt]
        logits = base_lm.lm_head(h_sel).float()
        return F.cross_entropy(logits, t_sel)


class BalancedVideoAdSFTDataset(Dataset):
    """1:1 balanced Video + Ad training dataset using exact native OpenOneRec templates."""

    def __init__(
        self,
        data_root: Path,
        pid2sid: FastPid2Sid,
        tokenizer,
        token_meta: dict,
        cfg: dict,
        seed: int = 42,
    ):
        self.pid2sid = pid2sid
        self.tokenizer = tokenizer
        self.token_meta = token_meta
        self.max_seq_len = int(cfg["lora"]["max_seq_len"])
        self.v_max_hist = int(cfg["lora"]["train_video_max_hist"])
        self.a_max_lv = int(cfg["lora"]["train_ad_max_lv"])
        self.a_max_ad = int(cfg["lora"]["train_ad_max_ad"])
        max_per_dom = int(cfg["lora"]["max_samples_per_domain"])

        rng = random.Random(seed)
        samples = []

        # Video train
        v_tbl = pq.read_table(data_root / "processed/splits/video_train.parquet", columns=["hist_pid", "target_pid"])
        v_hist = v_tbl["hist_pid"].to_pylist()
        v_tgt = v_tbl["target_pid"].to_pylist()
        v_idx = list(range(len(v_hist)))
        rng.shuffle(v_idx)
        v_added = 0
        for i in v_idx:
            if v_added >= max_per_dom:
                break
            tgts = v_tgt[i]
            if not tgts:
                continue
            # Pick a random valid positive from target_pid list
            t_pid = int(rng.choice(tgts))
            t_sid = pid2sid.get_tuple(t_pid)
            if t_sid is None:
                continue
            samples.append(("video", v_hist[i], None, t_sid))
            v_added += 1

        # Ad train
        a_tbl = pq.read_table(data_root / "processed/splits/ad_train.parquet", columns=["hist_ad", "hist_longview", "target_pid"])
        a_ad = a_tbl["hist_ad"].to_pylist()
        a_lv = a_tbl["hist_longview"].to_pylist()
        a_tgt = a_tbl["target_pid"].to_pylist()
        a_idx = list(range(len(a_ad)))
        rng.shuffle(a_idx)
        a_added = 0
        for i in a_idx:
            if a_added >= max_per_dom:
                break
            tgts = a_tgt[i]
            if not tgts:
                continue
            t_pid = int(rng.choice(tgts))
            t_sid = pid2sid.get_tuple(t_pid)
            if t_sid is None:
                continue
            samples.append(("ad", a_ad[i], a_lv[i], t_sid))
            a_added += 1

        rng.shuffle(samples)
        self.samples = samples
        self.v_count = v_added
        self.a_count = a_added

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        dom, h_pri, h_aux, t_sid = self.samples[idx]
        if dom == "video":
            prompt_str = build_native_video_prompt(self.pid2sid, h_pri, max_hist=self.v_max_hist)
        else:
            prompt_str = build_native_ad_prompt(
                self.pid2sid, h_aux or [], h_pri or [], max_lv=self.a_max_lv, max_ad=self.a_max_ad
            )
        target_ids = [
            self.token_meta["sid_begin_id"],
            self.token_meta["s_a_ids"][t_sid[0]],
            self.token_meta["s_b_ids"][t_sid[1]],
            self.token_meta["s_c_ids"][t_sid[2]],
            self.token_meta["sid_end_id"],
            self.token_meta["im_end_id"],
        ]
        prompt_ids = truncate_prompt_ids_keep_tail(
            self.tokenizer.encode(prompt_str, add_special_tokens=False),
            self.max_seq_len - len(target_ids),
        )
        input_ids = prompt_ids + target_ids
        labels = [-100] * len(prompt_ids) + target_ids
        return input_ids, labels


def make_collate_fn(pad_token_id: int):
    def _collate(batch):
        max_len = max(len(x[0]) for x in batch)
        bs = len(batch)
        input_ids = torch.full((bs, max_len), pad_token_id, dtype=torch.long)
        attn_mask = torch.zeros((bs, max_len), dtype=torch.long)
        labels = torch.full((bs, max_len), -100, dtype=torch.long)
        for i, (inp, lab) in enumerate(batch):
            n = len(inp)
            input_ids[i, :n] = torch.tensor(inp, dtype=torch.long)
            attn_mask[i, :n] = 1
            labels[i, :n] = torch.tensor(lab, dtype=torch.long)
        return input_ids, attn_mask, labels

    return _collate


@torch.no_grad()
def quick_val_gauc(peft_model, tokenizer, token_meta, pid2sid, cfg, device, n_per_domain=500, domains=("video", "ad"), route=None) -> dict:
    peft_model.eval()
    ta_dir = Path(cfg["data_root"]) / "processed/track_a"
    max_toks = int(cfg["lora"]["max_seq_len"])
    out = {}
    for split_name, dom in [("video_val", "video"), ("ad_val", "ad")]:
        if dom not in domains:
            continue
        if route is not None:
            route(dom)
        df_q = pd.read_parquet(ta_dir / f"{split_name}_queries.parquet").iloc[:n_per_domain]
        df_c = pd.read_parquet(ta_dir / f"{split_name}_top50.parquet").iloc[: n_per_domain * 50].reset_index(drop=True)
        c_mat = df_c["pid"].to_numpy().reshape(n_per_domain, 50)
        all_sc = np.zeros((n_per_domain, 50), dtype=np.float64)
        for i in range(n_per_domain):
            row = df_q.iloc[i]
            if dom == "video":
                p_str = build_native_video_prompt(pid2sid, list(row["hist_primary"]), max_hist=int(cfg["lora"]["train_video_max_hist"]))
            else:
                p_str = build_native_ad_prompt(
                    pid2sid, list(row["hist_aux"]), list(row["hist_primary"]),
                    max_lv=int(cfg["lora"]["train_ad_max_lv"]), max_ad=int(cfg["lora"]["train_ad_max_ad"])
                )
            p_ids = truncate_prompt_ids_keep_tail(tokenizer.encode(p_str, add_special_tokens=False), max_toks)
            c5 = []
            for p in c_mat[i]:
                t = pid2sid.get_tuple(int(p))
                if t is None:
                    c5.append(None)
                else:
                    c5.append([
                        token_meta["sid_begin_id"],
                        token_meta["s_a_ids"][t[0]],
                        token_meta["s_b_ids"][t[1]],
                        token_meta["s_c_ids"][t[2]],
                        token_meta["sid_end_id"],
                    ])
            all_sc[i] = score_candidates_shared_kv(peft_model, p_ids, c5, device, cand_chunk_size=10)
        m = evaluate_track_a(df_c, all_sc.reshape(-1))["overall"]
        out[dom] = m["gauc"]
    out["mean_gauc"] = round(sum(out.values()) / len(out), 6)
    peft_model.train()
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry_run_steps", type=int, default=0, help="If >0, run only N micro-steps for smoke test")
    args = parser.parse_args()

    rank, world_size, local_rank = init_dist()
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.reset_peak_memory_stats(device)

    cfg_path = Path(__file__).resolve().parent / "config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["seed"])
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)

    out_root = Path(cfg["output_root"])
    ckpt_dir = out_root / "checkpoints/standard_lora"
    best_dir = ckpt_dir / "best_lora"
    final_dir = ckpt_dir / "final_lora"
    if rank == 0:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    token_meta = json.loads((out_root / "outputs/token_meta.json").read_text(encoding="utf-8"))
    pid2sid = FastPid2Sid(Path(cfg["data_root"]) / "processed/splits/active_pid2sid.parquet")

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_path"], trust_remote_code=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        cfg["model_path"],
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
        trust_remote_code=True,
    )
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_model.enable_input_require_grads()

    lcfg = cfg["lora"]
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(lcfg["r"]),
        lora_alpha=int(lcfg["lora_alpha"]),
        lora_dropout=float(lcfg["lora_dropout"]),
        target_modules=list(lcfg["target_modules"]),
        bias="none",
    )
    peft_model = get_peft_model(base_model, lora_config)
    # Keep trainable LoRA weights in FP32 for V100 numerical stability
    for p in peft_model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    peft_model.to(device)

    if rank == 0:
        peft_model.print_trainable_parameters()

    wrapper = TargetOnlyCausalLM(peft_model).to(device)
    if world_size > 1:
        ddp_model = DDP(wrapper, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
    else:
        ddp_model = wrapper

    ds = BalancedVideoAdSFTDataset(Path(cfg["data_root"]), pid2sid, tokenizer, token_meta, cfg, seed=seed)
    if rank == 0:
        print(f"[LoRA] Dataset ready: total={len(ds)} (video={ds.v_count}, ad={ds.a_count})")

    sampler = DistributedSampler(ds, num_replicas=world_size, rank=rank, shuffle=True, seed=seed) if world_size > 1 else None
    loader = DataLoader(
        ds,
        batch_size=int(lcfg["micro_batch_size"]),
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=2,
        pin_memory=True,
        collate_fn=make_collate_fn(token_meta["pad_token_id"]),
    )

    epochs = int(lcfg["epochs"])
    eff_bs = int(lcfg.get("effective_batch_size", 64))
    grad_accum = max(1, eff_bs // (int(lcfg["micro_batch_size"]) * max(world_size, 1)))
    total_opt_steps = max(1, math.ceil(len(loader) / grad_accum) * epochs)
    warmup_steps = int(total_opt_steps * float(lcfg["warmup_ratio"]))
    eval_interval_steps = max(1, int(total_opt_steps * float(lcfg["eval_every_fraction"])))

    optimizer = torch.optim.AdamW(
        [p for p in peft_model.parameters() if p.requires_grad],
        lr=float(lcfg["lr"]),
        weight_decay=float(lcfg["weight_decay"]),
        betas=(0.9, 0.95),
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_opt_steps)
    scaler = torch.amp.GradScaler("cuda")

    if rank == 0:
        print(
            f"[LoRA] Training plan: epochs={epochs}, world_size={world_size}, micro_bs={lcfg['micro_batch_size']}, "
            f"grad_accum={grad_accum}, total_opt_steps={total_opt_steps}, eval_every={eval_interval_steps} steps"
        )

    best_mean_gauc = -1.0
    history = []
    opt_step = 0
    running_loss = 0.0
    running_cnt = 0
    t0 = time.time()

    ddp_model.train()
    optimizer.zero_grad(set_to_none=True)

    for ep in range(epochs):
        if sampler is not None:
            sampler.set_epoch(ep)
        for micro_step, (input_ids, attn_mask, labels) in enumerate(loader, 1):
            input_ids = input_ids.to(device, non_blocking=True)
            attn_mask = attn_mask.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            is_sync = (micro_step % grad_accum == 0) or (micro_step == len(loader))
            sync_ctx = ddp_model.no_sync() if (world_size > 1 and not is_sync) else torch.enable_grad()
            with sync_ctx:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss = ddp_model(input_ids, attn_mask, labels) / grad_accum
                scaler.scale(loss).backward()

            running_loss += float(loss.item()) * grad_accum
            running_cnt += 1

            if args.dry_run_steps > 0 and micro_step >= args.dry_run_steps:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(peft_model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if rank == 0:
                    peak = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                    print(f"[LoRA DryRun] {micro_step} micro-steps OK! avg_loss={running_loss/running_cnt:.4f}, peak_vram={peak:.2f} GB")
                if world_size > 1:
                    dist.destroy_process_group()
                return

            if is_sync:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(peft_model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                if rank == 0 and (opt_step % 50 == 0 or opt_step == 1 or opt_step == total_opt_steps):
                    avg_l = running_loss / max(running_cnt, 1)
                    lr_now = scheduler.get_last_lr()[0]
                    el_m = (time.time() - t0) / 60.0
                    eta_m = el_m * (total_opt_steps - opt_step) / max(opt_step, 1)
                    peak = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                    print(
                        f"  [LoRA ep={ep} step={opt_step}/{total_opt_steps}] loss={avg_l:.4f} | lr={lr_now:.2e} | "
                        f"vram={peak:.2f}GB | el={el_m:.1f}m | ETA={eta_m:.1f}m",
                        flush=True,
                    )
                    running_loss = 0.0
                    running_cnt = 0

                if opt_step % eval_interval_steps == 0 or opt_step == total_opt_steps:
                    if world_size > 1:
                        dist.barrier()
                    if rank == 0:
                        val_m = quick_val_gauc(
                            peft_model, tokenizer, token_meta, pid2sid, cfg, device,
                            n_per_domain=int(lcfg["eval_val_queries_per_domain"]),
                        )
                        val_m["opt_step"] = opt_step
                        history.append(val_m)
                        print(f"  [LoRA Val @ step {opt_step}] {json.dumps(val_m)}", flush=True)
                        if val_m["mean_gauc"] > best_mean_gauc:
                            best_mean_gauc = val_m["mean_gauc"]
                            peft_model.save_pretrained(best_dir)
                            print(f"  [LoRA] New best_lora saved (mean_gauc={best_mean_gauc:.6f})", flush=True)
                    if world_size > 1:
                        dist.barrier()

    if rank == 0:
        peft_model.save_pretrained(final_dir)
        meta = {
            "total_opt_steps": opt_step,
            "best_mean_gauc": best_mean_gauc,
            "elapsed_sec": round(time.time() - t0, 2),
            "peak_vram_gb_rank0": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3),
            "val_history": history,
        }
        (ckpt_dir / "train_history.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"[LoRA] Training COMPLETE! {json.dumps(meta)}")

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

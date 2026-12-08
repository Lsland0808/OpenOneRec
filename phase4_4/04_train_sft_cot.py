import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phase4_4.modeling_domain_lora import (
    inject_domain_lora,
    save_domain_lora,
    set_trainable_domains,
)
from phase4_4.prompt_builder import format_qwen3_prompt
from phase4_4.sid_utils import SA_OFFSET, SID_BEGIN_ID, SID_END_ID, load_yaml


def is_sid_token_tensor(ids: torch.Tensor) -> torch.Tensor:
    # SID tokens are [151669..176246] (includes <s_a>, <s_b>, <s_c>, <|sid_begin|>, <|sid_end|>)
    return (ids >= SA_OFFSET) & (ids <= SID_END_ID)


def tokenize_sft_row(tokenizer, row: dict, max_seq_len: int):
    enable_thinking = bool(row["enable_thinking"])
    prompt_str = format_qwen3_prompt(
        row["system_prompt"], row["user_prompt"], enable_thinking=enable_thinking, assistant_response=None
    )
    resp_str = f"{row['assistant_response']}<|im_end|>\n"

    prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    resp_ids = tokenizer.encode(resp_str, add_special_tokens=False)

    # Truncate prompt from the left if needed so response is never truncated
    max_prompt = max_seq_len - len(resp_ids)
    if max_prompt < 64:
        resp_ids = resp_ids[: max_seq_len - 64]
        max_prompt = 64
    if len(prompt_ids) > max_prompt:
        prompt_ids = prompt_ids[-max_prompt:]

    input_ids = prompt_ids + resp_ids
    labels = [-100] * len(prompt_ids) + resp_ids
    return input_ids, labels


def build_domain_batches(rows: List[dict], batch_size: int, rank: int, world_size: int, seed: int):
    rng = random.Random(seed)
    by_dom = {"video": [], "ad": []}
    for r in rows:
        by_dom[r["domain"]].append(r)

    batches = []
    for dom in ("video", "ad"):
        lst = by_dom[dom]
        rng.shuffle(lst)
        # Drop tail so every rank gets identical number of steps per domain (critical for DDP!)
        step_chunk = batch_size * world_size
        n_steps = len(lst) // step_chunk
        for s in range(n_steps):
            start = s * step_chunk + rank * batch_size
            batches.append((dom, lst[start : start + batch_size]))
    rng.shuffle(batches)
    return batches


def collate_batch(tokenizer, batch_rows: List[dict], max_seq_len: int, device: torch.device):
    pad_id = tokenizer.pad_token_id
    seqs, labs = [], []
    for r in batch_rows:
        ids, lab = tokenize_sft_row(tokenizer, r, max_seq_len)
        seqs.append(ids)
        labs.append(lab)
    max_len = max(len(x) for x in seqs)
    # Pad to multiple of 8 for V100 tensor cores
    max_len = ((max_len + 7) // 8) * 8
    bs = len(seqs)
    input_ids = torch.full((bs, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bs, max_len), dtype=torch.long)
    labels = torch.full((bs, max_len), -100, dtype=torch.long)
    for i, (ids, lab) in enumerate(zip(seqs, labs)):
        L = len(ids)
        input_ids[i, :L] = torch.tensor(ids, dtype=torch.long)
        attention_mask[i, :L] = 1
        labels[i, :L] = torch.tensor(lab, dtype=torch.long)
    return input_ids.to(device), attention_mask.to(device), labels.to(device)


def compute_weighted_sft_loss(raw_model, model_ddp, input_ids, attention_mask, labels, sid_loss_weight: float):
    # Forward through transformer backbone only, then project lm_head ONLY on supervised tokens!
    outputs = model_ddp(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
        output_hidden_states=False,
    )
    # Shift logits & labels
    shift_logits = outputs.logits[:, :-1, :]  # [B, T-1, V]
    shift_labels = labels[:, 1:]  # [B, T-1]

    valid_mask = shift_labels != -100
    if not valid_mask.any():
        return shift_logits.sum() * 0.0

    sel_logits = shift_logits[valid_mask].float()  # [N_sup, V] in fp32
    sel_labels = shift_labels[valid_mask]  # [N_sup]

    per_tok_loss = F.cross_entropy(sel_logits, sel_labels, reduction="none")
    weights = torch.ones_like(per_tok_loss)
    if sid_loss_weight != 1.0:
        sid_mask = is_sid_token_tensor(sel_labels)
        weights = torch.where(sid_mask, torch.full_like(weights, sid_loss_weight), weights)
    return (per_tok_loss * weights).sum() / weights.sum().clamp_min(1.0)


def main():
    parser = argparse.ArgumentParser(description="Phase 4-4 Stage 1 Domain-LoRA SFT (M1 / M2)")
    parser.add_argument("--config", default="phase4_4/config/sft_cot.yaml")
    parser.add_argument("--mode", choices=["non_think", "cot_mixed"], required=True)
    args = parser.parse_args()

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    sft_cfg = load_yaml(args.config)
    base_cfg = load_yaml(sft_cfg["base_config"])
    paths = base_cfg["paths"]
    lora_cfg = sft_cfg["lora"]
    tr_cfg = sft_cfg["train"]

    seed = int(tr_cfg["seed"])
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)

    data_file = (
        Path(paths["synthetic_cot_dir"]) / "sft_non_think_train.parquet"
        if args.mode == "non_think"
        else Path(paths["synthetic_cot_dir"]) / "filtered_cot_train.parquet"
    )
    save_dir = (
        Path(paths["checkpoints_dir"]) / "sft_non_think"
        if args.mode == "non_think"
        else Path(paths["checkpoints_dir"]) / "sft_cot_mixed"
    )

    if rank == 0:
        print(f"=== Stage 1 SFT mode={args.mode} | data={data_file} | save={save_dir} | world_size={world_size} ===")

    df = pd.read_parquet(data_file)
    rows = df.to_dict(orient="records")
    tokenizer = AutoTokenizer.from_pretrained(paths["model_dir"], trust_remote_code=True)

    model = AutoModelForCausalLM.from_pretrained(
        paths["model_dir"],
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
        trust_remote_code=True,
    ).to(device)

    inject_domain_lora(
        model,
        target_modules=lora_cfg["target_modules"],
        r=int(lora_cfg["r"]),
        alpha=int(lora_cfg["alpha"]),
        dropout=float(lora_cfg["dropout"]),
    )
    set_trainable_domains(model, ["shared", "video", "ad"])
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    model_ddp = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)

    trainable_params = [p for p in model_ddp.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=float(tr_cfg["learning_rate"]), weight_decay=float(tr_cfg["weight_decay"])
    )

    bs = int(tr_cfg["per_device_train_batch_size"])
    grad_accum = int(tr_cfg["gradient_accumulation_steps"])
    epochs = int(tr_cfg["epochs"])
    max_seq_len = int(tr_cfg["max_seq_length"])
    sid_w = float(tr_cfg["sid_loss_weight"])

    sample_batches = build_domain_batches(rows, bs, rank, world_size, seed=seed)
    steps_per_epoch = math.ceil(len(sample_batches) / grad_accum)
    total_opt_steps = steps_per_epoch * epochs
    warmup_steps = max(1, int(total_opt_steps * float(tr_cfg["warmup_ratio"])))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)

    if rank == 0:
        print(f"Rows={len(rows)} | micro_batches/epoch/rank={len(sample_batches)} | opt_steps={total_opt_steps} | warmup={warmup_steps}")

    torch.cuda.reset_peak_memory_stats(device)
    global_opt_step = 0
    t_start = time.time()

    for ep in range(epochs):
        batches = build_domain_batches(rows, bs, rank, world_size, seed=seed + ep)
        model_ddp.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        running_cnt = 0

        for step_idx, (dom, batch_rows) in enumerate(batches):
            model.set_domain(dom)
            input_ids, attn_mask, labels = collate_batch(tokenizer, batch_rows, max_seq_len, device)

            loss = compute_weighted_sft_loss(model, model_ddp, input_ids, attn_mask, labels, sid_loss_weight=sid_w)
            loss_scaled = loss / grad_accum
            scaler.scale(loss_scaled).backward()

            running_loss += float(loss.detach().item())
            running_cnt += 1

            is_update = ((step_idx + 1) % grad_accum == 0) or (step_idx + 1 == len(batches))
            if is_update:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, float(tr_cfg["max_grad_norm"]))
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_opt_step += 1

                if rank == 0 and (global_opt_step % int(tr_cfg["log_every"]) == 0 or global_opt_step == 1):
                    avg_l = running_loss / max(running_cnt, 1)
                    lr_now = scheduler.get_last_lr()[0]
                    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                    elapsed_m = (time.time() - t_start) / 60.0
                    print(
                        f"[SFT-{args.mode}] ep={ep+1}/{epochs} step={global_opt_step}/{total_opt_steps} "
                        f"loss={avg_l:.4f} lr={lr_now:.2e} vram={peak_gb:.2f}GB elapsed={elapsed_m:.1f}m",
                        flush=True,
                    )
                    running_loss = 0.0
                    running_cnt = 0

        dist.barrier()
        if rank == 0 and tr_cfg.get("save_every_epoch", True):
            save_domain_lora(model, save_dir)

    if rank == 0:
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        meta = {
            "mode": args.mode,
            "epochs": epochs,
            "total_opt_steps": total_opt_steps,
            "elapsed_min": round((time.time() - t_start) / 60.0, 2),
            "peak_vram_gb_rank0": round(peak_gb, 2),
        }
        (save_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"=== Finished SFT-{args.mode}: {meta} ===")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()

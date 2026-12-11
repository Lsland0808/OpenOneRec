import argparse
import json
import math
import time
from pathlib import Path

import pandas as pd
import torch
from peft import LoraConfig, get_peft_model
from torch.optim import AdamW
from transformers import get_cosine_schedule_with_warmup

from sid_utils import (
    load_config,
    load_model_v100,
    set_seed,
    sliced_ce_loss_fp32,
    truncate_prompt_ids_keep_tail,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="phase4_5/config.yaml")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    work_root = Path(cfg["work_root"])
    data_path = work_root / "data_ia" / ("ia_train_smoke.parquet" if args.smoke else "ia_train.parquet")
    ckpt_dir = work_root / "checkpoints" / ("stage1_ia_smoke" if args.smoke else "stage1_ia")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    s1 = cfg["stage1_ia"]
    max_seq_len = int(s1["max_seq_len"])
    grad_accum = 4 if args.smoke else int(s1["grad_accum"])
    epochs = 1 if args.smoke else int(s1["epochs"])
    lr = float(s1["lr"])
    chunk_size = int(cfg["v100"]["chunk_size_lm_head"])

    df = pd.read_parquet(data_path)
    if args.smoke:
        df = df.iloc[:64].reset_index(drop=True)

    device = torch.device("cuda:0")
    model, tokenizer = load_model_v100(cfg["model_path"], lora_dir=None, device="cuda:0")
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=int(cfg["lora"]["r"]),
        lora_alpha=int(cfg["lora"]["lora_alpha"]),
        lora_dropout=float(cfg["lora"]["lora_dropout"]),
        target_modules=list(cfg["lora"]["target_modules"]),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    for n, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()

    im_end_id = tokenizer.encode("<|im_end|>", add_special_tokens=False)[0]
    samples = []
    for _, row in df.iterrows():
        p_ids = tokenizer.encode(row["prompt"], add_special_tokens=False)
        t_ids = tokenizer.encode(row["target"], add_special_tokens=False) + [im_end_id]
        max_p = max(128, max_seq_len - len(t_ids))
        p_ids = truncate_prompt_ids_keep_tail(p_ids, max_p, prefix_keep=48)
        inp = p_ids + t_ids
        lbl = [-100] * len(p_ids) + t_ids
        samples.append((inp[:max_seq_len], lbl[:max_seq_len]))

    total_opt_steps = max(1, math.ceil(len(samples) * epochs / grad_accum))
    optimizer = AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=float(s1["weight_decay"]))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(total_opt_steps * float(s1["warmup_ratio"]))),
        num_training_steps=total_opt_steps,
    )

    model.train()
    t0 = time.time()
    opt_step = 0
    running_loss = 0.0
    optimizer.zero_grad()

    for ep in range(epochs):
        perm = torch.randperm(len(samples)).tolist()
        for step_i, idx in enumerate(perm, 1):
            inp, lbl = samples[idx]
            input_ids = torch.tensor([inp], dtype=torch.long, device=device)
            attn_mask = torch.ones_like(input_ids)
            labels = torch.tensor([lbl], dtype=torch.long, device=device)

            loss = sliced_ce_loss_fp32(model, input_ids, attn_mask, labels, chunk_size=chunk_size)
            (loss / grad_accum).backward()
            running_loss += float(loss.item())

            if step_i % grad_accum == 0 or step_i == len(samples):
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                opt_step += 1
                if opt_step == 1 or opt_step % 25 == 0 or opt_step == total_opt_steps:
                    avg_l = running_loss / min(grad_accum, step_i)
                    running_loss = 0.0
                    vram = torch.cuda.max_memory_allocated() / 1e9
                    el = (time.time() - t0) / 60.0
                    print(f"[Stage1-IA ep={ep} opt={opt_step}/{total_opt_steps}] loss={avg_l:.4f} lr={scheduler.get_last_lr()[0]:.2e} vram={vram:.2f}GB el={el:.1f}m", flush=True)
                else:
                    running_loss = 0.0

    model.save_pretrained(ckpt_dir)
    meta = {
        "stage": "stage1_ia",
        "smoke": args.smoke,
        "num_samples": len(samples),
        "opt_steps": opt_step,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    with open(ckpt_dir / "train_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[Stage1-IA] Saved T1 checkpoint to {ckpt_dir}: {meta}", flush=True)


if __name__ == "__main__":
    main()

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from sid_utils import (
    format_qwen3_think,
    load_config,
    load_model_v100,
    set_seed,
    sliced_ce_loss_fp32,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="phase4_5/config.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    work_root = Path(cfg["work_root"])
    out_dir = work_root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0")
    model, tokenizer = load_model_v100(cfg["model_path"], lora_dir=None, device="cuda:0")

    # 1. Verify critical token IDs
    checks = {
        "<think>": tokenizer.encode("<think>", add_special_tokens=False),
        "</think>": tokenizer.encode("</think>", add_special_tokens=False),
        "<|sid_begin|>": tokenizer.encode("<|sid_begin|>", add_special_tokens=False),
        "<|sid_end|>": tokenizer.encode("<|sid_end|>", add_special_tokens=False),
        "<s_a_0>": tokenizer.encode("<s_a_0>", add_special_tokens=False),
        "<s_b_0>": tokenizer.encode("<s_b_0>", add_special_tokens=False),
        "<s_c_0>": tokenizer.encode("<s_c_0>", add_special_tokens=False),
        "<|im_end|>": tokenizer.encode("<|im_end|>", add_special_tokens=False),
    }
    for k, v in checks.items():
        assert len(v) == 1, f"Expected single token for {k}, got {v}"

    # 2. Verify V100 FP16 forward & sliced_ce_loss_fp32 mathematical equivalence
    sample_text = format_qwen3_think(
        "你是推荐专家。",
        "用户历史：<|sid_begin|><s_a_10><s_b_20><s_c_30><|sid_end|>",
        "用户近期关注该主题<|sid_begin|><s_a_10><s_b_20><s_c_30><|sid_end|>，推测继续偏好相似内容。",
        "<|sid_begin|><s_a_11><s_b_21><s_c_31><|sid_end|>",
    )
    ids = tokenizer.encode(sample_text, add_special_tokens=False)
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    attn_mask = torch.ones_like(input_ids)
    labels = input_ids.clone()
    labels[:, : len(ids) // 2] = -100

    with torch.no_grad():
        loss_sliced = sliced_ce_loss_fp32(model, input_ids, attn_mask, labels, chunk_size=16)
        out_full = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
        shift_logits = out_full.logits[:, :-1, :].float()
        shift_labels = labels[:, 1:]
        loss_full = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
            ignore_index=-100,
        )
        diff = abs(float(loss_sliced.item()) - float(loss_full.item()))
        assert not torch.isnan(loss_sliced) and not torch.isinf(loss_sliced), "NaN/Inf in sliced loss!"
        assert diff < 1e-4, f"Sliced CE loss mismatch: diff={diff}"

    # 3. Verify Phase 2-2 shared token_meta & valid_sid_trie exist
    p22 = Path(cfg["phase2_2_outputs"])
    assert (p22 / "token_meta.json").exists(), "Missing Phase2_2 token_meta.json"
    assert (p22 / "valid_sid_trie.pt").exists(), "Missing Phase2_2 valid_sid_trie.pt"

    probe_report = {
        "model_path": cfg["model_path"],
        "token_checks": {k: v[0] for k, v in checks.items()},
        "sliced_ce_loss": float(loss_sliced.item()),
        "full_ce_loss": float(loss_full.item()),
        "abs_diff": diff,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
        "phase2_2_t0_track_a_exists": (p22 / "b5_zeroshot_track_a.json").exists(),
        "phase2_2_t0_track_b_exists": (p22 / "b5_zeroshot_track_b.json").exists(),
    }
    with open(out_dir / "probe_report.json", "w", encoding="utf-8") as f:
        json.dump(probe_report, f, indent=2, ensure_ascii=False)
    print("[Step 0] Probe PASSED:", json.dumps(probe_report, ensure_ascii=False))


if __name__ == "__main__":
    main()

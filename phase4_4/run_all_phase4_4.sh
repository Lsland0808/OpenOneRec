#!/usr/bin/env bash
set -euo pipefail

export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

source /root/venvs/phase4_4/bin/activate

ROOT="/root/lixuanlin/project2/Phase4-4"
REPO="$ROOT/OpenOneRec"
CKPT="$ROOT/checkpoints"
OUT="$ROOT/outputs"
LOGS="$ROOT/logs"
MASTER_LOG="$LOGS/run_all_master.log"

mkdir -p "$CKPT" "$OUT" "$LOGS"
cd "$REPO"

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$MASTER_LOG"
}

log "============================================================"
log "Phase 4-4 One-Click Pipeline Started (host=$(hostname))"
log "============================================================"

# 0) If an existing M1 SFT process is still finishing, wait for it cleanly
if pgrep -f "04_train_sft_cot.py.*non_think" >/dev/null 2>&1; then
    log "[WAIT] Existing M1 SFT process detected; waiting for it to finish..."
    while pgrep -f "04_train_sft_cot.py.*non_think" >/dev/null 2>&1; do
        sleep 20
    done
    log "[WAIT] Existing M1 SFT process finished."
fi

# 1) M0 Zero-shot baseline
if [ ! -f "$OUT/M0_zeroshot_eval.json" ]; then
    log "[STAGE 1] Running M0 Zero-shot eval..."
    python -u phase4_4/02_eval_zeroshot.py 2>&1 | tee "$LOGS/02_eval_zeroshot.log"
else
    log "[SKIP] M0_zeroshot_eval.json already exists."
fi

# 2) M1 Non-Thinking SFT + Eval
if [ ! -f "$CKPT/sft_non_think/train_meta.json" ]; then
    log "[STAGE 2a] Training M1 (sft_non_think)..."
    torchrun --nproc_per_node=2 phase4_4/04_train_sft_cot.py \
        --config phase4_4/config/sft_cot.yaml \
        --mode non_think 2>&1 | tee "$LOGS/04_sft_M1_non_think.log"
else
    log "[SKIP] M1 checkpoint already complete."
fi

if [ ! -f "$OUT/M1_sft_non_think_eval.json" ]; then
    log "[STAGE 2b] Evaluating M1 (/no_think)..."
    torchrun --nproc_per_node=2 phase4_4/06_infer_and_eval.py \
        --exp_name M1_sft_non_think \
        --lora_dir "$CKPT/sft_non_think" \
        --out_json "$OUT/M1_sft_non_think_eval.json" 2>&1 | tee "$LOGS/eval_M1_non_think.log"
else
    log "[SKIP] M1_sft_non_think_eval.json already exists."
fi

# 3) M2 Mixed CoT SFT + Eval (/no_think & /think)
if [ ! -f "$CKPT/sft_cot_mixed/train_meta.json" ]; then
    log "[STAGE 3a] Training M2 (sft_cot_mixed)..."
    torchrun --nproc_per_node=2 phase4_4/04_train_sft_cot.py \
        --config phase4_4/config/sft_cot.yaml \
        --mode cot_mixed 2>&1 | tee "$LOGS/04_sft_M2_cot_mixed.log"
else
    log "[SKIP] M2 checkpoint already complete."
fi

if [ ! -f "$OUT/M2_sft_cot_nothink_eval.json" ]; then
    log "[STAGE 3b] Evaluating M2 (/no_think)..."
    torchrun --nproc_per_node=2 phase4_4/06_infer_and_eval.py \
        --exp_name M2_sft_cot_nothink \
        --lora_dir "$CKPT/sft_cot_mixed" \
        --out_json "$OUT/M2_sft_cot_nothink_eval.json" 2>&1 | tee "$LOGS/eval_M2_nothink.log"
else
    log "[SKIP] M2_sft_cot_nothink_eval.json already exists."
fi

if [ ! -f "$OUT/M2_sft_cot_think_eval.json" ]; then
    log "[STAGE 3c] Evaluating M2 (/think)..."
    torchrun --nproc_per_node=2 phase4_4/06_infer_and_eval.py \
        --exp_name M2_sft_cot_think \
        --lora_dir "$CKPT/sft_cot_mixed" \
        --enable_thinking \
        --out_json "$OUT/M2_sft_cot_think_eval.json" 2>&1 | tee "$LOGS/eval_M2_think.log"
else
    log "[SKIP] M2_sft_cot_think_eval.json already exists."
fi

# 4) M3a (Video) & M3b (Ad) Specialize GRPO in parallel on GPU 0 & GPU 1
NEED_M3A=0
NEED_M3B=0
[ ! -f "$CKPT/rft_spec_video/train_meta.json" ] && NEED_M3A=1
[ ! -f "$CKPT/rft_spec_ad/train_meta.json" ] && NEED_M3B=1

if [ "$NEED_M3A" -eq 1 ] || [ "$NEED_M3B" -eq 1 ]; then
    log "[STAGE 4a] Running Specialize GRPO in parallel (M3a GPU0=$NEED_M3A, M3b GPU1=$NEED_M3B)..."
    PIDS=()
    if [ "$NEED_M3A" -eq 1 ]; then
        CUDA_VISIBLE_DEVICES=0 python -u phase4_4/05_train_rft_grpo.py \
            --config phase4_4/config/rft_grpo.yaml \
            --stage specialize --domain video \
            --init_lora "$CKPT/sft_cot_mixed" \
            --save_dir "$CKPT/rft_spec_video" > "$LOGS/05_grpo_M3a_video.log" 2>&1 &
        PIDS+=($!)
    fi
    if [ "$NEED_M3B" -eq 1 ]; then
        CUDA_VISIBLE_DEVICES=1 python -u phase4_4/05_train_rft_grpo.py \
            --config phase4_4/config/rft_grpo.yaml \
            --stage specialize --domain ad \
            --init_lora "$CKPT/sft_cot_mixed" \
            --save_dir "$CKPT/rft_spec_ad" > "$LOGS/05_grpo_M3b_ad.log" 2>&1 &
        PIDS+=($!)
    fi
    for pid in "${PIDS[@]}"; do
        wait "$pid"
    done
    log "[STAGE 4a] Specialize GRPO M3a & M3b completed."
else
    log "[SKIP] M3a & M3b checkpoints already complete."
fi

if [ ! -f "$OUT/M3_specialize_think_eval.json" ]; then
    log "[STAGE 4b] Evaluating M3a/M3b (/think)..."
    torchrun --nproc_per_node=2 phase4_4/06_infer_and_eval.py \
        --exp_name M3_specialize_think \
        --lora_dir "$CKPT/rft_spec_video" \
        --video_lora_dir "$CKPT/rft_spec_video" \
        --ad_lora_dir "$CKPT/rft_spec_ad" \
        --enable_thinking \
        --out_json "$OUT/M3_specialize_think_eval.json" 2>&1 | tee "$LOGS/eval_M3_think.log"
else
    log "[SKIP] M3_specialize_think_eval.json already exists."
fi

# 5) M4 Unify RFT + DPO (with 20% /no_think replay) + Eval (/no_think & /think)
if [ ! -f "$CKPT/rft_unified/train_meta.json" ]; then
    log "[STAGE 5a] Training M4 (Unify RFT+DPO + 20% /no_think replay)..."
    CUDA_VISIBLE_DEVICES=0 python -u phase4_4/05_train_rft_grpo.py \
        --config phase4_4/config/rft_grpo.yaml \
        --stage unify \
        --init_lora "$CKPT/sft_cot_mixed" \
        --m3_video_lora "$CKPT/rft_spec_video" \
        --m3_ad_lora "$CKPT/rft_spec_ad" \
        --save_dir "$CKPT/rft_unified" 2>&1 | tee "$LOGS/05_unify_M4.log"
else
    log "[SKIP] M4 checkpoint already complete."
fi

if [ ! -f "$OUT/M4_rft_unified_nothink_eval.json" ]; then
    log "[STAGE 5b] Evaluating M4 (/no_think)..."
    torchrun --nproc_per_node=2 phase4_4/06_infer_and_eval.py \
        --exp_name M4_rft_unified_nothink \
        --lora_dir "$CKPT/rft_unified" \
        --out_json "$OUT/M4_rft_unified_nothink_eval.json" 2>&1 | tee "$LOGS/eval_M4_nothink.log"
else
    log "[SKIP] M4_rft_unified_nothink_eval.json already exists."
fi

if [ ! -f "$OUT/M4_rft_unified_think_eval.json" ]; then
    log "[STAGE 5c] Evaluating M4 (/think)..."
    torchrun --nproc_per_node=2 phase4_4/06_infer_and_eval.py \
        --exp_name M4_rft_unified_think \
        --lora_dir "$CKPT/rft_unified" \
        --enable_thinking \
        --out_json "$OUT/M4_rft_unified_think_eval.json" 2>&1 | tee "$LOGS/eval_M4_think.log"
else
    log "[SKIP] M4_rft_unified_think_eval.json already exists."
fi

# 6) M5a Cross-domain ablation (drop hist_longview_video_list for Ad at inference)
if [ ! -f "$OUT/M5a_drop_longview_eval.json" ]; then
    log "[STAGE 6] Evaluating M5a (M4 /think without Ad longview bridge)..."
    torchrun --nproc_per_node=2 phase4_4/06_infer_and_eval.py \
        --exp_name M5a_drop_longview \
        --lora_dir "$CKPT/rft_unified" \
        --enable_thinking \
        --drop_longview_for_ad \
        --skip_track_b \
        --out_json "$OUT/M5a_drop_longview_eval.json" 2>&1 | tee "$LOGS/eval_M5a_drop_longview.log"
else
    log "[SKIP] M5a_drop_longview_eval.json already exists."
fi

# 7) M5b Retrain Specialize-then-Unify RL with lambda_neg=0.0 + Eval
NEED_M5V=0
NEED_M5A=0
[ ! -f "$CKPT/rft_spec_video_no_neg/train_meta.json" ] && NEED_M5V=1
[ ! -f "$CKPT/rft_spec_ad_no_neg/train_meta.json" ] && NEED_M5A=1

if [ "$NEED_M5V" -eq 1 ] || [ "$NEED_M5A" -eq 1 ]; then
    log "[STAGE 7a] Training M5b Specialize GRPO (lambda_neg=0.0) in parallel..."
    PIDS=()
    if [ "$NEED_M5V" -eq 1 ]; then
        CUDA_VISIBLE_DEVICES=0 python -u phase4_4/05_train_rft_grpo.py \
            --config phase4_4/config/rft_grpo.yaml \
            --stage specialize --domain video \
            --lambda_neg 0.0 \
            --init_lora "$CKPT/sft_cot_mixed" \
            --save_dir "$CKPT/rft_spec_video_no_neg" > "$LOGS/05_grpo_M5b_video.log" 2>&1 &
        PIDS+=($!)
    fi
    if [ "$NEED_M5A" -eq 1 ]; then
        CUDA_VISIBLE_DEVICES=1 python -u phase4_4/05_train_rft_grpo.py \
            --config phase4_4/config/rft_grpo.yaml \
            --stage specialize --domain ad \
            --lambda_neg 0.0 \
            --init_lora "$CKPT/sft_cot_mixed" \
            --save_dir "$CKPT/rft_spec_ad_no_neg" > "$LOGS/05_grpo_M5b_ad.log" 2>&1 &
        PIDS+=($!)
    fi
    for pid in "${PIDS[@]}"; do
        wait "$pid"
    done
    log "[STAGE 7a] M5b Specialize completed."
else
    log "[SKIP] M5b Specialize checkpoints already complete."
fi

if [ ! -f "$CKPT/rft_unified_no_neg/train_meta.json" ]; then
    log "[STAGE 7b] Training M5b Unify RFT+DPO (lambda_neg=0.0)..."
    CUDA_VISIBLE_DEVICES=0 python -u phase4_4/05_train_rft_grpo.py \
        --config phase4_4/config/rft_grpo.yaml \
        --stage unify \
        --lambda_neg 0.0 \
        --init_lora "$CKPT/sft_cot_mixed" \
        --m3_video_lora "$CKPT/rft_spec_video_no_neg" \
        --m3_ad_lora "$CKPT/rft_spec_ad_no_neg" \
        --save_dir "$CKPT/rft_unified_no_neg" 2>&1 | tee "$LOGS/05_unify_M5b.log"
else
    log "[SKIP] M5b Unify checkpoint already complete."
fi

if [ ! -f "$OUT/M5b_no_neg_penalty_eval.json" ]; then
    log "[STAGE 7c] Evaluating M5b (/think)..."
    torchrun --nproc_per_node=2 phase4_4/06_infer_and_eval.py \
        --exp_name M5b_no_neg_penalty \
        --lora_dir "$CKPT/rft_unified_no_neg" \
        --enable_thinking \
        --out_json "$OUT/M5b_no_neg_penalty_eval.json" 2>&1 | tee "$LOGS/eval_M5b_no_neg.log"
else
    log "[SKIP] M5b_no_neg_penalty_eval.json already exists."
fi

# 8) Final Ablation Summary
log "[STAGE 8] Generating final ablation summary..."
python -u phase4_4/07_summarize_ablations.py 2>&1 | tee "$LOGS/07_summarize_ablations.log"

log "============================================================"
log "ALL PHASE 4-4 EXPERIMENTS COMPLETED SUCCESSFULLY!"
log "Summary: $OUT/ablation_summary.md"
log "============================================================"

#!/usr/bin/env bash
set -euo pipefail

REPO="/root/lixuanlin/project2/Phase2_2/OpenOneRec"
OUT="/root/lixuanlin/project2/Phase2_2"
if [ -x "/root/venvs/phase2_2/bin/python" ]; then
  VENV_BIN="/root/venvs/phase2_2/bin"
else
  VENV_BIN="/root/venvs/phase4_4/bin"
fi
PY="${VENV_BIN}/python"
TORCHRUN="${VENV_BIN}/torchrun"
LOG_DIR="${OUT}/logs"
mkdir -p "${LOG_DIR}" "${OUT}/outputs" "${OUT}/checkpoints"

NGPU=$(nvidia-smi -L | wc -l)
if [ "${NGPU}" -ge 2 ]; then
  export CUDA_VISIBLE_DEVICES=0,1
  NPROC=2
else
  export CUDA_VISIBLE_DEVICES=0
  NPROC=1
fi
export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG=WARN

run_dist() {
  local port=$1
  shift
  if [ "${NPROC}" -gt 1 ]; then
    ${TORCHRUN} --nproc_per_node="${NPROC}" --master_port="${port}" "$@"
  else
    ${PY} "$@"
  fi
}

cd "${REPO}"

echo "============================================================"
echo "[Phase 2-2] Start at $(date '+%F %T') on $(hostname) (NPROC=${NPROC}, VENV=${VENV_BIN})"
echo "============================================================"

# Step 1: Probe & Build Trie (Skip if already built & verified)
if [ ! -f "${OUT}/outputs/token_meta.json" ] || [ ! -f "${OUT}/outputs/valid_sid_trie.pt" ]; then
  echo "[Step 1] Running 01_probe_and_build_trie.py ..."
  ${PY} phase2_2/01_probe_and_build_trie.py 2>&1 | tee "${LOG_DIR}/01_probe.log"
else
  echo "[Step 1] Skip 01_probe_and_build_trie.py (assets exist)"
fi

# Step 2: B5-ZeroShot Track B 2k fast anchor check
if [ ! -f "${OUT}/outputs/b5_zeroshot_track_b_2k.json" ]; then
  echo "[Step 2] Running B5-ZeroShot Track B 2k fast anchor check ..."
  run_dist 29621 phase2_2/02_eval_track_b_ddp.py \
    --exp_name b5_zeroshot \
    --tasks video,ad,label_pred \
    --max_samples 2000 \
    --resume \
    --output_json "${OUT}/outputs/b5_zeroshot_track_b_2k.json" \
    2>&1 | tee "${LOG_DIR}/02_b5_zeroshot_tb_2k.log"
else
  echo "[Step 2] Skip B5-ZeroShot Track B 2k (done)"
fi

# Step 3: B5-ZeroShot Track A v2 Full (video_val/test + ad_val/test)
if [ ! -f "${OUT}/outputs/b5_zeroshot_track_a.json" ]; then
  echo "[Step 3] Running B5-ZeroShot Track A v2 Full ..."
  run_dist 29622 phase2_2/03_eval_track_a_ddp.py \
    --exp_name b5_zeroshot \
    --splits video_val,video_test,ad_val,ad_test \
    --max_queries 0 \
    --resume \
    --output_json "${OUT}/outputs/b5_zeroshot_track_a.json" \
    2>&1 | tee "${LOG_DIR}/03_b5_zeroshot_ta_full.log"
else
  echo "[Step 3] Skip B5-ZeroShot Track A Full (done)"
fi

# Step 4: B5-ZeroShot Track B Full (resumes seamlessly from Step 2 2k cache!)
if [ ! -f "${OUT}/outputs/b5_zeroshot_track_b.json" ]; then
  echo "[Step 4] Running B5-ZeroShot Track B Full (resuming from 2k cache) ..."
  run_dist 29623 phase2_2/02_eval_track_b_ddp.py \
    --exp_name b5_zeroshot \
    --tasks video,ad,label_pred \
    --max_samples 0 \
    --resume \
    --output_json "${OUT}/outputs/b5_zeroshot_track_b.json" \
    2>&1 | tee "${LOG_DIR}/04_b5_zeroshot_tb_full.log"
else
  echo "[Step 4] Skip B5-ZeroShot Track B Full (done)"
fi

# Step 5: B5-Standard-LoRA Training (1 epoch, effective_bs=64)
if [ ! -f "${OUT}/checkpoints/standard_lora/train_history.json" ]; then
  echo "[Step 5] Training B5-Standard-LoRA (NPROC=${NPROC}) ..."
  run_dist 29624 phase2_2/04_train_standard_lora.py \
    2>&1 | tee "${LOG_DIR}/05_train_standard_lora.log"
else
  echo "[Step 5] Skip B5-Standard-LoRA training (done)"
fi

LORA_DIR="${OUT}/checkpoints/standard_lora/best_lora"
if [ ! -d "${LORA_DIR}" ]; then
  LORA_DIR="${OUT}/checkpoints/standard_lora/final_lora"
fi

# Step 6: B5-Standard-LoRA Track A v2 Full
if [ ! -f "${OUT}/outputs/b5_standard_lora_track_a.json" ]; then
  echo "[Step 6] Running B5-Standard-LoRA Track A v2 Full (lora=${LORA_DIR}) ..."
  run_dist 29625 phase2_2/03_eval_track_a_ddp.py \
    --exp_name b5_standard_lora \
    --lora_dir "${LORA_DIR}" \
    --splits video_val,video_test,ad_val,ad_test \
    --max_queries 0 \
    --resume \
    --output_json "${OUT}/outputs/b5_standard_lora_track_a.json" \
    2>&1 | tee "${LOG_DIR}/06_b5_lora_ta_full.log"
else
  echo "[Step 6] Skip B5-Standard-LoRA Track A Full (done)"
fi

# Step 7: B5-Standard-LoRA Track B Full
if [ ! -f "${OUT}/outputs/b5_standard_lora_track_b.json" ]; then
  echo "[Step 7] Running B5-Standard-LoRA Track B Full (lora=${LORA_DIR}) ..."
  run_dist 29626 phase2_2/02_eval_track_b_ddp.py \
    --exp_name b5_standard_lora \
    --lora_dir "${LORA_DIR}" \
    --tasks video,ad,label_pred \
    --max_samples 0 \
    --resume \
    --output_json "${OUT}/outputs/b5_standard_lora_track_b.json" \
    2>&1 | tee "${LOG_DIR}/07_b5_lora_tb_full.log"
else
  echo "[Step 7] Skip B5-Standard-LoRA Track B Full (done)"
fi

# Step 8: Summarize
echo "[Step 8] Summarizing Phase 2-2 results ..."
${PY} phase2_2/05_summarize_phase2_2.py 2>&1 | tee "${LOG_DIR}/08_summarize.log"

echo "============================================================"
echo "[Phase 2-2] ALL DONE at $(date '+%F %T')"
echo "============================================================"

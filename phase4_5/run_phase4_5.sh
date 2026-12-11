#!/usr/bin/env bash
set -euo pipefail

SMOKE_FLAG=""
SFX=""
WAIT_FOR_PHASE2_2="${WAIT_FOR_PHASE2_2:-1}"
if [[ "${1:-}" == "--smoke" ]]; then
    SMOKE_FLAG="--smoke"
    SFX="_smoke"
    WAIT_FOR_PHASE2_2=0
fi

REPO_DIR="/root/lixuanlin/project2/Phase4-5/OpenOneRec"
WORK_ROOT="/root/lixuanlin/project2/Phase4-5"
PYTHON="/root/venvs/phase2_2/bin/python"
CFG="phase4_5/config.yaml"
LOG_FILE="${WORK_ROOT}/logs/phase4_5_master${SFX}.log"

mkdir -p "${WORK_ROOT}/logs"
cd "${REPO_DIR}"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=0

exec > >(tee -a "${LOG_FILE}") 2>&1

echo "============================================================"
echo "[Phase 4-5] Launcher started at $(date) | mode=${SMOKE_FLAG:-FULL}"
echo "============================================================"

if [[ "${WAIT_FOR_PHASE2_2}" == "1" ]]; then
    echo ">>> [Auto-Wait] Waiting for Phase 2-2 to finish and GPU 0 VRAM to be free (< 2000 MiB)..."
    WAIT_MIN=0
    while true; do
        P22_PIDS=$(pgrep -f "phase2_2" || true)
        GPU_USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 | tr -d ' ')
        if [[ -z "${P22_PIDS}" && "${GPU_USED}" -lt 2000 ]]; then
            echo ">>> [Auto-Wait] Phase 2-2 finished & GPU 0 free (${GPU_USED} MiB used) at $(date)! Starting Phase 4-5 in 15s..."
            sleep 15
            break
        fi
        if (( WAIT_MIN % 15 == 0 )); then
            echo "[Auto-Wait $(date '+%Y-%m-%d %H:%M:%S')] Still waiting (${WAIT_MIN}m elapsed) | phase2_2_running=$( [[ -n "${P22_PIDS}" ]] && echo yes || echo no ) | GPU0_used=${GPU_USED}MiB"
        fi
        sleep 60
        WAIT_MIN=$((WAIT_MIN + 1))
    done
fi

# Step 0: Probe & Sliced Loss Equivalence
if [[ ! -f "${WORK_ROOT}/outputs/probe_report.json" ]]; then
    echo ">>> [Step 0] Running 01_probe_and_base.py ..."
    ${PYTHON} phase4_5/01_probe_and_base.py --config "${CFG}"
else
    echo ">>> [Step 0] probe_report.json exists, skipping."
fi

# Step 0b: Paired T0 Baseline Eval
if [[ ! -f "${WORK_ROOT}/outputs/eval_T0${SFX}.json" ]]; then
    echo ">>> [Step 0b] Evaluating T0 (Base OneRec-1.7B-pro) ..."
    ${PYTHON} phase4_5/07_eval_online_and_think_ahead.py --config "${CFG}" --exp T0 ${SMOKE_FLAG}
else
    echo ">>> [Step 0b] eval_T0${SFX}.json exists, skipping."
fi

# Step 1a: Build Stage 1 (+IA) Data
if [[ ! -f "${WORK_ROOT}/data_ia/ia_train${SFX}.parquet" ]]; then
    echo ">>> [Step 1a] Building Stage 1 (+IA) dataset ..."
    ${PYTHON} phase4_5/02_build_ia_data.py --config "${CFG}" ${SMOKE_FLAG}
else
    echo ">>> [Step 1a] ia_train${SFX}.parquet exists, skipping."
fi

# Step 1b: Train Stage 1 (+IA) -> T1
if [[ ! -f "${WORK_ROOT}/checkpoints/stage1_ia${SFX}/train_meta.json" ]]; then
    echo ">>> [Step 1b] Training Stage 1 (+IA) -> T1 ..."
    ${PYTHON} phase4_5/03_train_stage1_ia.py --config "${CFG}" ${SMOKE_FLAG}
else
    echo ">>> [Step 1b] stage1_ia${SFX} exists, skipping."
fi

# Eval T1
if [[ ! -f "${WORK_ROOT}/outputs/eval_T1${SFX}.json" ]]; then
    echo ">>> [Eval T1] Evaluating T1 (+IA) ..."
    ${PYTHON} phase4_5/07_eval_online_and_think_ahead.py --config "${CFG}" --exp T1 ${SMOKE_FLAG}
fi

# Step 2a: Bootstrap Pruned-Context CoT + Dual Filter
if [[ ! -f "${WORK_ROOT}/data_ra/filtered_ra_train${SFX}.parquet" ]]; then
    echo ">>> [Step 2a] Bootstrapping Pruned-Context CoT & Rejection Sampling ..."
    ${PYTHON} phase4_5/04_bootstrap_ra_cot.py --config "${CFG}" ${SMOKE_FLAG}
else
    echo ">>> [Step 2a] filtered_ra_train${SFX}.parquet exists, skipping."
fi

# Step 2b: Train Stage 2 (+RA) Pure-SID Noisy Sequence Distillation -> T2
if [[ ! -f "${WORK_ROOT}/checkpoints/stage2_ra${SFX}/train_meta.json" ]]; then
    echo ">>> [Step 2b] Training Stage 2 (+RA) -> T2 ..."
    ${PYTHON} phase4_5/05_train_stage2_ra.py --config "${CFG}" ${SMOKE_FLAG}
else
    echo ">>> [Step 2b] stage2_ra${SFX} exists, skipping."
fi

# Eval T2
if [[ ! -f "${WORK_ROOT}/outputs/eval_T2${SFX}.json" ]]; then
    echo ">>> [Eval T2] Evaluating T2 (+IA+RA Online CoT) ..."
    ${PYTHON} phase4_5/07_eval_online_and_think_ahead.py --config "${CFG}" --exp T2 ${SMOKE_FLAG}
fi

# Step 3a: Train Stage 3 (+RL) Rollout-Beam GRPO -> T3
if [[ ! -f "${WORK_ROOT}/checkpoints/t3_rollout_beam${SFX}/train_meta.json" ]]; then
    echo ">>> [Step 3a] Training Stage 3 (+RL Rollout-Beam GRPO) -> T3 ..."
    ${PYTHON} phase4_5/06_train_stage3_grpo.py --config "${CFG}" --reward_mode rollout_beam ${SMOKE_FLAG}
else
    echo ">>> [Step 3a] t3_rollout_beam${SFX} exists, skipping."
fi

# Eval T3
if [[ ! -f "${WORK_ROOT}/outputs/eval_T3${SFX}.json" ]]; then
    echo ">>> [Eval T3] Evaluating T3 (+IA+RA+RL Online CoT) ..."
    ${PYTHON} phase4_5/07_eval_online_and_think_ahead.py --config "${CFG}" --exp T3 ${SMOKE_FLAG}
fi

# Step 3b: Reward Ablation Pass Reward GRPO -> T3_pass
if [[ ! -f "${WORK_ROOT}/checkpoints/t3_pass_reward${SFX}/train_meta.json" ]]; then
    echo ">>> [Step 3b] Training Stage 3 Reward Ablation (Pass Reward) -> T3_pass ..."
    ${PYTHON} phase4_5/06_train_stage3_grpo.py --config "${CFG}" --reward_mode pass_reward ${SMOKE_FLAG}
else
    echo ">>> [Step 3b] t3_pass_reward${SFX} exists, skipping."
fi

# Eval T3_pass
if [[ ! -f "${WORK_ROOT}/outputs/eval_T3_pass${SFX}.json" ]]; then
    echo ">>> [Eval T3_pass] Evaluating T3_pass ..."
    ${PYTHON} phase4_5/07_eval_online_and_think_ahead.py --config "${CFG}" --exp T3_pass ${SMOKE_FLAG}
fi

# Step 4a: Think-Ahead Two-Stage Decoupled Deployment -> T4
if [[ ! -f "${WORK_ROOT}/outputs/eval_T4${SFX}.json" ]]; then
    echo ">>> [Step 4a] Evaluating T4 (Think-Ahead Decoupled Deployment) ..."
    ${PYTHON} phase4_5/07_eval_online_and_think_ahead.py --config "${CFG}" --exp T4 ${SMOKE_FLAG}
fi

# Step 4b: Figure 5 Reasoning Faithfulness Diagnostic
if [[ ! -f "${WORK_ROOT}/outputs/faithfulness_diag${SFX}.json" ]]; then
    echo ">>> [Step 4b] Running Figure 5 Faithfulness Diagnostic ..."
    ${PYTHON} phase4_5/08_diag_faithfulness.py --config "${CFG}" ${SMOKE_FLAG}
fi

# Step 5: Summarize All Results
echo ">>> [Step 5] Summarizing Phase 4-5 results ..."
${PYTHON} phase4_5/09_summarize_phase4_5.py --config "${CFG}" ${SMOKE_FLAG}

echo "============================================================"
echo "[Phase 4-5] ALL DONE at $(date) | mode=${SMOKE_FLAG:-FULL}"
echo "============================================================"

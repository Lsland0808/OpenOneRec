#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="/root/lixuanlin/project2/Phase0/OpenOneRec"
PY="/root/miniconda3/envs/lcr-ser/bin/python"
MASTER_LOG="/root/lixuanlin/project2/Phase1_all_master.log"

mkdir -p /root/lixuanlin/project2/Phase1_1/{checkpoints,outputs,logs}
mkdir -p /root/lixuanlin/project2/Phase1_2/{checkpoints,outputs,logs}
mkdir -p /root/lixuanlin/project2/Phase1_3/{checkpoints,outputs,logs}

log_msg() {
  echo "[$(date "+%Y-%m-%d %H:%M:%S")] $1" | tee -a "${MASTER_LOG}"
}

run_step() {
  local name="$1"
  local logfile="$2"
  shift 2
  log_msg ">>> START: ${name} (log: ${logfile})"
  stdbuf -oL -eL "$@" 2>&1 | tee "${logfile}"
  log_msg "<<< DONE : ${name}"
}

cd "${REPO_DIR}"
log_msg "============================================================"
log_msg "Phase 1 All-in-One Pipeline (Track A v2, Tier-1) Started"
log_msg "Git branch: $(git rev-parse --abbrev-ref HEAD) @ $(git rev-parse --short HEAD)"
log_msg "============================================================"

# ------------------------------------------------------------
# Phase 1-1: SASRec (ID-only) Re-run on Track A v2
# ------------------------------------------------------------
for mode in video_only ad_only mixed_naive mixed_concat; do
  run_step "Phase1-1 SASRec train (${mode})" \
    "/root/lixuanlin/project2/Phase1_1/logs/v2_train_${mode}.log" \
    "${PY}" phase1_1/02_train_sasrec.py --mode "${mode}"
done

run_step "Phase1-1 SASRec eval & analyze" \
  "/root/lixuanlin/project2/Phase1_1/logs/v2_eval_all.log" \
  "${PY}" phase1_1/03_eval_and_analyze.py

run_step "Phase1-1 SASRec diag label_pred & OOV" \
  "/root/lixuanlin/project2/Phase1_1/logs/v2_diag_oov_lp.log" \
  "${PY}" phase1_1/04_diag_label_pred_and_oov.py

# ------------------------------------------------------------
# Phase 1-2: DIN + DCN-V2 (Tier-1)
# ------------------------------------------------------------
if [ ! -f /root/lixuanlin/project2/Phase1_2/outputs/train_item_stats.pt ]; then
  run_step "Phase1-2 prepare train stats" \
    "/root/lixuanlin/project2/Phase1_2/logs/01_prepare_stats.log" \
    "${PY}" phase1_2/01_prepare_stats.py
fi

for mode in video_only ad_only mixed_naive mixed_dual_din; do
  run_step "Phase1-2 DIN+DCN-V2 train (${mode})" \
    "/root/lixuanlin/project2/Phase1_2/logs/train_${mode}.log" \
    "${PY}" phase1_2/02_train_din_dcnv2.py --mode "${mode}"
done

run_step "Phase1-2 DIN+DCN-V2 eval & analyze" \
  "/root/lixuanlin/project2/Phase1_2/logs/eval_all.log" \
  "${PY}" phase1_2/03_eval_and_analyze.py

# ------------------------------------------------------------
# Phase 1-3: PLE + DIN (Tier-1 Multi-Domain)
# ------------------------------------------------------------
for mode in ple_single_din ple_dual_din; do
  run_step "Phase1-3 PLE+DIN train (${mode})" \
    "/root/lixuanlin/project2/Phase1_3/logs/train_${mode}.log" \
    "${PY}" phase1_3/02_train_ple_din.py --mode "${mode}"
done

run_step "Phase1-3 PLE+DIN eval & analyze" \
  "/root/lixuanlin/project2/Phase1_3/logs/eval_all.log" \
  "${PY}" phase1_3/03_eval_and_analyze.py

log_msg "============================================================"
log_msg "ALL PHASE 1 EXPERIMENTS COMPLETED SUCCESSFULLY!"
log_msg "============================================================"

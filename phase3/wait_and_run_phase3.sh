#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
root=/root/lixuanlin/project2/Phase3
mkdir -p "$root"/{.state,logs,outputs,checkpoints,cache,reports}
exec >>"$root/logs/queue.log" 2>&1
exec 9>"$root/.state/queue.lock"
flock -n 9 || { echo 'Phase 3 already queued'; exit 1; }
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
unset RANK WORLD_SIZE LOCAL_RANK
exec /root/venvs/phase4_4/bin/python -u phase3/handoff.py

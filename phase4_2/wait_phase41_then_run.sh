#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
root=/root/lixuanlin/project2/Phase4-2
prev=/root/lixuanlin/project2/Phase4-1
mkdir -p "$root"/{logs,outputs,checkpoints,cache}
exec 9>"$root/queue.lock"
flock -n 9 || exit 73
exec >>"$root/logs/master.log" 2>&1
export PATH=/root/venvs/phase2_2/bin:$PATH CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1
REV=$(git rev-parse HEAD)
export REV
stage=waiting_phase41
state() { python phase4_2/settings.py "$stage" "$1" "$2"; }
trap 'rc=$?; if ((rc)); then state failed "$rc"; fi' EXIT
echo "$(date -Is) $REV"
state waiting 0
exec 8<"$prev/queue.lock"
flock -x 8
stage=validate_phase41
state running 0
python phase4_2/settings.py gate
stage=waiting_gpu
state waiting 0
while true; do
    pids=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)
    [[ -z "$pids" ]] && break
    sleep 300
done
source phase4_2/run_phase4_2_all.sh
stage=all
state completed 0

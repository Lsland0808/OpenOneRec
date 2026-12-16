#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=/root/lixuanlin/project2/Phase4-1
tiger=/root/lixuanlin/project2/Phase2_1
mkdir -p "$root"/{assets,outputs,cache,logs}
exec 9>"$root/queue.lock"
flock -n 9 || exit 73
exec >>"$root/logs/master.log" 2>&1
export PATH=/root/venvs/phase2_2/bin:$PATH CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1
export REV=$(git rev-parse HEAD)
stage=waiting_tiger
trap 'rc=$?; if ((rc)); then python phase4_1/gate.py "$stage" failed "$rc"; fi' EXIT
echo "$(date -Is) $REV"
python phase4_1/gate.py "$stage" waiting 0
exec 8<"$tiger/queue.lock"
flock -x 8
stage=validate_tiger
python phase4_1/gate.py validate
stage=waiting_gpu
python phase4_1/gate.py "$stage" waiting 0
while true; do
  pids=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)
  [[ -z "$pids" ]] && break
  sleep 300
done
stage=phase4_1
python phase4_1/gate.py "$stage" running 0
bash phase4_1/run_phase4_1_all.sh
python phase4_1/gate.py all completed 0

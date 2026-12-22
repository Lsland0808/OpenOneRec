#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=/root/lixuanlin/project2/Phase4-3
mkdir -p "$root"/{logs,cache,outputs,checkpoints}
exec 9>"$root/queue.lock"
flock -n 9 || exit 73
exec >> "$root/logs/master.log" 2>&1
export PATH=/root/venvs/phase2_2/bin:$PATH CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1
REV=$(git rev-parse HEAD)
export REV
stage=preflight
trap 'rc=$?; echo "$(date -Is) EXIT $rc stage=$stage"' EXIT
echo "$(date -Is) START $REV"
git diff --quiet HEAD
[[ $(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits) -lt 500 ]]
[[ -z "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)" ]]
run() {
    stage=$1
    shift
    echo "$(date -Is) $stage"
    [[ $(git rev-parse HEAD) == "$REV" ]]
    python -u "phase4_3/$@" 2>&1 | tee -a "$root/logs/$stage.log"
}
run tests test_dpo.py
for d in video ad; do run replay_$d assess.py D0 "$d"; done
for g in D1 D2; do run smoke_$g dpo.py "$g" --smoke; done
for g in D1 D2; do
    run train_$g dpo.py "$g"
    for d in video ad; do run eval_${g}_$d assess.py "$g" "$d"; done
done
run summary assess.py report
stage=complete

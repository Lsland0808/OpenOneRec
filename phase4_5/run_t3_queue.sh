#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=/root/lixuanlin/project2/Phase4-5
py=/root/venvs/phase4_4/bin/python
export CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
exec 9>/tmp/project2-t3-biz-neg.lock
flock -n 9 || exit 1
exec > >(tee -a "$root/logs/t3_queue.log") 2>&1
stage=preflight
trap 'rc=$?; echo "$(date -Is) EXIT $rc stage=$stage"' EXIT
echo "$(date -Is) START $(git rev-parse HEAD)"
test -s "$root/data_rl/grpo_train.parquet"
test -s "$root/checkpoints/stage2_ra/adapter_model.safetensors"
for variant in biz neg_only; do
    if [[ -e "$root/checkpoints/t3_rollout_beam_$variant" || -e "$root/outputs/eval_T3_$variant.json" ]]; then
        echo "Existing artifacts for $variant; refusing overwrite"
        exit 1
    fi
done
for variant in biz neg_only; do
    stage="T3_${variant}_train"
    echo "$(date -Is) $stage"
    "$py" phase4_5/06_train_stage3_grpo.py --reward_mode "rollout_beam_$variant" 2>&1 | tee -a "$root/logs/$stage.log"
    "$py" phase4_5/check_t3.py train "$variant"
    stage="T3_${variant}_eval"
    echo "$(date -Is) $stage"
    "$py" phase4_5/07_eval_online_and_think_ahead.py --exp "T3_$variant" 2>&1 | tee -a "$root/logs/$stage.log"
    "$py" phase4_5/check_t3.py eval "$variant"
done
stage=summary
"$py" phase4_5/check_t3.py summary
stage=complete

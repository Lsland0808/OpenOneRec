#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=/root/lixuanlin/project2/Phase4-5
py=/root/venvs/phase4_4/bin/python
export CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
exec 9>/tmp/project2-t3-biz-neg.lock
flock -n 9 || exit 1
case "${1:-original}" in
    original) variants=(biz neg_only); log=t3_queue; summary=summary ;;
    ad-biz2025) variants=(ad_only biz_seed2025); log=t3_ad_biz2025_queue; summary=summary5 ;;
    paired2025) variants=(seed2025 ad_only_seed2025); log=t3_paired2025_queue; summary=summary7 ;;
    seed2026) variants=(seed2026 ad_only_seed2026 biz_seed2026); log=t3_seed2026_queue; summary=summary10 ;;
    *) exit 2 ;;
esac
exec > >(tee -a "$root/logs/$log.log") 2>&1
stage=preflight
trap 'rc=$?; echo "$(date -Is) EXIT $rc stage=$stage"' EXIT
echo "$(date -Is) START $(git rev-parse HEAD)"
if [[ $summary != summary ]]; then
    used=$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits)
    [[ $used =~ ^[0-9]+$ && $used -lt 500 ]]
    [[ -z "$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader)" ]]
    [[ ! -e "$root/outputs/t3_reward_${summary}.json" ]]
fi
test -s "$root/data_rl/grpo_train.parquet"
test -s "$root/checkpoints/stage2_ra/adapter_model.safetensors"
for variant in "${variants[@]}"; do
    [[ $summary != summary10 ]] || continue
    if [[ -e "$root/checkpoints/t3_rollout_beam_$variant" || -e "$root/outputs/eval_T3_$variant.json" ]]; then
        echo "Existing artifacts for $variant; refusing overwrite"
        exit 1
    fi
done
for variant in "${variants[@]}"; do
    stage="T3_${variant}_train"
    echo "$(date -Is) $stage"
    args=(--reward_mode "rollout_beam_$variant")
    if [[ $variant == *seed[0-9]* ]]; then
        mode=rollout_beam_$variant
        args=(--reward_mode "${mode%_seed*}" --train_seed "${variant##*seed}")
    fi
    if [[ ! -d "$root/checkpoints/t3_rollout_beam_$variant" ]]; then
        "$py" phase4_5/06_train_stage3_grpo.py "${args[@]}" 2>&1 | tee -a "$root/logs/$stage.log"
    fi
    "$py" phase4_5/check_t3.py train "$variant"
    stage="T3_${variant}_eval"
    echo "$(date -Is) $stage"
    if [[ ! -e "$root/outputs/eval_T3_$variant.json" ]]; then
        "$py" phase4_5/07_eval_online_and_think_ahead.py --exp "T3_$variant" 2>&1 | tee -a "$root/logs/$stage.log"
    fi
    "$py" phase4_5/check_t3.py eval "$variant"
done
stage=summary
"$py" phase4_5/check_t3.py "$summary"
stage=complete

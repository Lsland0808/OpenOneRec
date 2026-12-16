#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
export TIGER_ROOT="${TIGER_ROOT:-/root/lixuanlin/project2/Phase2_1}"
export PATH="${TIGER_ENV:-/root/miniconda3/envs/tiger}/bin:$PATH" OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
R="$TIGER_ROOT"
mkdir -p "$R"/{logs,checkpoints,assets,outputs}
exec 9>"$R/queue.lock"
flock -n 9 || exit 73
exec >>"$R/logs/master.log" 2>&1
revision=$(git rev-parse HEAD)
upstream=$(git -C phase2_1/upstream/tiger rev-parse HEAD)
stage=preflight
status() {
    printf '{"state":"%s","stage":"%s","exit_code":%d,"time":"%s","revision":"%s","upstream":"%s"}\n' "$1" "$stage" "$2" "$(date -Iseconds)" "$revision" "$upstream" > "$R/status.tmp"
    mv "$R/status.tmp" "$R/status.json"
    cat "$R/status.json"
}
trap 'rc=$?; if (( rc != 0 )); then status failed "$rc"; fi' EXIT
[[ ${1:-} == --resume ]]
[[ "$upstream" == 8ec51b32f985025d77fe4ecd2294525c0524db1d ]]
nvidia-smi
run_stage() {
    stage=$1
    local marker=$2 log=$3
    shift 3
    if [[ -s "$marker" ]]; then echo "skip $stage"; return; fi
    status running 0
    python -u "$@" 2>&1 | tee -a "$R/logs/$log.log"
    test -s "$marker"
    status completed 0
}
cd phase2_1
run_stage beauty "$R/outputs/upstream_reproduction.json" beauty run_beauty.py
run_stage assets "$R/assets/coverage.json" assets -c 'from recif.sid_mapping import build; build()'
for m in video_only ad_only mixed; do
    run_stage "${m}_train" "$R/checkpoints/$m/done.json" "$m" train.py "$m"
    run_stage "${m}_eval" "$R/outputs/$m.json" "$m" evaluate.py "$m"
done
stage=summary
status running 0
python -u summarize.py
stage=all
status completed 0

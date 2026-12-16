#!/usr/bin/env bash
# Run from tmux on zgc-v100-3. Keep migration checks separate from measured runs.
set -euo pipefail
cd "$(dirname "$0")/.."
export TIGER_ENV=/root/venvs/tiger CUDA_VISIBLE_DEVICES=0
export PATH="$TIGER_ENV/bin:$PATH" OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
root=/root/lixuanlin/project2/Phase2_1
test -x "$TIGER_ENV/bin/python"
test -s "$root/outputs/upstream_reproduction.json"
test "$(git -C phase2_1/upstream/tiger rev-parse HEAD)" = 8ec51b32f985025d77fe4ecd2294525c0524db1d
export TIGER_ROOT
TIGER_ROOT=$(mktemp -d "$root/../Phase2_1-smoke-v100-3.XXXXXXXX")
mkdir -p "$TIGER_ROOT"/{assets,outputs,checkpoints}
for f in mapping.npy codes.npy coverage.json; do
    test -s "$root/assets/$f"
    ln -s "$root/assets/$f" "$TIGER_ROOT/assets/$f"
done
exec >>"$root/logs/v100_3_preflight.log" 2>&1
echo "$(date -Is) $(git rev-parse HEAD) $TIGER_ROOT"
python -u - <<'PY'
import torch, transformers, json, os
from pathlib import Path
print(torch.__version__, transformers.__version__, torch.cuda.get_device_name())
assert torch.__version__.startswith("2.9.1") and transformers.__version__ == "4.50.3"
coverage = json.loads((Path(os.environ["TIGER_ROOT"]) / "assets/coverage.json").read_text())
assert coverage["video_test_covered"] == 38781 * 50
assert coverage["ad_test_covered"] == 27677 * 50
PY
python -u phase2_1/tests/parity.py
for mode in video_only ad_only mixed; do
    python -u phase2_1/train.py "$mode" --smoke
done
python -u phase2_1/evaluate.py mixed --smoke
test -s "$TIGER_ROOT/outputs/smoke_eval.json"
echo "$(date -Is) preflight passed"
export TIGER_ROOT="$root"
exec bash scripts/run_phase2_1_all.sh --resume

#!/usr/bin/env bash
# Dedicated single-GPU deployment. The v100-2 queue is separate.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
[[ $(hostname) == v100-09 && $(git rev-parse HEAD) == "${1:?expected commit required}" ]]
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
unset RANK WORLD_SIZE LOCAL_RANK
exec >>../logs/queue.log 2>&1
exec 9>>../.state/queue.lock
flock -n 9 || exit 1
exec /root/venvs/phase2_2/bin/python -u - <<'PY'
import sys, time
sys.path.insert(0, 'phase3')
import handoff as h
h.GPU = 'GPU-3e8da476-69eb-b891-9272-a666325bd93e'
def dedicated_wait():
    h.say('zgc-v100-3 checking dedicated GPU', h.GPU)
    while True:
        available = h.idle()
        time.sleep(30)
        if available and h.idle():
            return
h.wait = dedicated_wait
h.main()
PY

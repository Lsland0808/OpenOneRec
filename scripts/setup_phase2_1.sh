#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
git submodule update --init --recursive
test "$(git -C phase2_1/upstream/tiger rev-parse HEAD)" = 8ec51b32f985025d77fe4ecd2294525c0524db1d
env=/root/miniconda3/envs/tiger
if [[ ! -x $env/bin/python ]]; then
  /root/miniconda3/bin/conda create -y -n tiger --clone lcr-ser
fi
"$env/bin/python" -m pip install transformers==4.50.3 murmurhash tensorboard
"$env/bin/python" -c 'import torch, transformers, pyarrow, sklearn; from transformers import T5ForConditionalGeneration; assert torch.cuda.is_available(); print(torch.__version__,transformers.__version__,torch.cuda.get_device_name())'

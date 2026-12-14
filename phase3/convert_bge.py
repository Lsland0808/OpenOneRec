"""Run only with the local PyTorch 2.9 interpreter, CPU only."""

import sys
from pathlib import Path
import torch
from safetensors.torch import save_file

if __name__ == "__main__":
    src, out = map(Path, sys.argv[1:])
    assert tuple(map(int, torch.__version__.split(".")[:2])) >= (2, 6)
    weights = torch.load(src, map_location="cpu", weights_only=True, mmap=True)
    assert weights["embeddings.word_embeddings.weight"].shape == (250002, 1024)
    tmp = out.with_suffix(".partial")
    save_file(weights, str(tmp), metadata={"format": "pt"})
    tmp.replace(out)

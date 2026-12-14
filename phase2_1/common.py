import json, os, sys, time
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
UP = HERE / "upstream/tiger/tiger"
sys.path[:0] = [
    str(UP),
    str(HERE.parent / "phase0"),
    str(HERE.parent / "benchmarks/benchmark/tasks/v1_0/recommendation"),
]
ROOT = Path(os.getenv("TIGER_ROOT", "/root/lixuanlin/project2/Phase2_1"))
DATA = Path(os.getenv("RECIF_ROOT", "/root/lixuanlin/data/OpenOneRec-RecIF"))
P = DATA / "processed"
OUT = ROOT / "outputs"
ASSET = ROOT / "assets"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def save(path, model, opt, **meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(
        dict(
            model=model.state_dict(),
            opt=opt.state_dict(),
            rng=torch.get_rng_state(),
            gpu=torch.cuda.get_rng_state() if DEVICE == "cuda" else None,
            **meta
        ),
        tmp,
    )
    tmp.replace(path)


def restore(path, model, opt=None):
    s = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(s.pop("model"))
    if opt is not None:
        opt.load_state_dict(s.pop("opt"))
        torch.set_rng_state(s["rng"])
        if s["gpu"] is not None:
            torch.cuda.set_rng_state(s["gpu"])
    return s


def clock():
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    return time.monotonic()


CKROOT = ROOT / "checkpoints"

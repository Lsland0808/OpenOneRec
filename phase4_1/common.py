from pathlib import Path
import json, sys, yaml, os

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
CFG = yaml.safe_load((HERE / "config.yaml").read_text())
BASE = yaml.safe_load((HERE.parent / "phase2_2/config.yaml").read_text())
B = Path(BASE["output_root"])
R = B.parent / "Phase4-1"
D = Path(BASE["data_root"])
A = R / "assets"
O = R / "outputs"
LORA = B / "checkpoints/standard_lora/best_lora"
T = B.parent / "Phase2_1"


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def status(stage, state="running", code=0):
    write(
        R / "status.json",
        dict(stage=stage, state=state, exit_code=code, revision=os.environ.get("REV")),
    )

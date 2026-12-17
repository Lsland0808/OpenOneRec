import sys, os, json, yaml
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "phase4_1")]
from common import BASE, B, D, R as PREV, read, write, LORA

CFG = yaml.safe_load((HERE / "config.yaml").read_text())
ROOT = PREV.parent / "Phase4-2"
OUT = ROOT / "outputs"
CK = ROOT / "checkpoints"
REV = os.environ.get("REV", "dev")
DOMAINS = {"A1": ["video"], "A2": ["ad"], "A4": ["video", "ad"]}


def require(condition, msg):
    if not condition:
        raise RuntimeError(msg)


def gate(root=PREV):
    status = read(root / "status.json")
    require(
        (status["state"], status["stage"], status["exit_code"], status["revision"])
        == ("completed", "all", 0, CFG["parent_revision"]),
        status,
    )
    o = root / "outputs"
    summary = read(o / "phase4_1_results.json")
    selected = read(o / "selected_config.json")
    require(
        summary["revision"] == status["revision"]
        and (o / "phase4_1_summary.md").stat().st_size,
        "4-1 report",
    )
    for d, n, nt in [("video", 7753, 38781), ("ad", 5978, 27677)]:
        r = read(o / f"replay_{d}_val_{n}.json")
        require(
            r["requests"] == n
            and r["revision"] == status["revision"]
            and r["signature"] == summary["version"]
            and r["max_delta"] < 0.2
            and r["top1_agreement"] >= 0.97,
            r,
        )
        test = read(o / f"{d}_test_results.json")
        require(
            test == summary["domains"][d]
            and test["selected"] == selected[d]
            and test["test"]["num_samples"] == nt,
            d,
        )
    return selected


if __name__ == "__main__":
    if sys.argv[1] == "gate":
        write(OUT / "selected_config.json", gate())
    else:
        write(
            ROOT / "status.json",
            dict(
                stage=sys.argv[1],
                state=sys.argv[2],
                exit_code=int(sys.argv[3]),
                revision=REV,
            ),
        )

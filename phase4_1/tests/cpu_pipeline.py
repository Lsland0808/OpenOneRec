"""Synthetic CPU-only end-to-end test in the Phase 2-2 environment."""

import sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaluate as e
import summarize as s
import numpy as np, pandas as pd
from unittest.mock import patch


class Fake:
    def __init__(self, m, d, part):
        if part == "test":
            assert (e.O / "selected_config.json").is_file()
        self.d = d
        self.key = d + "_" + part
        self.y = np.eye(3, dtype=int)
        self.base = np.zeros((3, 3))
        self.q = pd.DataFrame(
            dict(
                uid=[1, 1, 2],
                pos_pid=[2, 3, 4],
                sample_id=[1, 2, 3],
                ad_hist_bucket=["cold_0", "sparse_1_5", "freq_gt5"],
            )
        )
        self.freq = self.y
        self.lp = -self.y

    def run(self, p, limit=None):
        return (self.base, self.y), dict(mean_ms=1, p50_ms=1, p99_ms=2)


with tempfile.TemporaryDirectory() as tmp:
    e.O = s.O = e.T = s.T = Path(tmp)
    e.version = "test"
    e.os.environ["REV"] = "test"
    e.Split = Fake
    e.status = lambda *args: None
    t = {d + "_a": dict(overall={"gauc": 0.5, "ndcg@10": 0.1}) for d in ["video", "ad"]}
    e.write(
        e.T / "outputs/phase2_1_results.json",
        {k: dict(metrics=t) for k in ["video_only", "ad_only", "mixed"]},
    )
    with patch.object(s.torch, "load", return_value=dict(idx2pid=[0, 1, 2, 3])):
        e.experiment(None)
    assert len(pd.read_csv(e.O / "validation_ablation.csv")) == 30
    assert len(pd.read_csv(e.O / "prior_alpha_search.csv")) == 98
    assert (e.O / "phase4_1_summary.md").is_file()
    print("pipeline OK")

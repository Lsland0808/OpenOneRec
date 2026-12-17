import unittest, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from candidate_trie import conditional
from prompts import feedback
from select_best import adjust, best, bootstrap, metrics
from gate import validate, write, CFG


class Test(unittest.TestCase):
    def test_trie(self):
        x = [(0, 1), (0, 2), (1, 3), (0, 1)]
        v = conditional(x, np.log([[0.2, 0.3], [0.2, 0.6], [0.4, 0.1], [0.2, 0.3]]))
        np.testing.assert_allclose(np.exp(v), [1 / 9, 2 / 9, 2 / 3, 1 / 9])

    def test_feedback(self):
        class Row(dict):
            hist_primary = [4, 6]

        r = Row(
            hist_longview=[1, 1],
            hist_like=[0, 0],
            hist_forward=[0, 0],
            hist_follow=[0, 0],
            hist_not_interested=[1, 0],
        )
        self.assertEqual(feedback(r), ([6], [4]))
        r["hist_like"] = []
        with self.assertRaises(AssertionError):
            feedback(r)

    def test_metrics(self):
        y = np.eye(2, dtype=int)
        x = np.ones_like(y)
        self.assertEqual(metrics(y, x)["gauc"], 0.5)
        self.assertEqual(metrics(y, x)["hr@1"], 0.5)
        self.assertIs(adjust(x, x, 0), x)
        self.assertEqual(bootstrap([1, 1], y, x, x, 10, 42)["gauc"]["ci95"], [0.0, 0.0])
        base = {"p": 0, "s": 0, "alpha": 0, "mean_ms": 2, "gauc": 0.7, "ndcg@10": 0.4}
        self.assertEqual(
            best(
                [base, dict(base, p=5, gauc=1), dict(base, p=1, gauc=0.7002, mean_ms=1)]
            )["p"],
            1,
        )

    def test_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = Path(tmp)
            write(r / "status.json", dict(state="running", stage="all", exit_code=0))
            with self.assertRaises(RuntimeError):
                validate(r)
            write(r / "status.json", dict(state="completed", stage="all", exit_code=0))
            with self.assertRaises(FileNotFoundError):
                validate(r)
            full = {}
            for mode in ["video_only", "ad_only", "mixed"]:
                done = dict(steps=10, best=0.1)
                m = {"label_pred": {"auc": 0.5}}
                for d in ["video", "ad"]:
                    n = CFG["sizes"][d + "_test"]
                    m[d + "_a"] = dict(
                        overall={"num_samples": n, "gauc": 0.5, "ndcg@10": 0.1}
                    )
                    m[d + "_b"] = dict(
                        samples=n, sid={"recall@32": 0.1}, pid={"recall@32": 0.1}
                    )
                full[mode] = dict(training=done, metrics=m)
                write(r / f"checkpoints/{mode}/done.json", done)
                write(r / f"outputs/{mode}.json", m)
            write(r / "outputs/phase2_1_results.json", full)
            (r / "outputs/phase2_1_summary.md").write_text("ok")
            validate(r)
            write(r / "outputs/ad_only.json", {})
            with self.assertRaises(AssertionError):
                validate(r)

    def test_duplicate_geometry(self):
        from unittest.mock import patch
        from scoring import score

        for count in (40, 41, 48, 49, 50):
            paths = [(0, i % count, 2, 3, 4) for i in range(50)]
            expected = np.arange(50, dtype=float)
            trie = conditional([p[1:4] for p in paths], np.zeros((50, 3)))
            with patch("scoring.forward", return_value=(expected, trie)) as run:
                ll, tr, chunk = score(None, [7], paths)
                run.assert_called_once_with(None, [7], paths, 10)
                self.assertEqual(chunk, 10)
                np.testing.assert_array_equal(ll, expected)
                np.testing.assert_allclose(np.exp(tr), 1 / count)

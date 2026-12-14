import tempfile, unittest
from pathlib import Path
import numpy as np
import torch
import data, train, report
from smoke import smoke
from handoff import wait
from objectives import metrics, temperature, nll
from eval_protocol import compute_ranking_metrics_for_group


class Checks(unittest.TestCase):
    def test_unaligned_feedback(self):
        row = dict(hist_pid=list(range(475)), target_pid=[700])
        row.update({k: [1] * 476 for k in data.FLAGS})
        clean = dict(row, hist_pid=list(range(476)))
        with self.assertWarnsRegex(RuntimeWarning, "history=475"):
            x, targets = data.pack([row, clean], 0, int, True)
        self.assertEqual(targets, [[700], [700]])
        self.assertEqual(x["h"][0].tolist(), list(range(375, 475)))
        self.assertFalse(x["f"][0].any())
        self.assertTrue(x["f"][1, 1].all())
        with self.assertWarns(RuntimeWarning):
            self.assertFalse(data.feedback(dict(clean, hist_like=None), 476).any())
        self.assertFalse(data.feedback({}, 475).any())

    def test_model(self):
        smoke()

    def test_wait(self):
        seq = iter(
            [("evolve", True, True), ("complete", True, False)]
            + [("complete", False, False)] * 4
        )
        free = iter([True, False, True, True])
        sleeps = []
        wait(lambda: next(seq), lambda: next(free), sleeps.append)
        self.assertEqual(sleeps, [300, 300, 30, 300, 30])
        for stage in ["failed", "evolve"]:
            with self.assertRaises(RuntimeError):
                wait(lambda: (stage, False, False))

    def test_eval(self):
        y = np.eye(12, dtype=int)
        z = np.random.default_rng(4).integers(-3, 4, y.shape).astype(float)
        ref = [compute_ranking_metrics_for_group(a, b) for a, b in zip(y, z)]
        for k, j in [("ndcg", "ndcg@10"), ("mrr", "mrr@10"), ("gauc", "gauc")]:
            self.assertAlmostEqual(metrics(y, z)[k], np.mean([r[j] for r in ref]))
        self.assertLessEqual(nll(y, z / temperature(y, z)), nll(y, z))

    def test_flow(self):
        train.DEVICE = "cpu"
        raw = data.Data.__new__(data.Data)
        raw.stats = {}
        for d in ("video", "ad"):
            raw.stats[d + "_pool_ids"] = torch.arange(2, 16)
            raw.stats[d + "_pop_cdf"] = torch.arange(1, 15) / 14
        raw.n = 16
        raw.targets = [[2 + i % 12] for i in range(24)]
        raw.train, _ = data.pack([dict(hist_primary=[3, 4])] * 24, 0, int)
        raw.train["d"][::2] = 1
        x = next(raw.batches(42))
        self.assertEqual(x["c"].shape, (24, 16))
        self.assertFalse((x["c"][:, 0:1] == x["c"][:, 1:]).any())
        y = np.zeros((24, 16), int)
        y[:, 0] = 1
        raw.ev = {
            d + "_val": dict(x=x, y=y, cal=np.arange(24) % 5 == 0)
            for d in ("video", "ad")
        }
        with tempfile.TemporaryDirectory() as td:
            model = train.Ranker(16, {})
            h = train.fit(model, raw, 42, {}, Path(td), 8)
            self.assertEqual(h, train.fit(model, raw, 42, {}, Path(td), 8))
        rows = {}

        def execute(name, cfg, seed, optional=False):
            v = dict(
                auc=0.5,
                gauc=0.5,
                ndcg=0.5,
                mrr=0.5,
                hr=0.5,
                slices={},
                raw={"ece": 0.1},
                scaled={"ece": 0.05},
                temperature=2.0,
            )
            r = dict(
                seed=seed,
                config=cfg,
                monitor=len(cfg),
                video=v,
                ad=v,
                key="x",
                track_b=dict(auc=0.5, coverage=0.6),
                latency=dict(p50=1.0),
            )
            rows[f"{name}_{seed}"] = r
            return r

        train.schedule(execute)
        with tempfile.TemporaryDirectory() as td:
            report.summarize(rows, Path(td))
            self.assertEqual(len(list(Path(td).glob("*"))), 5)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()

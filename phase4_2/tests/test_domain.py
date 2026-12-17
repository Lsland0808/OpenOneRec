import sys, tempfile, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from settings import CFG, gate, write
from dataset import batches
from modeling_domain_lora import inject_domain_lora, save_domain_lora, load_domain_lora


class TestDomain(unittest.TestCase):
    def test_routing(self):
        torch.manual_seed(42)
        model = torch.nn.Sequential(torch.nn.Linear(6, 4))
        x = torch.randn(3, 6)
        expected = model(x).detach()
        inject_domain_lora(model, ["0"], r=2, alpha=4, dropout=0)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad])
        for d, other in [("video", "ad"), ("ad", "video")]:
            model.set_domain(d)
            opt.zero_grad(set_to_none=True)
            if d == "video":
                torch.testing.assert_close(model(x), expected)
            model(x).sum().backward()
            for name, p in model.named_parameters():
                if "base_layer" in name or name.endswith("_" + other):
                    self.assertIsNone(p.grad)
                else:
                    self.assertIsNotNone(p.grad)
            opt.step()
        with model.disable_lora():
            torch.testing.assert_close(model(x), expected)
        with tempfile.TemporaryDirectory() as tmp:
            save_domain_lora(model, tmp)
            copy = torch.nn.Sequential(torch.nn.Linear(6, 4))
            copy[0].load_state_dict(model[0].base_layer.state_dict())
            load_domain_lora(copy, tmp)
            for d in ("video", "ad"):
                model.set_domain(d)
                copy.set_domain(d)
                torch.testing.assert_close(copy(x), model(x))

    def test_budget(self):
        rows = [("video",), ("ad",)] * 115000
        dual = batches(rows, "A4", 42)
        self.assertEqual(len(dual), 3594)
        for d, name in [("video", "A1"), ("ad", "A2")]:
            single = batches(rows, name, 42)
            self.assertEqual(len(single), 1797)
            indices = [i for batch in dual for i in batch[d]]
            self.assertEqual(indices, [i for batch in single for i in batch[d]])
            self.assertEqual(len(set(indices)), 115000)
        self.assertTrue(all(len(b["video"]) == len(b["ad"]) <= 32 for b in dual))

    def test_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            o = root / "outputs"
            rev = CFG["parent_revision"]
            status = dict(stage="all", state="completed", exit_code=0, revision=rev)
            write(root / "status.json", dict(status, state="failed"))
            with self.assertRaises(RuntimeError):
                gate(root)
            write(root / "status.json", status)
            selected = {d: dict(p=0, s=0, alpha=0) for d in ("video", "ad")}
            write(o / "selected_config.json", selected)
            (o / "phase4_1_summary.md").write_text("ok")
            domains = {}
            for d, n, t in [("video", 7753, 38781), ("ad", 5978, 27677)]:
                domains[d] = dict(selected=selected[d], test=dict(num_samples=t))
                write(o / f"{d}_test_results.json", domains[d])
                replay = dict(
                    requests=n,
                    revision=rev,
                    signature="abc",
                    max_delta=0.01,
                    top1_agreement=1.0,
                )
                write(o / f"replay_{d}_val_{n}.json", replay)
            write(
                o / "phase4_1_results.json",
                dict(revision=rev, version="abc", domains=domains),
            )
            self.assertEqual(gate(root), selected)
            write(o / "replay_ad_val_5978.json", dict(replay, max_delta=0.2))
            with self.assertRaises(RuntimeError):
                gate(root)

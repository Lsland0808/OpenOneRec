import unittest
from dpo import objective, torch, read, ROOT, PARENT, A4
from pairs import negatives
import random


class Checks(unittest.TestCase):
    def test_parent(self):
        self.assertEqual(read(ROOT / "status.json")["revision"], PARENT)
        self.assertEqual(read(ROOT / "status.json")["state"], "completed")
        self.assertTrue(A4.is_file())

    def test_loss(self):
        x = torch.tensor([-2.0, -3.0], requires_grad=True)
        y = objective(x, x.detach(), 1.2)
        y.backward()
        self.assertLess(x.grad[0], 0)
        self.assertGreater(x.grad[1], 0)

    def test_pair(self):
        row = dict(
            target_pid=[0],
            hist_pid=[2, 4],
            hist_not_interested=[0, 1],
            hist_like=[1, 0],
            hist_longview=[0, 0],
            hist_forward=[0, 0],
            hist_follow=[0, 0],
        )
        a, b, n, e = negatives(
            row, lambda p: p // 2, list(range(100)), list(range(50)), random.Random(1)
        )
        self.assertEqual(e, 4)
        self.assertGreaterEqual(min([a] + b), 4)
        self.assertEqual(len({p // 2 for p in [a] + b}), 17)


if __name__ == "__main__":
    unittest.main()

import torch
import numpy as np
from ranker import Ranker, PLEDIN
from objectives import loss, metrics
from data import FLAGS, feedback


def smoke(device="cpu"):
    torch.manual_seed(42)
    sid = torch.randint(1, 20, (32, 3), device=device)
    cap = torch.randn(32, 1024, device=device).half()
    sid[:2] = 0
    cap[:2] = 0
    c = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9], [20, 21, 22]], device=device)
    h = torch.tensor([[0, 1, 2], [0, 0, 0], [0, 0, 3], [0, 0, 0]], device=device)
    d = torch.tensor([0, 1, 1, 0], device=device)
    a = h.flip(0)
    b = torch.stack([(h != 0).sum(1), (a != 0).sum(1)], 1)
    l = b.float().log1p()
    f = torch.zeros(4, 2, 3, dtype=torch.bool, device=device)
    f[0, 0, 1] = True
    f[0, 1, 2] = True
    m = Ranker(16, {}).to(device).eval()
    original = PLEDIN(16).to(device).eval()
    original.load_state_dict(m.state_dict())
    with torch.no_grad():
        expected = original(c.masked_fill(c >= 16, 1), h, d, b[:, 0], b[:, 1], l, a)
        torch.testing.assert_close(expected, m(c, h, a, d, b, l, f))
    for kind in ["ple", "dcn", "dense", "moe", "domain"]:
        cfg = dict(sid=True, cap=True, fb=2, gate=True, kind=kind, concat=kind == "dcn")
        model = Ranker(16, cfg, sid, cap).to(device)
        with torch.autocast(device, enabled=device == "cuda"):
            z = model(c, h, a, d, b, l, f)
            value = sum(
                loss(z, d, k)
                for k in ["bce", "focal", "pair", "list", "focal_pair", "focal_list"]
            )
            if hasattr(model, "mixer"):
                value = value + model.mixer.balance
        value.backward()
        assert torch.isfinite(value) and all(
            torch.isfinite(p.grad).all()
            for p in model.parameters()
            if p.grad is not None
        )
        assert not torch.equal(*model.embed(c[-1, :2])[0].unbind())
        if kind in ("moe", "domain"):
            for block in model.mixer.blocks:
                torch.testing.assert_close(
                    block.load.sum(), torch.tensor(1.0, device=device)
                )
    assert feedback({k: [1] for k in FLAGS}, 1)[:, -1].tolist() == [False, True]
    assert metrics(np.array([[0, 1, 0]]), np.array([[1.0, 1.0, 0.0]]))["gauc"] == 0.75
    print("smoke passed", device)


if __name__ == "__main__":
    smoke()

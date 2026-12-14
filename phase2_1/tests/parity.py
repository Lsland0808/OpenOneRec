import sys, json, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DEVICE, UP
from modeling.models import CorrectItemsLogitsProcessor
from recif.model_adapter import make_model
from recif.dataset import inputs, tokens, Prefixes
from recif.logits_processor import PrefixTrie
from recif.sid_mapping import encode
from modeling.dataloader import BatchProcessor
import torch, numpy as np


def compare(proc, ref, ids, n):
    x = torch.tensor(ids, device=DEVICE)
    scores = torch.randn(len(ids), n, device=DEVICE)
    a, b = proc(x, scores.clone()), ref(x, scores.clone())
    assert torch.equal(a, b), (ids, torch.where(a != b), a, b)


def constraints():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "tiny.json"
        mapping = np.array([[1, 2, 3], [1, 2, 1], [2, 1, 3], [2, 3, 1]])
        p.write_text(json.dumps(dict(enumerate(mapping.tolist()))))
        ref = CorrectItemsLogitsProcessor(
            3, 4, p, 2, torch.empty((1, 0), device=DEVICE, dtype=torch.long)
        )
        trie = PrefixTrie(np.unique(encode_small(mapping)), 4)
        for ids in ([[16], [16]], [[16, 1], [16, 2]], [[16, 1, 6], [16, 2, 5]]):
            compare(trie, ref, ids, 18)


def encode_small(m):
    return m @ np.array([16, 4, 1])


def forward():
    model = make_model().train()
    mapping = np.array([[1, 2, 3], [4, 5, 6], [0, 3, 1]])
    rows = [("video", 7, [1, 0], []), ("video", 11, [2], [])]
    batch = BatchProcessor(mapping.tolist(), 3, 2000)(
        [
            {
                "user.ids": [uid],
                "user.length": 1,
                "item.ids": h,
                "item.length": len(h),
                "labels.ids": [i],
                "labels.length": 1,
            }
            for i, (_, uid, h, _) in enumerate(rows)
        ]
    )
    x = inputs(rows, mapping, False)
    y = torch.as_tensor(tokens(mapping, np.arange(2)), device=DEVICE)
    with torch.no_grad():
        torch.manual_seed(42)
        ref = model({k: v.to(DEVICE) for k, v in batch.items()})
        torch.manual_seed(42)
        new = model.supervised(x, y)
        for a, b in [(ref.logits, new.logits), (ref.loss, new.loss)]:
            print("max delta", float((a - b).abs().max()))
            assert (a - b).abs().max() < 1e-4
        model.eval()
        scores = model.score(x, y.expand(2, 2, 3))
        for i in range(2):
            assert torch.allclose(
                scores[:, i],
                model.score(x, y[i].expand(2, 1, 3))[:, 0],
                atol=1e-4,
                rtol=0,
            )
    ds = Prefixes.__new__(Prefixes)
    ds.uid = [1]
    ds.h = [[1, 2, 3]]
    ds.targets = [[4, 5]]
    ds.aux = [[8]]
    ds.domain = "ad"
    ds.ends = np.array([4])
    assert [ds[i][1] for i in range(4)] == [2, 3, 4, 5]
    assert ds[0][0][3] == [] and ds[3][0][2] == [1, 2, 3]
    print("parity OK")


constraints()
forward()

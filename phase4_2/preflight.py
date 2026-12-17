"""Offline checks only. Run with CUDA_VISIBLE_DEVICES empty."""

from settings import *
from train import sft, batches
from phase4_1.evaluate import Split
from prepare_priors import mapping
from phase4_2.evaluate import rows
from report import main
import torch


def check():
    require(not torch.cuda.is_available(), "hide GPU for preflight")
    m = mapping()
    for d in DOMAINS["A4"]:
        for part in ("val", "test"):
            data = Split(m, d, part)
            del data
    meta = read(B / "outputs/token_meta.json")
    tok = sft.AutoTokenizer.from_pretrained(BASE["model_path"], trust_remote_code=True)
    ds = sft.BalancedVideoAdSFTDataset(D, m, tok, meta, BASE, BASE["seed"])
    require(ds.v_count == ds.a_count == 115000, "training set")
    for mode in DOMAINS:
        plan = batches(ds.samples, mode, BASE["seed"])
        for batch in (plan[0], plan[-1]):
            for d, indices in batch.items():
                for i in indices:
                    ids, labels = ds[i]
                    assert (
                        ds.samples[i][0] == d
                        and len(ids) <= 1536
                        and sum(x != -100 for x in labels) == 6
                    )
        print(mode, len(plan))
    print("CPU preflight passed")


if __name__ == "__main__":
    check()

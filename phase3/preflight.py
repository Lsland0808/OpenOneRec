"""Small CPU-only probes. Never starts training or creates cache shards."""

import os

assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
import torch
import data as d
from transformers import AutoConfig, AutoModel, AutoTokenizer
from handoff import predecessor
from train import BASE
from ranker import Ranker


def check():
    vocab = d.load(d.P["vocab_path"])["idx2pid"]
    sampler = d.QueryBatchCollator(d.load(d.P["stats_path"]))
    assert len(vocab) > 2 and min(len(sampler.a_pool), len(sampler.v_pool)) > 0
    with torch.device("meta"):
        original = Ranker(len(vocab), {})
    ck = torch.load(BASE, map_location="meta", weights_only=False, mmap=True)
    original.load_state_dict(ck["model_state_dict"])
    for domain, name in enumerate(["video", "ad"]):
        for split in ["train", "val", "test"]:
            train = split == "train"
            file = (
                d.P["splits_dir"] / f"{name}_train.parquet"
                if train
                else d.P["track_a_dir"] / f"{name}_{split}_queries.parquet"
            )
            batch = next(d.pq.ParquetFile(file).iter_batches(16))
            x, _ = d.pack(batch.to_pylist(), domain, int, train)
            print(name, split, x["h"].shape, x["f"].sum().item())
    for file, col in [("pid2caption", "dense_caption"), ("video_ad_pid2sid", "sid")]:
        b = next(d.pq.ParquetFile(d.P["raw_dir"] / (file + ".parquet")).iter_batches(3))
        assert len(b.column(col).take(d.np.array([0, 1]))) == 2
    assert AutoTokenizer.from_pretrained(d.BGE, local_files_only=True)("测试")[
        "input_ids"
    ]
    with torch.device("meta"):
        model = AutoModel.from_config(
            AutoConfig.from_pretrained(d.BGE, local_files_only=True)
        )
    assert model.config.hidden_size == 1024
    print("preflight OK", predecessor())


if __name__ == "__main__":
    check()

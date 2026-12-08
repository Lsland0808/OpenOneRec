import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch


def main():
    cfg_path = Path(__file__).with_name("config.json")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    splits_dir = Path(cfg["paths"]["splits_dir"])
    out_dir = Path(cfg["paths"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    vocab_obj = torch.load(cfg["paths"]["vocab_path"], map_location="cpu", weights_only=False)
    idx2pid = vocab_obj["idx2pid"]
    vocab_size = len(idx2pid)
    pid2idx = {int(pid): i for i, pid in enumerate(idx2pid) if i >= 2}

    video_freq = np.zeros(vocab_size, dtype=np.int64)
    ad_freq = np.zeros(vocab_size, dtype=np.int64)

    # Strictly train-only frequency counting (for negative sampling distribution ONLY, NOT a model feature)
    pf_v = pq.ParquetFile(splits_dir / "video_train.parquet")
    for batch in pf_v.iter_batches(batch_size=20000, columns=["hist_pid", "target_pid"]):
        d = batch.to_pydict()
        for h_arr, t_arr in zip(d["hist_pid"], d["target_pid"]):
            if h_arr:
                for p in h_arr:
                    idx = pid2idx.get(int(p), 0)
                    if idx >= 2:
                        video_freq[idx] += 1
            if t_arr:
                for p in t_arr:
                    idx = pid2idx.get(int(p), 0)
                    if idx >= 2:
                        video_freq[idx] += 1

    pf_a = pq.ParquetFile(splits_dir / "ad_train.parquet")
    for batch in pf_a.iter_batches(batch_size=20000, columns=["hist_ad", "target_pid"]):
        d = batch.to_pydict()
        for h_arr, t_arr in zip(d["hist_ad"], d["target_pid"]):
            if h_arr:
                for p in h_arr:
                    idx = pid2idx.get(int(p), 0)
                    if idx >= 2:
                        ad_freq[idx] += 1
            if t_arr:
                for p in t_arr:
                    idx = pid2idx.get(int(p), 0)
                    if idx >= 2:
                        ad_freq[idx] += 1

    def build_domain_pools(freq_arr: np.ndarray, domain_mask: torch.Tensor):
        valid_ids = np.where((domain_mask.numpy()) & (freq_arr > 0))[0].astype(np.int64)
        valid_ids = valid_ids[valid_ids >= 2]
        freqs = freq_arr[valid_ids].astype(np.float64)
        probs = np.power(freqs, 0.75)
        probs = probs / probs.sum()
        cdf = np.cumsum(probs)
        cdf[-1] = 1.0
        return valid_ids, cdf.astype(np.float64)

    v_ids, v_cdf = build_domain_pools(video_freq, vocab_obj["video_item_mask"])
    a_ids, a_cdf = build_domain_pools(ad_freq, vocab_obj["ad_item_mask"])

    stats = {
        "vocab_size": vocab_size,
        "video_pool_ids": torch.from_numpy(v_ids),
        "video_pop_cdf": torch.from_numpy(v_cdf),
        "ad_pool_ids": torch.from_numpy(a_ids),
        "ad_pop_cdf": torch.from_numpy(a_cdf),
    }
    out_path = out_dir / "train_item_stats.pt"
    torch.save(stats, out_path)
    print(f"[Stats OK] Saved {out_path}")
    print(f"  Video train active pool: {len(v_ids):,} items")
    print(f"  Ad    train active pool: {len(a_ids):,} items")


if __name__ == "__main__":
    main()

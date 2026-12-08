import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

sys.path.insert(0, "/root/lixuanlin/project2/Phase0/OpenOneRec/phase0")
sys.path.insert(0, "/root/lixuanlin/project2/Phase0/OpenOneRec/phase1_1")
from eval_protocol import evaluate_track_a, evaluate_track_b_label_pred
from model_sasrec import SASRec


def main():
    out_dir = Path("/root/lixuanlin/project2/Phase1_1/outputs")
    ckpt_root = Path("/root/lixuanlin/project2/Phase1_1/checkpoints")
    raw_dir = Path("/root/lixuanlin/data/OpenOneRec-RecIF/raw")
    splits_dir = Path("/root/lixuanlin/data/OpenOneRec-RecIF/processed/splits")
    track_a_dir = Path("/root/lixuanlin/data/OpenOneRec-RecIF/processed/track_a")
    track_b_dir = Path("/root/lixuanlin/data/OpenOneRec-RecIF/processed/track_b")

    vocab_obj = torch.load(out_dir / "unified_vocab.pt", map_location="cpu", weights_only=False)
    idx2pid = vocab_obj["idx2pid"]
    pid2idx = {pid: idx for idx, pid in enumerate(idx2pid) if idx >= 2}

    print("Building SID->in-vocab idx map from active_pid2sid.parquet ...", flush=True)
    sid2idxs = {}
    pf = pq.ParquetFile(splits_dir / "active_pid2sid.parquet")
    for b in pf.iter_batches(batch_size=500000):
        d = b.to_pydict()
        for p, a, bb, c in zip(d["pid"], d["s_a"], d["s_b"], d["s_c"]):
            idx = pid2idx.get(int(p), 0)
            if idx >= 2:
                key = (int(a), int(bb), int(c))
                lst = sid2idxs.get(key)
                if lst is None:
                    sid2idxs[key] = [idx]
                elif len(lst) < 4:
                    lst.append(idx)
    print(f"Mapped {len(sid2idxs):,} unique SIDs to in-vocab pids", flush=True)

    idx_tbl = pq.ParquetFile(track_b_dir / "label_pred_test_index.parquet").read(columns=["cand_sid", "label"])
    cand_sids = idx_tbl["cand_sid"].to_pylist()
    labels = np.array(idx_tbl["label"].to_pylist(), dtype=np.int64)
    pat = re.compile(r"<s_a_(\d+)><s_b_(\d+)><s_c_(\d+)>")
    n = len(labels)
    cand_arr = np.ones((n, 4), dtype=np.int64)
    valid_cnt = np.zeros(n, dtype=np.int32)
    for i, s in enumerate(cand_sids):
        m = pat.search(s) if s else None
        if m:
            idxs = sid2idxs.get((int(m.group(1)), int(m.group(2)), int(m.group(3))))
            if idxs:
                for k, idx in enumerate(idxs):
                    cand_arr[i, k] = idx
                valid_cnt[i] = len(idxs)
    cov_rate = float((valid_cnt > 0).mean())
    print(f"label_pred_test in-vocab coverage via active_pid2sid: {cov_rate:.6f}", flush=True)

    raw_hist = pq.ParquetFile(raw_dir / "benchmark_data/label_pred/label_pred_test.parquet").read(columns=["hist_longview"])["hist_longview"].to_pylist()
    max_len = 100
    seq_arr = np.zeros((n, max_len), dtype=np.int64)
    for i, h in enumerate(raw_hist):
        h_idx = [pid2idx.get(int(p), 1) for p in (h or [])[-max_len:]]
        if not h_idx:
            h_idx = [1]
        seq_arr[i, max_len - len(h_idx) :] = h_idx
    seq_t = torch.from_numpy(seq_arr)
    cand_t = torch.from_numpy(cand_arr)

    df_vq = pd.read_parquet(track_a_dir / "video_test_queries.parquet")
    df_vc = pd.read_parquet(track_a_dir / "video_test_top50.parquet")
    v_seq = np.zeros((len(df_vq), max_len), dtype=np.int64)
    for i, h in enumerate(df_vq["hist_primary"].tolist()):
        h_idx = [pid2idx.get(int(p), 1) for p in (list(h) if h is not None else [])[-max_len:]]
        if not h_idx:
            h_idx = [1]
        v_seq[i, max_len - len(h_idx) :] = h_idx
    v_cand = np.array([pid2idx.get(int(p), 1) for p in df_vc["pid"].values], dtype=np.int64).reshape(len(df_vq), 50)
    v_pos_in_vocab = v_cand[np.arange(len(df_vq)), df_vc["label"].values.reshape(len(df_vq), 50).argmax(axis=1)] >= 2
    in_vocab_row_mask = np.repeat(v_pos_in_vocab, 50)

    device = torch.device("cuda")
    res_json = json.loads((out_dir / "phase1_1_results.json").read_text(encoding="utf-8"))

    for mode in ["video_only", "mixed_naive", "mixed_concat"]:
        ckpt = torch.load(ckpt_root / mode / "best.pt", map_location="cpu", weights_only=False)
        mcfg = ckpt["model_config"]
        model = SASRec(
            ckpt["vocab_size"],
            mcfg["max_seq_len"],
            mcfg["d_model"],
            mcfg["num_heads"],
            mcfg["num_layers"],
            mcfg["dropout"],
        ).to(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()

        lp_scores = np.zeros(n, dtype=np.float32)
        with torch.no_grad():
            for start in range(0, n, 1024):
                end = min(start + 1024, n)
                x = seq_t[start:end].to(device)
                c = cand_t[start:end].to(device)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    s = model.score_candidates(x, c)
                    mask = c >= 2
                    s_max = s.masked_fill(~mask, -1e4).max(dim=1).values
                    out = torch.where(mask.any(dim=1), s_max, torch.zeros_like(s_max))
                lp_scores[start:end] = out.float().cpu().numpy()
        lp_m = evaluate_track_b_label_pred(labels, lp_scores)
        lp_m["cand_in_vocab_rate"] = round(cov_rate, 6)
        lp_m["in_vocab_only_auc"] = round(evaluate_track_b_label_pred(labels[valid_cnt > 0], lp_scores[valid_cnt > 0])["auc"], 6)
        res_json["models"][mode]["track_b"]["label_pred_test"] = lp_m

        vt_scores = np.empty((len(df_vq), 50), dtype=np.float32)
        with torch.no_grad():
            for start in range(0, len(df_vq), 512):
                end = min(start + 512, len(df_vq))
                x = torch.from_numpy(v_seq[start:end]).to(device)
                c = torch.from_numpy(v_cand[start:end]).to(device)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    s = model.score_candidates(x, c)
                vt_scores[start:end] = s.float().cpu().numpy()
        flat_s = vt_scores.reshape(-1)
        m_in = evaluate_track_a(df_vc[in_vocab_row_mask].reset_index(drop=True), flat_s[in_vocab_row_mask])["overall"]
        m_oov = evaluate_track_a(df_vc[~in_vocab_row_mask].reset_index(drop=True), flat_s[~in_vocab_row_mask])["overall"]
        res_json["models"][mode]["track_a"]["video_test"]["pos_in_vocab_slice"] = m_in
        res_json["models"][mode]["track_a"]["video_test"]["pos_oov_slice"] = m_oov
        print(
            f"[{mode}] label_pred AUC={lp_m['auc']:.6f} (in_vocab_auc={lp_m['in_vocab_only_auc']:.6f}) | "
            f"video_test In-Vocab GAUC={m_in['gauc']:.6f} NDCG@10={m_in['ndcg@10']:.6f} | OOV GAUC={m_oov['gauc']:.6f}",
            flush=True,
        )

    (out_dir / "phase1_1_results.json").write_text(json.dumps(res_json, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Updated phase1_1_results.json successfully", flush=True)


if __name__ == "__main__":
    main()

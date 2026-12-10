import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from phase0.eval_protocol import evaluate_track_a
from phase2_2.engine_utils import (
    FastPid2Sid,
    build_native_ad_prompt,
    build_native_video_prompt,
    extract_native_messages,
    format_qwen3_no_think,
    load_model_v100,
    score_candidates_shared_kv,
    truncate_prompt_ids_keep_tail,
)


def init_dist():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        return rank, world_size, local_rank
    torch.cuda.set_device(0)
    return 0, 1, 0


def load_done_scores(jsonl_path: Path) -> dict:
    done = {}
    if not jsonl_path.exists():
        return done
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                done[int(rec["q_idx"])] = rec["scores"]
            except Exception:
                continue
    return done


def sid_tuple_to_5toks(t, token_meta: dict):
    if t is None:
        return None
    return [
        token_meta["sid_begin_id"],
        token_meta["s_a_ids"][t[0]],
        token_meta["s_b_ids"][t[1]],
        token_meta["s_c_ids"][t[2]],
        token_meta["sid_end_id"],
    ]


def eval_track_a_split(
    split_name: str,
    cfg: dict,
    model,
    tokenizer,
    token_meta: dict,
    pid2sid: FastPid2Sid,
    device: torch.device,
    rank: int,
    world_size: int,
    cache_dir: Path,
    max_queries: int,
    resume: bool,
):
    domain, part = split_name.split("_")  # e.g. video_test -> video, test
    ta_dir = Path(cfg["data_root"]) / "processed/track_a"
    q_path = ta_dir / f"{split_name}_queries.parquet"
    c_path = ta_dir / f"{split_name}_top50.parquet"

    df_q = pd.read_parquet(q_path)
    df_c = pd.read_parquet(c_path)
    n_total = len(df_q)
    assert len(df_c) == n_total * 50, f"Expected {n_total*50} cand rows, got {len(df_c)}"
    n_eval = min(n_total, max_queries) if max_queries > 0 else n_total

    # For test splits, load exact native messages column from raw benchmark_data
    native_msgs = None
    if part == "test":
        raw_path = Path(cfg["data_root"]) / f"raw/benchmark_data/{domain}/{domain}_test.parquet"
        tbl_raw = pq.read_table(raw_path, columns=["messages"])
        assert len(tbl_raw) == n_total, f"Raw messages row mismatch: {len(tbl_raw)} vs {n_total}"
        native_msgs = tbl_raw["messages"].to_pylist()[:n_eval]

    cand_pids_mat = df_c["pid"].to_numpy()[: n_eval * 50].reshape(n_eval, 50)

    rank_file = cache_dir / f"track_a_{split_name}_rank{rank}.jsonl"
    if not resume and rank_file.exists():
        rank_file.unlink()
    done = load_done_scores(rank_file) if resume else {}

    my_indices = [i for i in range(n_eval) if i % world_size == rank]
    todo = [i for i in my_indices if i not in done]

    max_toks = int(cfg["track_a"]["max_prompt_tokens"])
    chunk_sz = int(cfg["track_a"]["cand_chunk_size"])
    ckpt_every = int(cfg["track_a"]["checkpoint_every"])

    if rank == 0:
        print(f"[TrackA-{split_name}] n_eval={n_eval}, rank0 todo={len(todo)}/{len(my_indices)} (cached={len(done)})")

    latencies_ms = []
    t0 = time.time()
    buf = []
    with open(rank_file, "a", encoding="utf-8") as fout:
        for step, i in enumerate(todo, 1):
            tq = time.perf_counter()
            if native_msgs is not None:
                sys_t, usr_t = extract_native_messages(native_msgs[i])
                prompt_str = format_qwen3_no_think(sys_t, usr_t)
            else:
                row = df_q.iloc[i]
                if domain == "video":
                    prompt_str = build_native_video_prompt(
                        pid2sid, list(row["hist_primary"]), max_hist=int(cfg["track_a"]["val_video_max_hist"])
                    )
                else:
                    prompt_str = build_native_ad_prompt(
                        pid2sid,
                        list(row["hist_aux"]),
                        list(row["hist_primary"]),
                        max_lv=int(cfg["track_a"]["val_ad_max_lv"]),
                        max_ad=int(cfg["track_a"]["val_ad_max_ad"]),
                    )

            p_ids = truncate_prompt_ids_keep_tail(
                tokenizer.encode(prompt_str, add_special_tokens=False),
                max_toks,
            )
            c_pids = cand_pids_mat[i]
            cand_5toks = [sid_tuple_to_5toks(pid2sid.get_tuple(int(p)), token_meta) for p in c_pids]
            sc = score_candidates_shared_kv(model, p_ids, cand_5toks, device, cand_chunk_size=chunk_sz)
            latencies_ms.append((time.perf_counter() - tq) * 1000.0)

            buf.append(json.dumps({"q_idx": i, "scores": [round(float(x), 5) for x in sc]}))
            if len(buf) >= ckpt_every or step == len(todo):
                fout.write("\n".join(buf) + "\n")
                fout.flush()
                buf.clear()
                if rank == 0:
                    el = time.time() - t0
                    qps = step / max(el, 1e-6)
                    eta_m = (len(todo) - step) / max(qps, 1e-6) / 60.0
                    print(
                        f"  [TrackA-{split_name} r0] {step}/{len(todo)} ({100*step/max(len(todo),1):.1f}%) | "
                        f"{qps:.2f} q/s | ETA {eta_m:.1f} min",
                        flush=True,
                    )

    if world_size > 1:
        dist.barrier()

    if rank == 0:
        all_scores = np.zeros((n_eval, 50), dtype=np.float64)
        cnt = 0
        for r in range(world_size):
            rf = cache_dir / f"track_a_{split_name}_rank{r}.jsonl"
            for q_idx, sc in load_done_scores(rf).items():
                if q_idx < n_eval:
                    all_scores[q_idx] = sc
                    cnt += 1
        assert cnt == n_eval, f"Missing Track A scores for {split_name}: {cnt} vs {n_eval}"
        df_sub = df_c.iloc[: n_eval * 50].reset_index(drop=True)
        flat_scores = all_scores.reshape(-1)
        metrics = evaluate_track_a(df_sub, flat_scores)

        # Optional: In-Vocab vs OOV slice for video_test (aligned with Phase 1-1 unified_vocab)
        vocab_path = Path(cfg.get("phase1_vocab_path", ""))
        if split_name == "video_test" and vocab_path.exists():
            try:
                vobj = torch.load(vocab_path, weights_only=False)
                pid2id = vobj.get("pid2id", {})
                pos_pids = df_q["pos_pid"].to_numpy()[:n_eval]
                in_vocab_mask = np.array([int(p) in pid2id for p in pos_pids], dtype=bool)
                in_row_mask = np.repeat(in_vocab_mask, 50)
                metrics["oov_slices"] = {
                    "in_vocab": evaluate_track_a(df_sub[in_row_mask].reset_index(drop=True), flat_scores[in_row_mask])["overall"],
                    "oov": evaluate_track_a(df_sub[~in_row_mask].reset_index(drop=True), flat_scores[~in_row_mask])["overall"],
                }
            except Exception as e:
                print(f"[Warn] Failed computing OOV slice: {e}")

        if latencies_ms:
            lat_arr = np.array(latencies_ms, dtype=np.float64)
            metrics["latency_rank0"] = {
                "p50_ms": round(float(np.percentile(lat_arr, 50)), 2),
                "p99_ms": round(float(np.percentile(lat_arr, 99)), 2),
                "mean_ms": round(float(np.mean(lat_arr)), 2),
                "single_gpu_qps": round(1000.0 / float(np.mean(lat_arr)), 2),
            }
        metrics["elapsed_sec"] = round(time.time() - t0, 2)
        print(f"[TrackA-{split_name}] DONE: overall={json.dumps(metrics['overall'])}")
        return metrics
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_name", required=True)
    parser.add_argument("--lora_dir", default=None)
    parser.add_argument("--splits", default="video_val,video_test,ad_val,ad_test")
    parser.add_argument("--max_queries", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output_json", required=True)
    args = parser.parse_args()

    rank, world_size, local_rank = init_dist()
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.reset_peak_memory_stats(device)

    cfg_path = Path(__file__).resolve().parent / "config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_root = Path(cfg["output_root"]) / "outputs"
    cache_dir = out_root / "cache" / args.exp_name
    cache_dir.mkdir(parents=True, exist_ok=True)

    token_meta = json.loads((out_root / "token_meta.json").read_text(encoding="utf-8"))
    pid2sid = FastPid2Sid(Path(cfg["data_root"]) / "processed/splits/active_pid2sid.parquet")
    model, tokenizer = load_model_v100(cfg["model_path"], lora_dir=args.lora_dir, device=f"cuda:{local_rank}")

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    results = {"exp_name": args.exp_name, "lora_dir": args.lora_dir, "max_queries": args.max_queries, "track_a": {}}

    for sp in splits:
        res = eval_track_a_split(
            sp, cfg, model, tokenizer, token_meta, pid2sid,
            device, rank, world_size, cache_dir, args.max_queries, args.resume
        )
        if rank == 0:
            results["track_a"][sp] = res

    if rank == 0:
        results["peak_vram_gb_rank0"] = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3)
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[TrackA] Saved results to {out_path} (peak VRAM r0={results['peak_vram_gb_rank0']} GB)")

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

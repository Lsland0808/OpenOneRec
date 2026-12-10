import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from phase0.eval_protocol import evaluate_track_b_label_pred
from phase2_2.engine_utils import (
    FastPid2Sid,
    constrained_beam32_sid,
    extract_native_messages,
    format_qwen3_no_think,
    load_model_v100,
    score_label_pred_batch,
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


def load_done_indices(jsonl_path: Path) -> dict:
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
                done[int(rec["idx"])] = rec
            except Exception:
                continue
    return done


def compute_sid_retrieval_metrics(records: list, ks=(1, 10, 32)) -> dict:
    pass_cnt = {k: 0 for k in ks}
    pos1_cnt = {k: 0 for k in ks}
    recall_sums = {k: 0.0 for k in ks}
    ndcg10_list = []
    valid_n = 0

    for rec in records:
        gt_sids = [tuple(x) for x in rec["gt_sids"]]
        if not gt_sids:
            continue
        valid_n += 1
        gt_set = set(gt_sids)
        pos1_sid = gt_sids[0]
        pred_sids = [tuple(x) for x in rec["pred_sids"]]

        for k in ks:
            topk = pred_sids[:k]
            topk_set = set(topk)
            hits = len(gt_set & topk_set)
            if hits > 0:
                pass_cnt[k] += 1
            if pos1_sid in topk_set:
                pos1_cnt[k] += 1
            recall_sums[k] += hits / len(gt_set)

        dcg = 0.0
        for idx, p in enumerate(pred_sids[:10]):
            if p in gt_set:
                dcg += 1.0 / math.log2(idx + 2)
        idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(gt_set), 10)))
        ndcg10_list.append(dcg / idcg if idcg > 0 else 0.0)

    out = {"num_samples": valid_n, "ndcg@10": round(float(np.mean(ndcg10_list)) if ndcg10_list else 0.0, 6)}
    for k in ks:
        out[f"pass@{k}"] = round(pass_cnt[k] / valid_n, 6) if valid_n else 0.0
        out[f"position1_pass@{k}"] = round(pos1_cnt[k] / valid_n, 6) if valid_n else 0.0
        out[f"recall@{k}"] = round(recall_sums[k] / valid_n, 6) if valid_n else 0.0
    return out


def eval_retrieval_domain(
    domain: str,
    cfg: dict,
    model,
    tokenizer,
    token_meta: dict,
    trie: dict,
    pid2sid: FastPid2Sid,
    device: torch.device,
    rank: int,
    world_size: int,
    cache_dir: Path,
    max_samples: int,
    resume: bool,
):
    raw_path = Path(cfg["data_root"]) / f"raw/benchmark_data/{domain}/{domain}_test.parquet"
    idx_path = Path(cfg["data_root"]) / f"processed/track_b/{domain}_test_full_index.parquet"

    tbl_raw = pq.read_table(raw_path, columns=["messages"])
    tbl_idx = pq.read_table(idx_path, columns=["answer_pid"])
    n_total = len(tbl_raw)
    assert n_total == len(tbl_idx), f"Row mismatch: {n_total} vs {len(tbl_idx)}"
    n_eval = min(n_total, max_samples) if max_samples > 0 else n_total

    messages_col = tbl_raw["messages"].to_pylist()[:n_eval]
    answers_col = tbl_idx["answer_pid"].to_pylist()[:n_eval]

    rank_file = cache_dir / f"track_b_{domain}_rank{rank}.jsonl"
    if not resume and rank_file.exists():
        rank_file.unlink()
    done = load_done_indices(rank_file) if resume else {}

    my_indices = [i for i in range(n_eval) if i % world_size == rank]
    todo = [i for i in my_indices if i not in done]
    max_toks = int(cfg["track_b"]["max_prompt_tokens"])
    num_beams = int(cfg["track_b"]["num_beams"])
    ckpt_every = int(cfg["track_b"]["checkpoint_every"])

    if rank == 0:
        print(f"[TrackB-{domain}] n_eval={n_eval}, rank0 todo={len(todo)}/{len(my_indices)} (cached={len(done)})")

    t0 = time.time()
    buf = []
    with open(rank_file, "a", encoding="utf-8") as fout:
        for step, i in enumerate(todo, 1):
            sys_t, usr_t = extract_native_messages(messages_col[i])
            prompt_str = format_qwen3_no_think(sys_t, usr_t)
            p_ids = truncate_prompt_ids_keep_tail(
                tokenizer.encode(prompt_str, add_special_tokens=False),
                max_toks,
            )
            beams = constrained_beam32_sid(model, p_ids, token_meta, trie, device, num_beams=num_beams)
            pred_sids = [[a, b, c] for (a, b, c, _) in beams]

            gt_sids = []
            seen_gt = set()
            for pid in answers_col[i]:
                t = pid2sid.get_tuple(int(pid))
                if t is not None and t not in seen_gt:
                    seen_gt.add(t)
                    gt_sids.append(list(t))

            rec = {"idx": i, "gt_sids": gt_sids, "pred_sids": pred_sids}
            buf.append(json.dumps(rec))
            if len(buf) >= ckpt_every or step == len(todo):
                fout.write("\n".join(buf) + "\n")
                fout.flush()
                buf.clear()
                if rank == 0:
                    el = time.time() - t0
                    qps = step / max(el, 1e-6)
                    eta_m = (len(todo) - step) / max(qps, 1e-6) / 60.0
                    print(
                        f"  [TrackB-{domain} r0] {step}/{len(todo)} ({100*step/max(len(todo),1):.1f}%) | "
                        f"{qps:.2f} q/s | ETA {eta_m:.1f} min",
                        flush=True,
                    )

    if world_size > 1:
        dist.barrier()

    if rank == 0:
        all_recs = {}
        for r in range(world_size):
            rf = cache_dir / f"track_b_{domain}_rank{r}.jsonl"
            for k, v in load_done_indices(rf).items():
                if k < n_eval:
                    all_recs[k] = v
        ordered = [all_recs[i] for i in range(n_eval) if i in all_recs]
        metrics = compute_sid_retrieval_metrics(ordered, ks=(1, 10, 32))
        metrics["elapsed_sec"] = round(time.time() - t0, 2)
        print(f"[TrackB-{domain}] DONE: {json.dumps(metrics)}")
        return metrics
    return None


def eval_label_pred(
    cfg: dict,
    model,
    tokenizer,
    token_meta: dict,
    device: torch.device,
    rank: int,
    world_size: int,
    cache_dir: Path,
    max_samples: int,
    resume: bool,
):
    raw_path = Path(cfg["data_root"]) / "raw/benchmark_data/label_pred/label_pred_test.parquet"
    idx_path = Path(cfg["data_root"]) / "processed/track_b/label_pred_test_index.parquet"

    tbl_raw = pq.read_table(raw_path, columns=["messages"])
    tbl_idx = pq.read_table(idx_path, columns=["label"])
    n_total = len(tbl_raw)
    assert n_total == len(tbl_idx)
    n_eval = min(n_total, max_samples) if max_samples > 0 else n_total

    messages_col = tbl_raw["messages"].to_pylist()[:n_eval]
    labels_col = tbl_idx["label"].to_numpy(zero_copy_only=False)[:n_eval]

    rank_file = cache_dir / f"track_b_label_pred_rank{rank}.jsonl"
    if not resume and rank_file.exists():
        rank_file.unlink()
    done = load_done_indices(rank_file) if resume else {}

    my_indices = [i for i in range(n_eval) if i % world_size == rank]
    todo = [i for i in my_indices if i not in done]
    bs = int(cfg["track_b"]["label_pred_batch_size"])
    max_toks = int(cfg["track_b"]["label_pred_max_tokens"])

    if rank == 0:
        print(f"[TrackB-label_pred] n_eval={n_eval}, rank0 todo={len(todo)}/{len(my_indices)} (cached={len(done)})")

    t0 = time.time()
    buf = []
    with open(rank_file, "a", encoding="utf-8") as fout:
        for start in range(0, len(todo), bs):
            batch_idx = todo[start : start + bs]
            batch_prompts = []
            for i in batch_idx:
                sys_t, usr_t = extract_native_messages(messages_col[i])
                p_ids = truncate_prompt_ids_keep_tail(
                    tokenizer.encode(format_qwen3_no_think(sys_t, usr_t), add_special_tokens=False),
                    max_toks,
                )
                batch_prompts.append(p_ids)
            scores = score_label_pred_batch(
                model,
                batch_prompts,
                token_meta["pad_token_id"],
                token_meta["yes_token_id"],
                token_meta["no_token_id"],
                device,
            )
            for i, sc in zip(batch_idx, scores.tolist()):
                buf.append(json.dumps({"idx": i, "score": float(sc)}))

            done_now = start + len(batch_idx)
            if len(buf) >= 1000 or done_now == len(todo):
                fout.write("\n".join(buf) + "\n")
                fout.flush()
                buf.clear()
                if rank == 0 and (done_now % 4000 < bs or done_now == len(todo)):
                    el = time.time() - t0
                    qps = done_now / max(el, 1e-6)
                    eta_m = (len(todo) - done_now) / max(qps, 1e-6) / 60.0
                    print(
                        f"  [TrackB-label_pred r0] {done_now}/{len(todo)} ({100*done_now/max(len(todo),1):.1f}%) | "
                        f"{qps:.1f} s/s | ETA {eta_m:.1f} min",
                        flush=True,
                    )

    if world_size > 1:
        dist.barrier()

    if rank == 0:
        all_scores = np.zeros(n_eval, dtype=np.float64)
        cnt = 0
        for r in range(world_size):
            rf = cache_dir / f"track_b_label_pred_rank{r}.jsonl"
            for k, v in load_done_indices(rf).items():
                if k < n_eval:
                    all_scores[k] = float(v["score"])
                    cnt += 1
        assert cnt == n_eval, f"Missing label_pred predictions: {cnt} vs {n_eval}"
        metrics = evaluate_track_b_label_pred(labels_col, all_scores)
        metrics["elapsed_sec"] = round(time.time() - t0, 2)
        print(f"[TrackB-label_pred] DONE: {json.dumps(metrics)}")
        return metrics
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_name", required=True)
    parser.add_argument("--lora_dir", default=None)
    parser.add_argument("--tasks", default="video,ad,label_pred")
    parser.add_argument("--max_samples", type=int, default=0)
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
    trie = torch.load(out_root / "valid_sid_trie.pt", weights_only=False)
    pid2sid = FastPid2Sid(Path(cfg["data_root"]) / "processed/splits/active_pid2sid.parquet")

    model, tokenizer = load_model_v100(cfg["model_path"], lora_dir=args.lora_dir, device=f"cuda:{local_rank}")

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    results = {"exp_name": args.exp_name, "lora_dir": args.lora_dir, "max_samples": args.max_samples, "track_b": {}}

    for task in tasks:
        if task in ("video", "ad"):
            res = eval_retrieval_domain(
                task, cfg, model, tokenizer, token_meta, trie, pid2sid,
                device, rank, world_size, cache_dir, args.max_samples, args.resume
            )
            if rank == 0:
                results["track_b"][task] = res
        elif task == "label_pred":
            res = eval_label_pred(
                cfg, model, tokenizer, token_meta,
                device, rank, world_size, cache_dir, args.max_samples, args.resume
            )
            if rank == 0:
                results["track_b"]["label_pred"] = res

    if rank == 0:
        results["peak_vram_gb_rank0"] = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3)
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[TrackB] Saved results to {out_path} (peak VRAM r0={results['peak_vram_gb_rank0']} GB)")

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

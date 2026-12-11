import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sid_utils import (
    AD_SYSTEM,
    VIDEO_SYSTEM,
    FastPid2Sid,
    build_ad_user_prompt,
    build_video_user_prompt,
    constrained_beam_k_sid,
    format_qwen3_think,
    load_config,
    load_model_v100,
    set_seed,
    truncate_prompt_ids_keep_tail,
)


def shannon_entropy(items) -> float:
    if not items:
        return 0.0
    cnt = Counter(items)
    n = float(len(items))
    return -sum((c / n) * math.log2(c / n) for c in cnt.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="phase4_5/config.yaml")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    data_root = Path(cfg["data_root"])
    work_root = Path(cfg["work_root"])
    p22 = Path(cfg["phase2_2_outputs"])
    sfx = "_smoke" if args.smoke else ""

    t3_dir = work_root / "checkpoints" / f"t3_rollout_beam{sfx}"
    out_json = work_root / "outputs" / f"faithfulness_diag{sfx}.json"
    out_md = work_root / "outputs" / f"faithfulness_diag{sfx}.md"

    with open(p22 / "token_meta.json", "r", encoding="utf-8") as f:
        token_meta = json.load(f)
    tries = torch.load(p22 / "valid_sid_trie.pt", map_location="cpu", weights_only=False)
    pid2sid = FastPid2Sid(data_root / "processed/splits/active_pid2sid.parquet")

    device = torch.device("cuda:0")
    model, tokenizer = load_model_v100(cfg["model_path"], lora_dir=str(t3_dir), device="cuda:0", merge_lora=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = int(token_meta["pad_token_id"])
    think_end_id = tokenizer.encode("</think>", add_special_tokens=False)[0]
    im_end_id = int(token_meta["im_end_id"])
    close_ids = tokenizer.encode("\n</think>\n\n", add_special_tokens=False)

    n_per = 10 if args.smoke else int(cfg["eval"]["faithfulness_n_per_domain"])
    max_prompt = int(cfg["eval"]["max_prompt_tokens"])
    max_new = 64 if args.smoke else int(cfg["eval"]["cot_max_new_tokens"])

    t0 = time.time()
    summary = {}
    cases_md = ["# Phase 4-5 Reasoning Faithfulness Diagnostic (Figure 5 Style)\n"]

    for domain, q_path in [
        ("video", data_root / "processed/track_a/video_test_queries.parquet"),
        ("ad", data_root / "processed/track_a/ad_test_queries.parquet"),
    ]:
        df_q = pd.read_parquet(q_path).iloc[:n_per].reset_index(drop=True)
        sys_p = VIDEO_SYSTEM if domain == "video" else AD_SYSTEM
        trie = tries[domain] if domain in tries else tries

        stage_stats = {pct: {"l1_ent": [], "l2_ent": [], "best_match": [], "hit10": []} for pct in [0, 50, 100]}
        jaccard_50_100 = []
        sample_cases = []

        for qi in range(len(df_q)):
            row = df_q.iloc[qi]
            tgt_tup = pid2sid.get_tuple(int(row["pos_pid"]))
            if tgt_tup is None:
                continue
            if domain == "video":
                usr = build_video_user_prompt(pid2sid, [int(x) for x in list(row["hist_primary"])], max_hist=120)
            else:
                usr = build_ad_user_prompt(pid2sid, [int(x) for x in list(row["hist_aux"])], [int(x) for x in list(row["hist_primary"])], max_lv=60, max_ad=40)

            base_prompt = format_qwen3_think(sys_p, usr)
            p_ids = truncate_prompt_ids_keep_tail(tokenizer.encode(base_prompt, add_special_tokens=False), max_prompt, prefix_keep=48)
            in_t = torch.tensor([p_ids], dtype=torch.long, device=device)

            with torch.no_grad():
                gen = model.generate(
                    input_ids=in_t,
                    max_new_tokens=max_new,
                    do_sample=False,
                    top_k=None,
                    top_p=None,
                    temperature=None,
                    eos_token_id=[think_end_id, im_end_id],
                    pad_token_id=tokenizer.pad_token_id,
                    use_cache=True,
                )
            cot_ids = gen[0, len(p_ids) :].tolist()
            if think_end_id in cot_ids:
                cot_ids = cot_ids[: cot_ids.index(think_end_id)]
            elif im_end_id in cot_ids:
                cot_ids = cot_ids[: cot_ids.index(im_end_id)]

            beam_by_pct = {}
            for pct in [0, 50, 100]:
                cut = int(len(cot_ids) * (pct / 100.0))
                forced_prefix = p_ids + cot_ids[:cut] + close_ids
                beams = constrained_beam_k_sid(model, forced_prefix, token_meta, trie, device, num_beams=10, beam_chunk=8)
                beam_by_pct[pct] = beams

                l1s = [b[0] for b in beams]
                l2s = [(b[0], b[1]) for b in beams]
                stage_stats[pct]["l1_ent"].append(shannon_entropy(l1s))
                stage_stats[pct]["l2_ent"].append(shannon_entropy(l2s))
                best_m = max((int(b[0] == tgt_tup[0]) + int(b[1] == tgt_tup[1]) + int(b[2] == tgt_tup[2]) for b in beams), default=0)
                stage_stats[pct]["best_match"].append(best_m)
                stage_stats[pct]["hit10"].append(1.0 if best_m == 3 else 0.0)

            s50 = set((b[0], b[1], b[2]) for b in beam_by_pct[50])
            s100 = set((b[0], b[1], b[2]) for b in beam_by_pct[100])
            if s50 or s100:
                jaccard_50_100.append(len(s50 & s100) / float(len(s50 | s100)))

            if len(sample_cases) < 3:
                sample_cases.append({
                    "sample_id": row["sample_id"],
                    "target_sid": f"({tgt_tup[0]},{tgt_tup[1]},{tgt_tup[2]})",
                    "cot_text": tokenizer.decode(cot_ids, skip_special_tokens=False).strip()[:300],
                    "top3_0pct": [(b[0], b[1], b[2]) for b in beam_by_pct[0][:3]],
                    "top3_50pct": [(b[0], b[1], b[2]) for b in beam_by_pct[50][:3]],
                    "top3_100pct": [(b[0], b[1], b[2]) for b in beam_by_pct[100][:3]],
                })

        summary[domain] = {
            "num_samples": len(stage_stats[0]["best_match"]),
            "jaccard_50_100": round(float(np.mean(jaccard_50_100)) if jaccard_50_100 else 0.0, 4),
            "stages": {
                f"{pct}pct": {
                    "l1_entropy": round(float(np.mean(stage_stats[pct]["l1_ent"])), 4),
                    "l2_entropy": round(float(np.mean(stage_stats[pct]["l2_ent"])), 4),
                    "mean_best_layer_match": round(float(np.mean(stage_stats[pct]["best_match"])), 4),
                    "sid_hit@10": round(float(np.mean(stage_stats[pct]["hit10"])), 4),
                }
                for pct in [0, 50, 100]
            },
        }
        cases_md.append(f"## Domain: {domain}\n")
        for c in sample_cases:
            cases_md.append(
                f"- **{c['sample_id']}** (Target `{c['target_sid']}`)\n"
                f"  - `<think>`: {c['cot_text']}\n"
                f"  - Top-3 @ 0%: `{c['top3_0pct']}`\n"
                f"  - Top-3 @ 50%: `{c['top3_50pct']}`\n"
                f"  - Top-3 @ 100%: `{c['top3_100pct']}`\n"
            )

    summary["elapsed_min"] = round((time.time() - t0) / 60.0, 2)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(cases_md))
    print(f"[Diag-Faithfulness] Saved to {out_json}: {json.dumps(summary, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()

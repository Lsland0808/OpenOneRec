import argparse
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Set

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from openai import OpenAI
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phase4_4.prompt_builder import (
    AD_SYSTEM,
    VIDEO_SYSTEM,
    build_ad_user_prompt,
    build_video_user_prompt,
)
from phase4_4.sid_utils import FastPid2Sid, load_yaml

SYSTEM_PROMPT = """你是一名推荐系统认知推理专家。根据用户历史自然视频、广告交互、明确不感兴趣的内容，以及用户最终实际偏好的内容，生成一段极简精炼的推荐推理过程。
要求：总字数严格控制在 130~210 字以内（每段仅写 1 句话、约 45~65 字），禁止使用“正确答案/目标物料/真实标签/事后”等词汇，以正向预测口吻严格按以下三层格式输出：
1. [历史感知] 提炼核心正向兴趣与需避开的负反馈雷区；
2. [兴趣演化] 点明近期兴趣演化方向（广告冷启动时说明如何从自然长播迁移到商业品类）；
3. [推荐决策] 给出最匹配的候选方向与过滤条件。"""

LEAKAGE_WORDS = [
    "正确答案",
    "真实标签",
    "ground truth",
    "Ground Truth",
    "目标物料",
    "真实正样本",
    "标准答案",
    "事后",
]


def load_api_key(env_file: str) -> str:
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if key:
        return key
    p = Path(env_file)
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("DEEPSEEK_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("DEEPSEEK_API_KEY not found in environment or .env file!")


def is_valid_cot(text: str) -> tuple[bool, str]:
    if not text:
        return False, "empty"
    if not (80 <= len(text) <= 320):
        return False, f"len={len(text)}"
    for sec in ("[历史感知]", "[兴趣演化]", "[推荐决策]"):
        if sec not in text:
            return False, f"missing_{sec}"
    for bad in LEAKAGE_WORDS:
        if bad in text:
            return False, f"leakage_{bad}"
    return True, "ok"


def sample_train_rows(splits_dir: Path, n_video: int, n_ad: int, seed: int = 42):
    rng = random.Random(seed)

    # 1) Video train: >=40% with explicit hist_not_interested
    df_v = pd.read_parquet(splits_dir / "video_train.parquet")
    has_neg_idx = []
    no_neg_idx = []
    for i, mask in enumerate(df_v["hist_not_interested"]):
        if mask is not None and any(int(x) == 1 for x in mask):
            has_neg_idx.append(i)
        else:
            no_neg_idx.append(i)

    n_v_neg = min(len(has_neg_idx), int(round(n_video * 0.45)))
    n_v_pos = min(len(no_neg_idx), n_video - n_v_neg)
    chosen_v = sorted(rng.sample(has_neg_idx, n_v_neg) + rng.sample(no_neg_idx, n_v_pos))
    df_v_sub = df_v.iloc[chosen_v].reset_index(drop=True)

    # Also build a lookup of uid -> hist_not_interested pids for Ad samples (same users in release)
    uid2neg: Dict[int, List[int]] = {}
    for row in df_v.itertuples(index=False):
        mask = row.hist_not_interested
        if mask is not None and any(int(x) == 1 for x in mask):
            negs = [int(p) for p, m in zip(row.hist_pid, mask) if int(m) == 1]
            if negs:
                uid2neg[int(row.uid)] = negs[-10:]

    # 2) Ad train: cold_0 40%, sparse_1_5 35%, freq_gt5 25%
    df_a = pd.read_parquet(splits_dir / "ad_train.parquet")
    bkt_idx = {"cold_0": [], "sparse_1_5": [], "freq_gt5": []}
    for i, ha in enumerate(df_a["hist_ad"]):
        l = len(ha) if ha is not None else 0
        if l == 0:
            bkt_idx["cold_0"].append(i)
        elif l <= 5:
            bkt_idx["sparse_1_5"].append(i)
        else:
            bkt_idx["freq_gt5"].append(i)

    n_c0 = min(len(bkt_idx["cold_0"]), int(round(n_ad * 0.40)))
    n_sp = min(len(bkt_idx["sparse_1_5"]), int(round(n_ad * 0.35)))
    n_fr = min(len(bkt_idx["freq_gt5"]), n_ad - n_c0 - n_sp)
    chosen_a = sorted(
        rng.sample(bkt_idx["cold_0"], n_c0)
        + rng.sample(bkt_idx["sparse_1_5"], n_sp)
        + rng.sample(bkt_idx["freq_gt5"], n_fr)
    )
    df_a_sub = df_a.iloc[chosen_a].reset_index(drop=True)
    print(f"[Sample] Video={len(df_v_sub)} (with_neg={n_v_neg}) | Ad={len(df_a_sub)} (cold_0={n_c0}, sparse={n_sp}, freq={n_fr})")
    return df_v_sub, df_a_sub, uid2neg, df_v, df_a


def load_needed_captions(caption_parquet: Path, needed_pids: Set[int]) -> Dict[int, str]:
    print(f"[Caption] Streaming {caption_parquet.name} for {len(needed_pids):,} unique pids ...")
    pf = pq.ParquetFile(caption_parquet)
    pid2cap: Dict[int, str] = {}
    for batch in pf.iter_batches(batch_size=300000, columns=["pid", "dense_caption"]):
        pids = batch["pid"].to_pylist()
        caps = batch["dense_caption"].to_pylist()
        for p, c in zip(pids, caps):
            if p in needed_pids and c:
                # Compact to <=40 chars
                s = str(c).replace("\n", " ").strip()
                pid2cap[int(p)] = s[:40]
        if len(pid2cap) >= len(needed_pids):
            break
    print(f"[Caption] Matched {len(pid2cap):,} / {len(needed_pids):,} ({100*len(pid2cap)/max(len(needed_pids),1):.1f}%)")
    return pid2cap


def build_teacher_items(df_v_sub, df_a_sub, uid2neg, pid2sid: FastPid2Sid):
    items = []
    needed_pids: Set[int] = set()

    for idx, row in df_v_sub.iterrows():
        hist_pid = [int(x) for x in row["hist_pid"]]
        lv_mask = [int(x) for x in row["hist_longview"]]
        neg_mask = [int(x) for x in row["hist_not_interested"]]
        t_pids = [int(x) for x in row["target_pid"]]
        target_pid = t_pids[0]
        target_sid = pid2sid.get_str(target_pid)
        if not target_sid:
            continue

        lv_pids = [p for p, m in zip(hist_pid, lv_mask) if m == 1][-15:]
        if not lv_pids:
            lv_pids = hist_pid[-15:]
        neg_pids = [p for p, m in zip(hist_pid, neg_mask) if m == 1][-5:]

        needed_pids.update(lv_pids)
        needed_pids.update(neg_pids)
        needed_pids.add(target_pid)

        items.append({
            "item_id": f"video_{row['uid']}_{idx}",
            "uid": int(row["uid"]),
            "domain": "video",
            "ad_bucket": "na",
            "lv_pids": lv_pids,
            "ad_pids": [],
            "neg_pids": neg_pids,
            "target_pid": target_pid,
            "target_sid": target_sid,
            "hist_pid": hist_pid[-60:],
            "hist_longview_mask": lv_mask[-60:],
            "hist_not_interested_mask": neg_mask[-60:],
        })

    for idx, row in df_a_sub.iterrows():
        ha = [int(x) for x in row["hist_ad"]] if row["hist_ad"] is not None else []
        hlv = [int(x) for x in row["hist_longview"]] if row["hist_longview"] is not None else []
        t_pids = [int(x) for x in row["target_pid"]]
        target_pid = t_pids[0]
        target_sid = pid2sid.get_str(target_pid)
        if not target_sid:
            continue

        lv_pids = hlv[-15:]
        ad_pids = ha[-8:]
        neg_pids = uid2neg.get(int(row["uid"]), [])[-5:]
        bkt = "cold_0" if len(ha) == 0 else ("sparse_1_5" if len(ha) <= 5 else "freq_gt5")

        needed_pids.update(lv_pids)
        needed_pids.update(ad_pids)
        needed_pids.update(neg_pids)
        needed_pids.add(target_pid)

        items.append({
            "item_id": f"ad_{row['uid']}_{idx}",
            "uid": int(row["uid"]),
            "domain": "ad",
            "ad_bucket": bkt,
            "lv_pids": lv_pids,
            "ad_pids": ad_pids,
            "neg_pids": neg_pids,
            "target_pid": target_pid,
            "target_sid": target_sid,
            "hist_ad": ha[-30:],
            "hist_longview": hlv[-60:],
        })

    return items, needed_pids


def format_teacher_user_msg(item: dict, pid2cap: Dict[int, str]) -> str:
    def fmt_list(pids: List[int], empty_str: str) -> str:
        caps = [pid2cap[p] for p in pids if p in pid2cap]
        if not caps:
            return empty_str
        return " | ".join(caps)

    domain_zh = "自然短视频推荐" if item["domain"] == "video" else "商业广告推荐"
    lv_txt = fmt_list(item["lv_pids"], "无显著长播记录")
    ad_txt = fmt_list(item["ad_pids"], "无历史广告交互（冷启动）") if item["domain"] == "ad" else "不适用"
    neg_txt = fmt_list(item["neg_pids"], "无显式负反馈")
    tgt_txt = pid2cap.get(item["target_pid"], f"语义类别 {item['target_sid']}")

    return (
        f"任务类型：{domain_zh}\n"
        f"用户近期长播自然视频：{lv_txt}\n"
        f"用户近期点击广告：{ad_txt}\n"
        f"用户明确不感兴趣的内容：{neg_txt}\n"
        f"用户后续实际偏好的内容描述：{tgt_txt}\n"
        f"请用 130~210 字输出极简三层推荐推理过程："
    )


def call_deepseek(client: OpenAI, user_msg: str, retries: int = 3) -> str:
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model="deepseek-chat",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.6,
                max_tokens=260,
                timeout=30,
            )
            return (resp.choices[0].message.content or "").strip()
        except Exception as e:
            if attempt == retries - 1:
                return f"__ERROR__:{e}"
            time.sleep(1.5 * (attempt + 1))
    return ""


def build_sft_parquets(
    raw_jsonl: Path,
    items_by_id: Dict[str, dict],
    df_v_all: pd.DataFrame,
    df_a_all: pd.DataFrame,
    uid2neg: Dict[int, List[int]],
    pid2sid: FastPid2Sid,
    out_dir: Path,
    seed: int = 42,
):
    rng = random.Random(seed + 100)
    think_rows = []
    stats = {"total_raw": 0, "passed": 0, "fail_reasons": {}, "by_domain": {"video": 0, "ad": 0}, "lengths": []}

    with open(raw_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            stats["total_raw"] += 1
            cot = rec.get("cot", "")
            ok, reason = is_valid_cot(cot)
            if not ok:
                stats["fail_reasons"][reason] = stats["fail_reasons"].get(reason, 0) + 1
                continue
            item = items_by_id.get(rec["item_id"])
            if item is None:
                continue

            if item["domain"] == "video":
                u_prompt = build_video_user_prompt(
                    pid2sid,
                    hist_pid=item["hist_pid"],
                    hist_longview_mask=item["hist_longview_mask"],
                    hist_not_interested_mask=item["hist_not_interested_mask"],
                )
                sys_p = VIDEO_SYSTEM
            else:
                u_prompt = build_ad_user_prompt(
                    pid2sid,
                    hist_ad=item["hist_ad"],
                    hist_longview_videos=item["hist_longview"],
                    hist_not_interested_pids=item["neg_pids"],
                )
                sys_p = AD_SYSTEM

            resp_text = f"<think>\n{cot}\n</think>\n\n{item['target_sid']}"
            think_rows.append({
                "uid": item["uid"],
                "domain": item["domain"],
                "enable_thinking": True,
                "system_prompt": sys_p,
                "user_prompt": u_prompt,
                "assistant_response": resp_text,
                "target_sid": item["target_sid"],
                "ad_bucket": item["ad_bucket"],
            })
            stats["passed"] += 1
            stats["by_domain"][item["domain"]] += 1
            stats["lengths"].append(len(cot))

    # Build 2x /no_think samples (Video 6,000 + Ad 6,000) for M1 and M2 mixing
    no_think_rows = []
    # Video 6,000
    v_idx = rng.sample(range(len(df_v_all)), min(6000, len(df_v_all)))
    for i in v_idx:
        row = df_v_all.iloc[i]
        t_sid = pid2sid.get_str(int(row["target_pid"][0]))
        if not t_sid:
            continue
        hp = [int(x) for x in row["hist_pid"]][-60:]
        lv = [int(x) for x in row["hist_longview"]][-60:]
        ng = [int(x) for x in row["hist_not_interested"]][-60:]
        u_prompt = build_video_user_prompt(pid2sid, hp, hist_longview_mask=lv, hist_not_interested_mask=ng)
        no_think_rows.append({
            "uid": int(row["uid"]),
            "domain": "video",
            "enable_thinking": False,
            "system_prompt": VIDEO_SYSTEM,
            "user_prompt": u_prompt,
            "assistant_response": t_sid,
            "target_sid": t_sid,
            "ad_bucket": "na",
        })

    # Ad 6,000 (stratified to emphasize cold_0 & sparse)
    a_idx = rng.sample(range(len(df_a_all)), min(6000, len(df_a_all)))
    for i in a_idx:
        row = df_a_all.iloc[i]
        t_sid = pid2sid.get_str(int(row["target_pid"][0]))
        if not t_sid:
            continue
        ha = [int(x) for x in row["hist_ad"]][-30:] if row["hist_ad"] is not None else []
        hlv = [int(x) for x in row["hist_longview"]][-60:] if row["hist_longview"] is not None else []
        negs = uid2neg.get(int(row["uid"]), [])[-5:]
        bkt = "cold_0" if len(ha) == 0 else ("sparse_1_5" if len(ha) <= 5 else "freq_gt5")
        u_prompt = build_ad_user_prompt(pid2sid, ha, hlv, hist_not_interested_pids=negs)
        no_think_rows.append({
            "uid": int(row["uid"]),
            "domain": "ad",
            "enable_thinking": False,
            "system_prompt": AD_SYSTEM,
            "user_prompt": u_prompt,
            "assistant_response": t_sid,
            "target_sid": t_sid,
            "ad_bucket": bkt,
        })

    df_no_think = pd.DataFrame(no_think_rows)
    df_mixed = pd.DataFrame(think_rows + no_think_rows)
    df_no_think.to_parquet(out_dir / "sft_non_think_train.parquet", index=False)
    df_mixed.to_parquet(out_dir / "filtered_cot_train.parquet", index=False)

    lengths = stats.pop("lengths")
    stats["pass_rate"] = round(stats["passed"] / max(stats["total_raw"], 1), 4)
    stats["len_mean"] = round(float(np.mean(lengths)), 1) if lengths else 0.0
    stats["len_p50"] = round(float(np.median(lengths)), 1) if lengths else 0.0
    stats["sft_no_think_rows"] = len(df_no_think)
    stats["sft_mixed_rows"] = len(df_mixed)
    (out_dir / "cot_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[CoT Build Done]", json.dumps(stats, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description="Synthesize OneReason 3-level CoT via DeepSeek API")
    parser.add_argument("--config", default="phase4_4/config/base_config.yaml")
    parser.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    paths = cfg["paths"]
    seed = int(cfg["seed"])
    out_dir = Path(paths["synthetic_cot_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    api_key = load_api_key(paths["env_file"])
    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

    pid2sid = FastPid2Sid(Path(paths["splits_dir"]) / "active_pid2sid.parquet")
    n_v, n_a = (25, 25) if args.mode == "pilot" else (3000, 3000)
    df_v_sub, df_a_sub, uid2neg, df_v_all, df_a_all = sample_train_rows(Path(paths["splits_dir"]), n_v, n_a, seed=seed)

    items, needed_pids = build_teacher_items(df_v_sub, df_a_sub, uid2neg, pid2sid)
    pid2cap = load_needed_captions(Path(paths["raw_dir"]) / "pid2caption.parquet", needed_pids)

    out_jsonl = out_dir / ("pilot_50_cot.jsonl" if args.mode == "pilot" else "raw_api_cot.jsonl")
    done_ids = set()
    if out_jsonl.exists():
        with open(out_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    done_ids.add(json.loads(line)["item_id"])
                except Exception:
                    pass
    todo = [it for it in items if it["item_id"] not in done_ids]
    print(f"[API] mode={args.mode} | total={len(items)} | already_done={len(done_ids)} | todo={len(todo)}")

    write_lock = threading.Lock()
    with open(out_jsonl, "a", encoding="utf-8") as fout:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {}
            for it in todo:
                umsg = format_teacher_user_msg(it, pid2cap)
                futs[ex.submit(call_deepseek, client, umsg)] = it

            for fut in tqdm(as_completed(futs), total=len(futs), desc=f"DeepSeek-{args.mode}"):
                it = futs[fut]
                cot = fut.result()
                rec = {
                    "item_id": it["item_id"],
                    "uid": it["uid"],
                    "domain": it["domain"],
                    "ad_bucket": it["ad_bucket"],
                    "target_sid": it["target_sid"],
                    "cot": cot,
                }
                with write_lock:
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()

    if args.mode == "pilot":
        passed = 0
        fails = {}
        samples_ok = []
        with open(out_jsonl, "r", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        for r in rows:
            ok, reason = is_valid_cot(r["cot"])
            if ok:
                passed += 1
                if len(samples_ok) < 2:
                    samples_ok.append(r)
            else:
                fails[reason] = fails.get(reason, 0) + 1
        print(f"[PILOT SUMMARY] total={len(rows)} | passed={passed} ({100*passed/max(len(rows),1):.1f}%) | fails={fails}")
        for s in samples_ok:
            print("--- SAMPLE OK ---")
            print(f"domain={s['domain']} bucket={s['ad_bucket']} len={len(s['cot'])}")
            print(s["cot"])
    else:
        items_by_id = {it["item_id"]: it for it in items}
        build_sft_parquets(out_jsonl, items_by_id, df_v_all, df_a_all, uid2neg, pid2sid, out_dir, seed=seed)


if __name__ == "__main__":
    main()

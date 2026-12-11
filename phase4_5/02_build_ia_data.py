import argparse
import json
import random
from pathlib import Path
from typing import List, Set

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from sid_utils import (
    AD_SYSTEM,
    CAPTION_SYSTEM,
    PERSONA_SYSTEM,
    VIDEO_SYSTEM,
    FastPid2Sid,
    build_ad_user_prompt,
    build_video_user_prompt,
    format_qwen3_no_think,
    load_captions_for_pids,
    load_config,
    set_seed,
)

GENERAL_QA_TEMPLATES = [
    ("请用简洁的语言说明如何根据用户近期浏览偏好推断其潜在兴趣。", "可以结合用户高频互动的主题、内容风格与负反馈排斥项，归纳其核心兴趣与细分场景需求，从而筛选最契合的候选内容。"),
    ("当用户的历史行为包含多个不同主题时，推荐系统应如何权衡？", "应优先识别用户近期持续活跃的主兴趣，同时关注跨主题之间的潜在关联，并过滤明确标记不感兴趣的方向，兼顾精准度与适度探索。"),
    ("为什么在广告推荐中需要结合用户的自然内容观看历史？", "因为用户的广告交互往往高度稀疏甚至为空，自然内容长播历史能够提供稳定的兴趣上下文，帮助冷启动场景下推断潜在商业转化意图。"),
    ("请解释什么是冷启动推荐以及常见的解决思路。", "冷启动指新用户或新物料缺乏历史交互数据。常见解法包括利用跨领域行为迁移、内容语义特征（如文本描述或分层语义ID）以及多任务表示对齐来弥补协同信号不足。"),
    ("如何判断一段推理过程是否真正对最终决策有帮助？", "可以通过反事实或阶段性截断实验检验：观察在推理逐步展开的过程中，模型预测分布是否随之收敛到更契合推理语义的候选集合上。"),
    ("请总结长序列行为建模中去噪的重要性。", "真实用户历史通常包含大量偶然点击与兴趣漂移，直接全量聚合容易稀释有效信号；通过相关性筛选或上下文蒸馏提取关键历史行为，能够显著提升预测准确度。"),
    ("在短视频流场景中，长播和点赞分别代表什么用户信号？", "长播反映用户对视频内容的持续沉浸与完播意愿，是强消费粘性信号；点赞、关注与转发则体现更明确的正向认可与互动偏好，而“不感兴趣”是高置信度负反馈。"),
    ("请简述分层语义ID（Semantic ID）相比纯随机ID的优势。", "分层语义ID通过残差量化将物料的多模态与协同语义编码为粗到细的离散词元，使相似物料共享前缀，天然具备泛化能力，能有效缓解长尾与冷启动OOV问题。"),
]


def collect_disjoint_forbidden_uids(data_root: Path) -> Set[int]:
    forbidden: Set[int] = set()
    for p in [
        data_root / "processed/splits/video_val.parquet",
        data_root / "processed/splits/ad_val.parquet",
        data_root / "processed/track_a/video_test_queries.parquet",
        data_root / "processed/track_a/ad_test_queries.parquet",
    ]:
        if p.exists():
            col = pq.read_table(p, columns=["uid"])["uid"].to_numpy(zero_copy_only=False)
            forbidden.update(int(x) for x in col)
    return forbidden


def collect_item_understand_test_pids(data_root: Path) -> Set[int]:
    p = data_root / "raw/benchmark_data/item_understand/item_understand_test.parquet"
    pids: Set[int] = set()
    if p.exists():
        meta_col = pq.read_table(p, columns=["metadata"])["metadata"]
        for i in range(len(meta_col)):
            try:
                m = json.loads(meta_col[i].as_py())
                if "pid" in m:
                    pids.add(int(m["pid"]))
            except Exception:
                pass
    return pids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="phase4_5/config.yaml")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    data_root = Path(cfg["data_root"])
    work_root = Path(cfg["work_root"])
    out_path = work_root / "data_ia" / ("ia_train_smoke.parquet" if args.smoke else "ia_train.parquet")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    s1 = cfg["stage1_ia"]
    n_persona = 60 if args.smoke else int(s1["n_persona"])
    n_seq_v = 80 if args.smoke else int(s1["n_seq_video"])
    n_seq_a = 80 if args.smoke else int(s1["n_seq_ad"])
    n_cap = 30 if args.smoke else int(s1["n_caption"])
    n_gen = 20 if args.smoke else int(s1["n_general"])

    print("[Step 1a] Loading FastPid2Sid & forbidden uid/pid sets...")
    pid2sid = FastPid2Sid(data_root / "processed/splits/active_pid2sid.parquet")
    forbidden_uids = collect_disjoint_forbidden_uids(data_root)
    iu_test_pids = collect_item_understand_test_pids(data_root)

    df_v = pd.read_parquet(data_root / "processed/splits/video_train.parquet")
    df_a = pd.read_parquet(data_root / "processed/splits/ad_train.parquet")
    df_v = df_v[~df_v["uid"].isin(forbidden_uids)].reset_index(drop=True)
    df_a = df_a[~df_a["uid"].isin(forbidden_uids)].reset_index(drop=True)
    print(f"[Step 1a] Disjoint train rows: video={len(df_v)}, ad={len(df_a)}")

    # Sample indices for persona + captions
    rng = np.random.default_rng(cfg["seed"])
    persona_v_idx = rng.choice(len(df_v), size=min(n_persona, len(df_v)), replace=False)
    persona_a_idx = rng.choice(len(df_a), size=min(n_persona // 2, len(df_a)), replace=False)

    needed_pids: Set[int] = set()
    for idx in persona_v_idx:
        row = df_v.iloc[idx]
        for p in list(row["hist_pid"])[-30:]:
            needed_pids.add(int(p))
    for idx in persona_a_idx:
        row = df_a.iloc[idx]
        for p in list(row["hist_ad"])[-15:]:
            needed_pids.add(int(p))
        for p in list(row["hist_longview"])[-15:]:
            needed_pids.add(int(p))

    print(f"[Step 1a] Streaming captions for {len(needed_pids)} unique pids...")
    pid2cap = load_captions_for_pids(data_root / "raw/pid2caption.parquet", needed_pids, max_chars=90)
    print(f"[Step 1a] Loaded {len(pid2cap)} captions.")

    records = []

    # 1. Interleaved User Persona Grounding (~25%)
    persona_built = 0
    for idx in persona_v_idx:
        if persona_built >= int(n_persona * 0.65):
            break
        row = df_v.iloc[idx]
        hp = list(row["hist_pid"])
        lv = list(row["hist_longview"])
        lk = list(row["hist_like"])
        fl = list(row["hist_follow"])
        ni = list(row["hist_not_interested"])
        lines = []
        for p, f_lv, f_lk, f_fl, f_ni in zip(hp[-30:], lv[-30:], lk[-30:], fl[-30:], ni[-30:]):
            p = int(p)
            sid = pid2sid.get_str(p)
            cap = pid2cap.get(p)
            if sid and cap:
                if int(f_ni) == 1:
                    tag = "不感兴趣视频"
                elif int(f_fl) == 1:
                    tag = "关注作者视频"
                elif int(f_lk) == 1:
                    tag = "点赞视频"
                elif int(f_lv) == 1:
                    tag = "长播视频"
                else:
                    tag = "观看视频"
                lines.append(f"- {tag} {sid}，内容描述：{cap}")
        if len(lines) < 3:
            continue
        lines = lines[-10:]
        prompt = format_qwen3_no_think(PERSONA_SYSTEM, "请阅读以下用户的视频互动记录与内容语义：\n")
        target = "\n".join(lines)
        records.append({"task": "persona_video", "uid": int(row["uid"]), "prompt": prompt, "target": target})
        persona_built += 1

    for idx in persona_a_idx:
        if persona_built >= n_persona:
            break
        row = df_a.iloc[idx]
        lines = []
        for p in list(row["hist_longview"])[-15:]:
            p = int(p)
            sid, cap = pid2sid.get_str(p), pid2cap.get(p)
            if sid and cap:
                lines.append(f"- 自然长播视频 {sid}，内容描述：{cap}")
        for p in list(row["hist_ad"])[-15:]:
            p = int(p)
            sid, cap = pid2sid.get_str(p), pid2cap.get(p)
            if sid and cap:
                lines.append(f"- 互动广告视频 {sid}，内容描述：{cap}")
        if len(lines) < 3:
            continue
        lines = lines[-10:]
        prompt = format_qwen3_no_think(PERSONA_SYSTEM, "请阅读以下用户的自然视频与广告互动记录：\n")
        target = "\n".join(lines)
        records.append({"task": "persona_ad", "uid": int(row["uid"]), "prompt": prompt, "target": target})
        persona_built += 1

    # 2. Sequential Preference Modeling (~65%, Video:Ad = 1:1)
    seq_v_idx = rng.choice(len(df_v), size=min(n_seq_v * 2, len(df_v)), replace=False)
    v_cnt = 0
    for idx in seq_v_idx:
        if v_cnt >= n_seq_v:
            break
        row = df_v.iloc[idx]
        targets = list(row["target_pid"])
        t_lv = list(row["target_longview"]) if "target_longview" in row else []
        chosen_t = None
        for tp, lv_flag in zip(targets, t_lv):
            if int(lv_flag) == 1 and pid2sid.get_str(int(tp)):
                chosen_t = int(tp)
                break
        if chosen_t is None:
            for tp in targets:
                if pid2sid.get_str(int(tp)):
                    chosen_t = int(tp)
                    break
        if chosen_t is None:
            continue
        usr = build_video_user_prompt(pid2sid, list(row["hist_pid"]), max_hist=120, hist_not_interested=list(row["hist_not_interested"]))
        prompt = format_qwen3_no_think(VIDEO_SYSTEM, usr)
        records.append({"task": "seq_video", "uid": int(row["uid"]), "prompt": prompt, "target": pid2sid.get_str(chosen_t)})
        v_cnt += 1

    seq_a_idx = rng.choice(len(df_a), size=min(n_seq_a * 2, len(df_a)), replace=False)
    a_cnt = 0
    for idx in seq_a_idx:
        if a_cnt >= n_seq_a:
            break
        row = df_a.iloc[idx]
        chosen_t = None
        for tp in list(row["target_pid"]):
            if pid2sid.get_str(int(tp)):
                chosen_t = int(tp)
                break
        if chosen_t is None:
            continue
        usr = build_ad_user_prompt(pid2sid, list(row["hist_longview"]), list(row["hist_ad"]), max_lv=60, max_ad=40)
        prompt = format_qwen3_no_think(AD_SYSTEM, usr)
        records.append({"task": "seq_ad", "uid": int(row["uid"]), "prompt": prompt, "target": pid2sid.get_str(chosen_t)})
        a_cnt += 1

    # 3. Itemic Dense Captioning (~5%, strictly excluding item_understand_test pids)
    cap_candidates = [p for p in pid2cap.keys() if p not in iu_test_pids and pid2sid.get_str(p) is not None]
    random.shuffle(cap_candidates)
    for p in cap_candidates[:n_cap]:
        sid = pid2sid.get_str(p)
        usr = f"请描述该视频的内容：{sid}"
        prompt = format_qwen3_no_think(CAPTION_SYSTEM, usr)
        records.append({"task": "dense_caption", "uid": -1, "prompt": prompt, "target": pid2cap[p]})

    # 4. General Language Modeling (~5%)
    for i in range(n_gen):
        q, a = GENERAL_QA_TEMPLATES[i % len(GENERAL_QA_TEMPLATES)]
        prompt = format_qwen3_no_think("你是一个专业、严谨的中文人工智能助手。", q)
        records.append({"task": "general_lm", "uid": -1, "prompt": prompt, "target": a})

    random.shuffle(records)
    df_out = pd.DataFrame(records)
    # Anti-leakage assertion
    used_uids = set(df_out[df_out["uid"] >= 0]["uid"].tolist())
    assert len(used_uids & forbidden_uids) == 0, "UID LEAKAGE DETECTED in Stage 1 IA data!"
    df_out.to_parquet(out_path, index=False)
    stats = df_out["task"].value_counts().to_dict()
    print(f"[Step 1a] Saved {len(df_out)} Stage 1 IA samples to {out_path}: {stats}")


if __name__ == "__main__":
    main()

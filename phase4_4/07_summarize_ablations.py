import json
from pathlib import Path

OUT_DIR = Path("/root/lixuanlin/project2/Phase4-4/outputs")

EXPERIMENTS = [
    ("M0 (/no_think)", "M0_zeroshot_eval.json"),
    ("M1 (/no_think)", "M1_sft_non_think_eval.json"),
    ("M2 (/no_think)", "M2_sft_cot_nothink_eval.json"),
    ("M2 (/think)", "M2_sft_cot_think_eval.json"),
    ("M3a/M3b (/think)", "M3_specialize_think_eval.json"),
    ("M4 (/no_think)", "M4_rft_unified_nothink_eval.json"),
    ("M4 (/think)", "M4_rft_unified_think_eval.json"),
    ("M5a (No Longview Ad)", "M5a_drop_longview_eval.json"),
    ("M5b (No Neg Penalty)", "M5b_no_neg_penalty_eval.json"),
]


def fmt(v):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def main():
    loaded = []
    for label, fname in EXPERIMENTS:
        p = OUT_DIR / fname
        if p.exists():
            loaded.append((label, json.loads(p.read_text(encoding="utf-8"))))

    lines = [
        "# Phase 4-4 完整消融实验汇总报告（`OneRec-1.7B-Pro + OneReason`）",
        "",
        "## 1. Track A 精排主表（50 候选池，验证集先验去偏）",
        "",
        "| 实验组 | Video AUC | Video GAUC | Video NDCG@10 | Ad Test AUC | Ad Test GAUC | Ad Test NDCG@10 | Ad Val `cold_0` AUC | Ad Val `cold_0` GAUC |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for label, d in loaded:
        vt = d.get("track_a", {}).get("video", {}).get("test_debiased", {}).get("overall", {})
        at = d.get("track_a", {}).get("ad", {}).get("test_debiased", {}).get("overall", {})
        ac0 = d.get("track_a", {}).get("ad", {}).get("val_debiased", {}).get("ad_cold_start_slices", {}).get("cold_0", {})
        lines.append(
            f"| {label} | {fmt(vt.get('auc'))} | {fmt(vt.get('gauc'))} | {fmt(vt.get('ndcg@10'))} | "
            f"{fmt(at.get('auc'))} | {fmt(at.get('gauc'))} | {fmt(at.get('ndcg@10'))} | "
            f"{fmt(ac0.get('auc'))} | {fmt(ac0.get('gauc'))} |"
        )

    lines += [
        "",
        "## 2. Ad 冷启动切片详细对比（`ad_val_top50`：`cold_0` / `sparse_1_5` / `freq_gt5`）",
        "",
        "| 实验组 | `cold_0` GAUC | `cold_0` NDCG@10 | `sparse_1_5` GAUC | `sparse_1_5` NDCG@10 | `freq_gt5` GAUC | `freq_gt5` NDCG@10 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for label, d in loaded:
        sl = d.get("track_a", {}).get("ad", {}).get("val_debiased", {}).get("ad_cold_start_slices", {})
        c0, sp, fr = sl.get("cold_0", {}), sl.get("sparse_1_5", {}), sl.get("freq_gt5", {})
        lines.append(
            f"| {label} | {fmt(c0.get('gauc'))} | {fmt(c0.get('ndcg@10'))} | "
            f"{fmt(sp.get('gauc'))} | {fmt(sp.get('ndcg@10'))} | "
            f"{fmt(fr.get('gauc'))} | {fmt(fr.get('ndcg@10'))} |"
        )

    lines += [
        "",
        "## 3. Track B 与工程效率表（双卡 V100-32GB）",
        "",
        "| 实验组 | LabelPred AUC | Video R@10 | Video R@32 | Ad R@10 | Ad R@32 | Peak VRAM (GB) | Ad Test 延迟 (ms) | Ad Test QPS |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for label, d in loaded:
        tb = d.get("track_b", {})
        eff = d.get("efficiency", {})
        lp = tb.get("label_pred", {})
        vr = tb.get("video_retrieval", {})
        ar = tb.get("ad_retrieval", {})
        aeff = eff.get("track_a_ad_test", {})
        lines.append(
            f"| {label} | {fmt(lp.get('auc'))} | {fmt(vr.get('recall@10'))} | {fmt(vr.get('recall@32'))} | "
            f"{fmt(ar.get('recall@10'))} | {fmt(ar.get('recall@32'))} | "
            f"{fmt(eff.get('peak_vram_gb_rank0'))} | {fmt(aeff.get('ms_per_sample'))} | {fmt(aeff.get('qps'))} |"
        )

    out_md = OUT_DIR / "ablation_summary.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote summary report -> {out_md}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

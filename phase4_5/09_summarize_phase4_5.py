import argparse
import json
from pathlib import Path

from sid_utils import load_config


def fmt(v, digits=4):
    if v is None:
        return "—"
    return f"{float(v):.{digits}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="phase4_5/config.yaml")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    work_root = Path(cfg["work_root"])
    out_dir = work_root / "outputs"
    sfx = "_smoke" if args.smoke else ""

    exps = ["T0", "T1", "T2", "T3_pass", "T3", "T4"]
    loaded = {}
    for e in exps:
        p = out_dir / f"eval_{e}{sfx}.json"
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                loaded[e] = json.load(f)

    diag = None
    diag_p = out_dir / f"faithfulness_diag{sfx}.json"
    if diag_p.exists():
        with open(diag_p, "r", encoding="utf-8") as f:
            diag = json.load(f)

    lines = [
        f"# Phase 4-5 实验汇总：OpenOneRec + OneRec-Think ({'SMOKE' if args.smoke else 'FULL'})\n",
        "## 1. 逐级消融核心指标表（Track A v2 + Track B + 延迟）\n",
        "| 实验组 | Mode | `video_test` GAUC / NDCG@10 | `ad_test` GAUC / NDCG@10 | `ad_val cold_0` GAUC / NDCG@10 | Track B `video` R@32 | Track B `ad` R@32 | `ad_test` P50 (ms) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for e in exps:
        if e not in loaded:
            continue
        d = loaded[e]
        vt = d.get("track_a", {}).get("video_test", {}).get("overall", {})
        at = d.get("track_a", {}).get("ad_test", {}).get("overall", {})
        av_c0 = d.get("track_a", {}).get("ad_val", {}).get("ad_cold_start_slices", {}).get("cold_0", {})
        tb_v = d.get("track_b", {}).get("video", {})
        tb_a = d.get("track_b", {}).get("ad", {})
        lat_a = d.get("track_a", {}).get("ad_test", {}).get("latency", {})
        lines.append(
            f"| **{e}** | `{d.get('mode')}` | {fmt(vt.get('gauc'))} / {fmt(vt.get('ndcg@10'))} "
            f"| {fmt(at.get('gauc'))} / {fmt(at.get('ndcg@10'))} "
            f"| {fmt(av_c0.get('gauc'))} / {fmt(av_c0.get('ndcg@10'))} "
            f"| {fmt(tb_v.get('recall@32'))} | {fmt(tb_a.get('recall@32'))} "
            f"| {fmt(lat_a.get('p50_ms'), 1)} |"
        )

    # GRPO reward sparsity comparison
    lines.append("\n## 2. Stage 3 GRPO 奖励稀疏度对比（Rollout-Beam vs Pass Reward）\n")
    for label, ck in [("T3 (Rollout-Beam)", f"t3_rollout_beam{sfx}"), ("T3_pass (Pass Reward)", f"t3_pass_reward{sfx}")]:
        mp = work_root / "checkpoints" / ck / "train_meta.json"
        if mp.exists():
            with open(mp, "r", encoding="utf-8") as f:
                m = json.load(f)
            lines.append(f"- **{label}**: `mean_reward={m.get('mean_reward')}`, `nonzero_var_ratio={m.get('nonzero_var_ratio', 0)*100:.1f}%`, `opt_steps={m.get('opt_steps')}`, `peak_vram={m.get('peak_vram_gb')}GB`")

    if diag:
        lines.append("\n## 3. Figure 5 推理忠实度诊断（0% / 50% / 100% 强插 Beam-10）\n")
        for dom in ["video", "ad"]:
            if dom in diag:
                st = diag[dom]["stages"]
                lines.append(
                    f"- **{dom}** (`n={diag[dom]['num_samples']}`, `Jaccard(50%,100%)={diag[dom]['jaccard_50_100']}`): "
                    f"L2-Entropy `0%={st['0pct']['l2_entropy']} -> 50%={st['50pct']['l2_entropy']} -> 100%={st['100pct']['l2_entropy']}` | "
                    f"BestLayerMatch `0%={st['0pct']['mean_best_layer_match']} -> 50%={st['50pct']['mean_best_layer_match']} -> 100%={st['100pct']['mean_best_layer_match']}`"
                )

    md_text = "\n".join(lines) + "\n"
    with open(out_dir / f"phase4_5_summary{sfx}.md", "w", encoding="utf-8") as f:
        f.write(md_text)
    with open(out_dir / f"phase4_5_summary{sfx}.json", "w", encoding="utf-8") as f:
        json.dump({"evals": loaded, "faithfulness_diag": diag}, f, indent=2, ensure_ascii=False)
    print(md_text)


if __name__ == "__main__":
    main()

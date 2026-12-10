import json
from pathlib import Path
import yaml


def load_json(p: Path):
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


def main():
    cfg_path = Path(__file__).resolve().parent / "config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_dir = Path(cfg["output_root"]) / "outputs"
    summary = {
        "paper_table4_anchor": {
            "video": {"pass@1": 0.0456, "pass@32": 0.1706, "recall@32": 0.0274},
            "ad": {"pass@1": 0.0190, "pass@32": 0.2126, "recall@32": 0.0735},
            "label_pred": {"auc": 0.6071},
        },
        "B5_ZeroShot_2k_check": load_json(out_dir / "b5_zeroshot_track_b_2k.json"),
        "B5_ZeroShot_track_a": load_json(out_dir / "b5_zeroshot_track_a.json"),
        "B5_ZeroShot_track_b": load_json(out_dir / "b5_zeroshot_track_b.json"),
        "B5_Standard_LoRA_train": load_json(Path(cfg["output_root"]) / "checkpoints/standard_lora/train_history.json"),
        "B5_Standard_LoRA_track_a": load_json(out_dir / "b5_standard_lora_track_a.json"),
        "B5_Standard_LoRA_track_b": load_json(out_dir / "b5_standard_lora_track_b.json"),
    }
    (out_dir / "phase2_2_results.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = ["# Phase 2-2（Baseline 5: `OpenOneRec/OneRec-1.7B-pro`）汇总报告\n"]
    lines.append("## 1. Track B（原生协议 vs OpenOneRec 论文 Table 4）\n")
    lines.append("| 实验组 | Video Pass@1 | Video Pass@32 | Video Recall@32 | Ad Pass@1 | Ad Pass@32 | Ad Recall@32 | LabelPred AUC | Peak VRAM (GB) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    lines.append("| 论文 Table 4 锚点 (`OneRec-1.7B-Pro`) | 0.0456 | 0.1706 | 0.0274 | 0.0190 | 0.2126 | 0.0735 | 0.6071 | — |")

    def fmt_tb(name, obj):
        if not obj or "track_b" not in obj:
            return
        tb = obj["track_b"]
        v = tb.get("video", {})
        a = tb.get("ad", {})
        lp = tb.get("label_pred", {})
        vram = obj.get("peak_vram_gb_rank0", "-")
        lines.append(
            f"| {name} | {v.get('pass@1','-')} | {v.get('pass@32','-')} | {v.get('recall@32','-')} | "
            f"{a.get('pass@1','-')} | {a.get('pass@32','-')} | {a.get('recall@32','-')} | "
            f"{lp.get('auc','-')} | {vram} |"
        )

    fmt_tb("B5-ZeroShot (2k 锚点)", summary["B5_ZeroShot_2k_check"])
    fmt_tb("B5-ZeroShot (Full)", summary["B5_ZeroShot_track_b"])
    fmt_tb("B5-Standard-LoRA (Full)", summary["B5_Standard_LoRA_track_b"])

    lines.append("\n## 2. Track A v2（全量 Top-50 候选池精排）\n")
    lines.append("| 实验组 | Video Test GAUC / NDCG@10 | Video OOV GAUC | Ad Test AUC / GAUC / NDCG@10 | Ad Val `cold_0` GAUC / NDCG@10 | Video P50 (ms) | Ad P50 (ms) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

    def fmt_ta(name, obj):
        if not obj or "track_a" not in obj:
            return
        ta = obj["track_a"]
        vt = ta.get("video_test", {})
        at = ta.get("ad_test", {})
        av = ta.get("ad_val", {})
        vt_o = vt.get("overall", {})
        oov = vt.get("oov_slices", {}).get("oov", {})
        at_o = at.get("overall", {})
        c0 = av.get("ad_cold_start_slices", {}).get("cold_0", {})
        vp50 = vt.get("latency_rank0", {}).get("p50_ms", "-")
        ap50 = at.get("latency_rank0", {}).get("p50_ms", "-")
        lines.append(
            f"| {name} | {vt_o.get('gauc','-')} / {vt_o.get('ndcg@10','-')} | {oov.get('gauc','-')} | "
            f"{at_o.get('auc','-')} / {at_o.get('gauc','-')} / {at_o.get('ndcg@10','-')} | "
            f"{c0.get('gauc','-')} / {c0.get('ndcg@10','-')} | {vp50} | {ap50} |"
        )

    fmt_ta("B5-ZeroShot", summary["B5_ZeroShot_track_a"])
    fmt_ta("B5-Standard-LoRA", summary["B5_Standard_LoRA_track_a"])

    md_path = out_dir / "phase2_2_summary.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Summarize] Wrote {md_path} and {out_dir / 'phase2_2_results.json'}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

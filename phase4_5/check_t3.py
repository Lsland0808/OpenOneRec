"""Validate full Phase 4-5 runs before advancing the single-GPU queue."""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


# Ordered sample_id JSON from 512fb9a, seed 42, including cold_0 on ad_val.
REFERENCE_IDS = {
    "video_test": "dff1fb65202691456feeb2597b44fae2db97e2050225c51d5f1ba0803732da8c",
    "ad_val": "de802eb9f5b5231a244bc2cdac8e26cfa1a2a0ee0cc1f82f5edb02069890659b",
    "ad_test": "ce62f85b276ec6fbc4b215297bd8bebbbde1a521d709cf036b6bccf71daad26c",
}
NEW_RUNS = {"ad_only": (42, 0.0), "biz_seed2025": (2025, 0.5)}


PAIRED = {"seed2025": (2025, 0.0), "ad_only_seed2025": (2025, 0.0)}
THIRD = {prefix + "seed2026": (2026, 0.5 if prefix == "biz_" else 0.0)
         for prefix in ("", "ad_only_", "biz_")}
EXPECTED = {**NEW_RUNS, **PAIRED, **THIRD}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_train(variant):
    from safetensors.torch import load_file

    mode = ("rollout_beam_" + variant).split("_seed")[0]
    path = ROOT / "checkpoints" / ("t3_rollout_beam_" + variant)
    meta = json.loads((path / "train_meta.json").read_text())
    require(meta["reward_mode"] == mode and meta["smoke"] is False, "wrong training mode")
    if variant in EXPECTED:
        seed, penalty = EXPECTED[variant]
        require(meta["train_seed"] == seed and meta["data_seed"] == 42, "wrong seed")
        weight = 1.0 if mode == "rollout_beam" else 1.2
        require(meta["ad_reward_weight"] == weight and meta["neg_prefix_penalty"] == penalty,
                "wrong reward weights")
        require(penalty or meta["neg_hits"] == 0, "unexpected penalty")
    require(meta["total_groups"] == 2000 and meta["opt_steps"] > 0, "incomplete training")
    require(meta["rollouts"] == 8000 and math.isfinite(meta["mean_reward"]), "invalid rollouts")
    require(json.loads((path / "adapter_config.json").read_text())["peft_type"] == "LORA", "bad adapter")
    weights = load_file(str(path / "adapter_model.safetensors"), device="cpu")
    require(weights and all(t.isfinite().all().item() for t in weights.values()), "invalid weights")
    if meta.get("neg_prefix_penalty", 0.5) and not meta["neg_hits"]:
        print("WARNING: no negative prefix penalty triggered")
    return meta


def check_eval(name):
    result = json.loads((ROOT / "outputs" / f"eval_{name}.json").read_text())
    require(result["exp_name"] == name and result["smoke"] is False, "wrong evaluation")
    require(result["mode"] == "online_cot" and Path(result["lora_dir"]).resolve() ==
            ROOT / "checkpoints" / name.lower().replace("t3", "t3_rollout_beam"), "wrong adapter")
    if name[3:] in EXPECTED:
        require(result["eval_seed"] == 42 and result["sample_id_sha256"] == REFERENCE_IDS,
                "evaluation seed or ordered IDs changed")
    metrics = {}
    for split in ("video_test", "ad_val", "ad_test", "video", "ad"):
        if split in ("video", "ad"):
            row = result["track_b"][split]
            keys = ("recall@1", "recall@10", "recall@32")
        else:
            row = result["track_a"][split]["overall"]
            keys = ("auc", "gauc", "ndcg@10", "mrr@10", "hr@1", "hr@10")
        require(row["num_samples"] == 1500, f"incomplete {split}")
        require(all(0 <= row[k] <= 1 for k in keys), f"invalid metrics for {split}")
        metrics[split] = {k: row[k] for k in keys}
    return metrics


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "train":
        print(check_train(sys.argv[2]))
    elif action == "eval":
        print(check_eval("T3_" + sys.argv[2]))
    elif action in ("summary", "summary5", "summary7", "summary10"):
        summary = {"T3": {"metrics": check_eval("T3")}}
        variants = ["biz", "neg_only"]
        filename = "t3_reward_summary.json"
        if action in ("summary5", "summary7", "summary10"):
            variants.extend(NEW_RUNS)
            filename = "t3_reward_summary5.json"
            baseline = ROOT / "checkpoints/t3_rollout_beam/train_meta.json"
            summary["T3"]["training"] = dict(json.loads(baseline.read_text()), neg_hit_rate=None)
        if action in ("summary7", "summary10"):
            variants.extend(PAIRED)
            filename = "t3_reward_summary7.json"
        if action == "summary10":
            variants.extend(THIRD)
            filename = "t3_reward_summary10.json"
        for variant in variants:
            name = "T3_" + variant
            summary[name] = {"training": check_train(variant), "metrics": check_eval(name)}
        path = ROOT / "outputs" / filename
        path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        if action == "summary10":
            from multiseed import report
            report(summary, path.parent)
        print(path)
    else:
        raise ValueError(action)

"""Validate full Phase 4-5 runs before advancing the single-GPU queue."""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_train(variant):
    from safetensors.torch import load_file

    mode = "rollout_beam_" + variant
    path = ROOT / "checkpoints" / ("t3_" + mode)
    meta = json.loads((path / "train_meta.json").read_text())
    require(meta["reward_mode"] == mode and meta["smoke"] is False, "wrong training mode")
    require(meta["total_groups"] == 2000 and meta["opt_steps"] > 0, "incomplete training")
    require(meta["rollouts"] == 8000 and math.isfinite(meta["mean_reward"]), "invalid rollouts")
    require(json.loads((path / "adapter_config.json").read_text())["peft_type"] == "LORA", "bad adapter")
    weights = load_file(str(path / "adapter_model.safetensors"), device="cpu")
    require(weights and all(t.isfinite().all().item() for t in weights.values()), "invalid weights")
    if not meta["neg_hits"]:
        print("WARNING: no negative prefix penalty triggered")
    return meta


def check_eval(name):
    result = json.loads((ROOT / "outputs" / f"eval_{name}.json").read_text())
    require(result["exp_name"] == name and result["smoke"] is False, "wrong evaluation")
    require(result["mode"] == "online_cot" and Path(result["lora_dir"]).resolve() ==
            ROOT / "checkpoints" / name.lower().replace("t3", "t3_rollout_beam"), "wrong adapter")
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
    elif action == "summary":
        summary = {"T3": {"metrics": check_eval("T3")}}
        for variant in ("biz", "neg_only"):
            name = "T3_" + variant
            summary[name] = {"training": check_train(variant), "metrics": check_eval(name)}
        path = ROOT / "outputs/t3_reward_summary.json"
        path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        print(path)
    else:
        raise ValueError(action)

from common import *
import math


def validate(root):
    s = read(root / "status.json")
    if (s["state"], s["stage"], s["exit_code"]) != ("completed", "all", 0):
        raise RuntimeError(s)
    o = root / "outputs"
    all_results = read(o / "phase2_1_results.json")
    assert (o / "phase2_1_summary.md").stat().st_size > 0
    for mode, ds in [
        ("video_only", ["video"]),
        ("ad_only", ["ad"]),
        ("mixed", ["video", "ad"]),
    ]:
        done = read(root / f"checkpoints/{mode}/done.json")
        result = read(o / f"{mode}.json")
        assert done["steps"] > 0 and math.isfinite(done["best"])
        assert all_results[mode] == dict(training=done, metrics=result)
        for d in ds:
            a = result[d + "_a"]["overall"]
            b = result[d + "_b"]
            assert a["num_samples"] == b["samples"] == CFG["sizes"][d + "_test"]
            assert all(
                0 <= v <= 1
                for v in [
                    a["gauc"],
                    a["ndcg@10"],
                    b["sid"]["recall@32"],
                    b["pid"]["recall@32"],
                ]
            )
        if "video" in ds:
            assert 0 <= result["label_pred"]["auc"] <= 1


if __name__ == "__main__":
    if sys.argv[1] == "validate":
        validate(T)
    else:
        status(sys.argv[1], sys.argv[2], int(sys.argv[3]))

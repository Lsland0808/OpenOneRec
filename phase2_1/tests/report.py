"""Exercise final aggregation on a temporary synthetic run only."""

import tempfile, os, sys, json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
with tempfile.TemporaryDirectory() as d:
    os.environ["TIGER_ROOT"] = d
    from summarize import summarize, ROOT, ASSET, CKROOT, OUT, write

    write(ROOT / "status.json", dict(revision="test", upstream="test"))
    write(ASSET / "coverage.json", {})
    write(OUT / "upstream_reproduction.json", dict(measured={"ndcg@20": 0.01}))
    for mode in ("video_only", "ad_only", "mixed"):
        write(CKROOT / mode / "done.json", dict(steps=10))
        write(
            OUT / f"{mode}.json",
            dict(
                video_a=dict(
                    overall={"gauc": 0.5, "ndcg@10": 0.1}, efficiency={"qps": 100}
                ),
                video_b=dict(
                    sid={"pass@32": 0.1, "recall@32": 0.1},
                    pid={"recall@32": 0.1},
                    unmapped_rate=0.1,
                ),
            ),
        )
    summarize()
    assert (
        json.loads((OUT / "efficiency.json").read_text())["mixed"]["video_a"]["qps"]
        == 100
    )
    assert "mixed" in (OUT / "phase2_1_summary.md").read_text()
    print("report OK")

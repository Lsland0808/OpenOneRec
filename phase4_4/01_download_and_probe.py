import json
import os
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import pyarrow.parquet as pq
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoTokenizer

MODEL_ID = "OpenOneRec/OneRec-1.7B-pro"
LOCAL_DIR = Path("/root/lixuanlin/project2/Phase4-4/pretrained/OneRec-1.7B-pro")
DATA_DIR = Path("/root/lixuanlin/data/OpenOneRec-RecIF")
OUT_JSON = Path("/root/lixuanlin/project2/Phase4-4/outputs/probe_report.json")


def main():
    LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    safetensors = sorted([p.name for p in LOCAL_DIR.glob("*.safetensors")])
    if not (LOCAL_DIR / "config.json").exists() or len(safetensors) == 0:
        ep = os.environ.get("HF_ENDPOINT", "")
        print(f"[1/3] Downloading {MODEL_ID} -> {LOCAL_DIR} via {ep} ...")
        snapshot_download(
            repo_id=MODEL_ID,
            local_dir=str(LOCAL_DIR),
        )
        safetensors = sorted([p.name for p in LOCAL_DIR.glob("*.safetensors")])
    else:
        print(f"[1/3] Already downloaded: safetensors={safetensors}")

    assert (LOCAL_DIR / "config.json").exists(), "Missing config.json"
    assert len(safetensors) > 0, "Missing .safetensors"

    print("[2/3] Probing model config & tokenizer ...")
    cfg = AutoConfig.from_pretrained(LOCAL_DIR, trust_remote_code=True)
    tok = AutoTokenizer.from_pretrained(LOCAL_DIR, trust_remote_code=True)

    probe_tokens = [
        "<|sid_begin|>",
        "<|sid_end|>",
        "<s_a_0>",
        "<s_b_0>",
        "<s_c_0>",
        "<s_a_100>",
        "<think>",
        "</think>",
        "/think",
        "/no_think",
        "<domain:video>",
        "<domain:ad>",
        "<|im_start|>",
        "<|im_end|>",
    ]
    tok_check = {}
    for t in probe_tokens:
        ids = tok.encode(t, add_special_tokens=False)
        tok_check[t] = {"ids": ids, "len": len(ids), "decoded": [tok.decode([i]) for i in ids]}

    sample_sid = "<|sid_begin|><s_a_12><s_b_345><s_c_678><|sid_end|>"
    sid_ids = tok.encode(sample_sid, add_special_tokens=False)

    model_info = {
        "architectures": getattr(cfg, "architectures", None),
        "hidden_size": getattr(cfg, "hidden_size", None),
        "num_hidden_layers": getattr(cfg, "num_hidden_layers", None),
        "vocab_size_cfg": getattr(cfg, "vocab_size", None),
        "vocab_size_tok": len(tok),
        "eos_token": tok.eos_token,
        "eos_token_id": tok.eos_token_id,
        "pad_token": tok.pad_token,
        "pad_token_id": tok.pad_token_id,
        "special_tokens_map": tok.special_tokens_map,
        "has_chat_template": bool(tok.chat_template),
        "chat_template_head": (tok.chat_template or "")[:600],
        "probe_tokens": tok_check,
        "sample_sid_ids": sid_ids,
        "sample_sid_len": len(sid_ids),
    }

    print("[3/3] Probing Phase 0 datasets & native messages ...")
    parquet_targets = [
        "processed/splits/video_train.parquet",
        "processed/splits/ad_train.parquet",
        "processed/splits/active_pid2sid.parquet",
        "processed/track_a/video_val_queries.parquet",
        "processed/track_a/video_val_top50.parquet",
        "processed/track_a/ad_val_queries.parquet",
        "processed/track_a/ad_val_top50.parquet",
        "processed/track_a/video_test_queries.parquet",
        "processed/track_a/ad_test_queries.parquet",
        "processed/track_b/video_test_full_index.parquet",
        "processed/track_b/ad_test_full_index.parquet",
        "processed/track_b/label_pred_test_index.parquet",
    ]
    data_info = {}
    for rel in parquet_targets:
        p = DATA_DIR / rel
        if not p.exists():
            data_info[rel] = {"exists": False}
            continue
        pf = pq.ParquetFile(p)
        row0 = next(pf.iter_batches(batch_size=1)).to_pylist()[0]
        row0_short = {}
        for k, v in row0.items():
            if isinstance(v, list):
                row0_short[k] = f"list(len={len(v)}, head={v[:3]})"
            elif isinstance(v, str) and len(v) > 300:
                row0_short[k] = v[:300] + f"...(len={len(v)})"
            else:
                row0_short[k] = v
        data_info[rel] = {
            "exists": True,
            "num_rows": pf.metadata.num_rows,
            "columns": pf.schema.names,
            "sample0": row0_short,
        }

    native_messages = {}
    for name, rel in [
        ("video", "raw/benchmark_data/video/video_test.parquet"),
        ("ad", "raw/benchmark_data/ad/ad_test.parquet"),
        ("label_pred", "raw/benchmark_data/label_pred/label_pred_test.parquet"),
    ]:
        pf = pq.ParquetFile(DATA_DIR / rel)
        row0 = next(pf.iter_batches(batch_size=1, columns=["messages"])).to_pylist()[0]
        msgs = row0["messages"]
        if isinstance(msgs, str):
            msgs = json.loads(msgs)
        trimmed = []
        for m in msgs:
            c = m.get("content", "") if isinstance(m, dict) else str(m)
            if isinstance(c, str) and len(c) > 600:
                c = c[:300] + " ...[TRUNCATED]... " + c[-300:]
            trimmed.append({"role": m.get("role") if isinstance(m, dict) else "?", "content": c})
        native_messages[name] = trimmed

    report = {
        "model": model_info,
        "datasets": data_info,
        "native_messages": native_messages,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"Probe complete! Report written to {OUT_JSON}")
    print(json.dumps(model_info, indent=2, ensure_ascii=False))
    print("=== DATASETS ===")
    print(json.dumps(data_info, indent=2, ensure_ascii=False))
    print("=== NATIVE MESSAGES ===")
    print(json.dumps(native_messages, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

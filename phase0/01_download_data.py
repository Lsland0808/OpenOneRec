import argparse
import json
import os
from pathlib import Path

import pyarrow.parquet as pq
import yaml
from huggingface_hub import snapshot_download


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_token(cli_token: str | None) -> str | None:
    if cli_token:
        return cli_token.strip()
    env_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if env_token:
        return env_token.strip()
    token_file = Path.home() / ".cache" / "huggingface" / "token"
    if token_file.exists():
        text = token_file.read_text(encoding="utf-8").strip()
        if text:
            return text
    return None


def verify_files(raw_dir: Path, expected_files: list[str]) -> dict:
    manifest = {"raw_dir": str(raw_dir), "files": {}, "all_ok": True}
    for rel_path in expected_files:
        fp = raw_dir / rel_path
        entry = {"exists": fp.exists()}
        if not fp.exists():
            manifest["all_ok"] = False
            manifest["files"][rel_path] = entry
            continue
        entry["size_bytes"] = fp.stat().st_size
        try:
            if rel_path.endswith(".parquet"):
                meta = pq.read_metadata(fp)
                entry["num_rows"] = meta.num_rows
                entry["num_columns"] = meta.num_columns
                entry["status"] = "ok"
            elif rel_path.endswith(".json"):
                with open(fp, "r", encoding="utf-8") as f:
                    obj = json.load(f)
                entry["num_keys"] = len(obj) if isinstance(obj, (dict, list)) else None
                entry["status"] = "ok"
            else:
                entry["status"] = "ok"
        except Exception as exc:
            entry["status"] = f"error: {exc}"
            manifest["all_ok"] = False
        manifest["files"][rel_path] = entry
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Download and verify OpenOneRec-RecIF dataset.")
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.yaml")))
    parser.add_argument("--token", default=None, help="Hugging Face access token for gated dataset")
    parser.add_argument("--verify-only", action="store_true", help="Only verify already-downloaded files")
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_dir = Path(cfg["paths"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    repo_id = cfg["dataset"]["repo_id"]
    hf_endpoint = cfg["dataset"].get("hf_endpoint", "https://hf-mirror.com")

    os.environ["HF_ENDPOINT"] = hf_endpoint
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

    if not args.verify_only:
        token = resolve_token(args.token)
        if not token:
            raise RuntimeError(
                "No HF token found. OpenOneRec/OpenOneRec-RecIF is a gated dataset. "
                "Provide --token, set HF_TOKEN, or write ~/.cache/huggingface/token."
            )
        print(f"Downloading {repo_id} via {hf_endpoint} to {raw_dir} ...")
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=str(raw_dir),
            token=token,
            max_workers=args.max_workers,
        )

    manifest = verify_files(raw_dir, cfg["dataset"]["expected_files"])
    manifest_path = raw_dir / "download_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(f"Manifest written to {manifest_path} | all_ok={manifest['all_ok']}")
    for rel, info in manifest["files"].items():
        print(f"  {rel}: {info.get('status', 'missing')} size={info.get('size_bytes', 0)}")
    if not manifest["all_ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

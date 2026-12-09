import importlib.util
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, "/root/lixuanlin/project2/Phase0/OpenOneRec/phase0")
sys.path.insert(0, "/root/lixuanlin/project2/Phase0/OpenOneRec/phase1_2")
sys.path.insert(0, "/root/lixuanlin/project2/Phase0/OpenOneRec/phase1_3")
from dataset_din import prepare_track_a_eval_cache
from eval_protocol import evaluate_track_a
from model_ple_din import PLEDIN

# Load helper functions from phase1_2/03_eval_and_analyze.py without duplicating code
_spec = importlib.util.spec_from_file_location("p12_eval", "/root/lixuanlin/project2/Phase0/OpenOneRec/phase1_2/03_eval_and_analyze.py")
p12_eval = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p12_eval)


def main():
    cfg = json.loads(Path(__file__).with_name("config.json").read_text(encoding="utf-8"))
    paths = cfg["paths"]
    mcfg = cfg["model"]
    tcfg = cfg["train"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vocab_obj = torch.load(paths["vocab_path"], map_location="cpu", weights_only=False)
    idx2pid = vocab_obj["idx2pid"]
    vocab_size = len(idx2pid)
    pid2idx = {int(pid): i for i, pid in enumerate(idx2pid) if i >= 2}

    track_a_dir = Path(paths["track_a_dir"])
    modes = ["ple_single_din", "ple_dual_din"]

    caches_single = {
        "video_val": prepare_track_a_eval_cache(track_a_dir / "video_val_queries.parquet", track_a_dir / "video_val_top50.parquet", pid2idx, 0, int(mcfg["max_pri_len"]), int(mcfg["dual_pri_len"]), int(mcfg["dual_aux_len"]), use_aux=False),
        "video_test": prepare_track_a_eval_cache(track_a_dir / "video_test_queries.parquet", track_a_dir / "video_test_top50.parquet", pid2idx, 0, int(mcfg["max_pri_len"]), int(mcfg["dual_pri_len"]), int(mcfg["dual_aux_len"]), use_aux=False),
        "ad_val": prepare_track_a_eval_cache(track_a_dir / "ad_val_queries.parquet", track_a_dir / "ad_val_top50.parquet", pid2idx, 1, int(mcfg["max_pri_len"]), int(mcfg["dual_pri_len"]), int(mcfg["dual_aux_len"]), use_aux=False),
        "ad_test": prepare_track_a_eval_cache(track_a_dir / "ad_test_queries.parquet", track_a_dir / "ad_test_top50.parquet", pid2idx, 1, int(mcfg["max_pri_len"]), int(mcfg["dual_pri_len"]), int(mcfg["dual_aux_len"]), use_aux=False),
    }
    caches_dual = {
        "video_val": prepare_track_a_eval_cache(track_a_dir / "video_val_queries.parquet", track_a_dir / "video_val_top50.parquet", pid2idx, 0, int(mcfg["max_pri_len"]), int(mcfg["dual_pri_len"]), int(mcfg["dual_aux_len"]), use_aux=True),
        "video_test": prepare_track_a_eval_cache(track_a_dir / "video_test_queries.parquet", track_a_dir / "video_test_top50.parquet", pid2idx, 0, int(mcfg["max_pri_len"]), int(mcfg["dual_pri_len"]), int(mcfg["dual_aux_len"]), use_aux=True),
        "ad_val": prepare_track_a_eval_cache(track_a_dir / "ad_val_queries.parquet", track_a_dir / "ad_val_top50.parquet", pid2idx, 1, int(mcfg["max_pri_len"]), int(mcfg["dual_pri_len"]), int(mcfg["dual_aux_len"]), use_aux=True),
        "ad_test": prepare_track_a_eval_cache(track_a_dir / "ad_test_queries.parquet", track_a_dir / "ad_test_top50.parquet", pid2idx, 1, int(mcfg["max_pri_len"]), int(mcfg["dual_pri_len"]), int(mcfg["dual_aux_len"]), use_aux=True),
    }
    lp_cache = p12_eval.prepare_label_pred_cache(Path(paths["raw_dir"]), Path(paths["splits_dir"]), Path(paths["track_b_dir"]), pid2idx, int(mcfg["max_pri_len"]))

    results = {"modes": {}, "latency": {}}
    eval_bs = int(tcfg["eval_query_batch_size"])

    for mode in modes:
        ckpt_path = Path(paths["ckpt_dir"]) / mode / "best.pt"
        if not ckpt_path.exists():
            print(f"[Skip] Missing checkpoint: {ckpt_path}", flush=True)
            continue
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        use_aux = bool(ckpt["use_aux"])
        model = PLEDIN(
            vocab_size=vocab_size,
            d_model=int(mcfg["d_model"]),
            din_hidden=int(mcfg["din_hidden"]),
            ple_layers=int(mcfg["ple_layers"]),
            expert_dim=int(mcfg["expert_dim"]),
            num_shared_experts=int(mcfg["num_shared_experts"]),
            num_specific_experts=int(mcfg["num_specific_experts"]),
            tower_hidden=int(mcfg["tower_hidden"]),
            dropout=float(mcfg["dropout"]),
            use_aux=use_aux,
        ).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        caches = caches_dual if use_aux else caches_single
        mode_res = {"best_epoch": ckpt["epoch"], "track_a": {}, "track_b": {}}

        for sp in ["video_val", "video_test", "ad_val", "ad_test"]:
            cache = caches[sp]
            scores = p12_eval.score_track_a_cache(model, cache, device, batch_size=eval_bs, use_amp=True)
            ev = evaluate_track_a(cache["df_c"], scores)
            ev["neg_source_slices"] = p12_eval.eval_neg_source_slices(cache["df_c"], scores)
            if sp == "video_test":
                ev["oov_slices"] = p12_eval.eval_oov_slices(cache["df_c"], scores, pid2idx)
            mode_res["track_a"][sp] = ev
            print(f"[Eval {mode}] {sp}: AUC={ev['overall']['auc']:.4f} GAUC={ev['overall']['gauc']:.4f} NDCG@10={ev['overall']['ndcg@10']:.4f}", flush=True)

        lp_res = p12_eval.eval_label_pred(model, lp_cache, device, use_aux=use_aux, dual_aux_len=int(mcfg["dual_aux_len"]))
        mode_res["track_b"]["label_pred_test"] = lp_res
        print(f"[Eval {mode}] label_pred_test: AUC={lp_res['auc']:.6f}", flush=True)

        results["modes"][mode] = mode_res
        results["latency"][mode] = p12_eval.benchmark_latency(
            model, device, use_aux=use_aux, max_pri_len=int(mcfg["max_pri_len"]), dual_aux_len=int(mcfg["dual_aux_len"])
        )

    out_path = Path(paths["output_dir"]) / "phase1_3_results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()

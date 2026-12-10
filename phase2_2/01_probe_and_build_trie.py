import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from phase2_2.engine_utils import (
    CODEBOOK_SIZE,
    FastPid2Sid,
    constrained_beam32_sid,
    extract_native_messages,
    format_qwen3_no_think,
    load_model_v100,
    score_candidates_shared_kv,
    score_label_pred_batch,
    truncate_prompt_ids_keep_tail,
)


def build_token_meta(tokenizer) -> dict:
    sid_begin_id = tokenizer.convert_tokens_to_ids("<|sid_begin|>")
    sid_end_id = tokenizer.convert_tokens_to_ids("<|sid_end|>")
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    assert sid_begin_id is not None and sid_begin_id != tokenizer.unk_token_id, "Missing <|sid_begin|>"
    assert sid_end_id is not None and sid_end_id != tokenizer.unk_token_id, "Missing <|sid_end|>"

    s_a_ids = [tokenizer.convert_tokens_to_ids(f"<s_a_{i}>") for i in range(CODEBOOK_SIZE)]
    s_b_ids = [tokenizer.convert_tokens_to_ids(f"<s_b_{i}>") for i in range(CODEBOOK_SIZE)]
    s_c_ids = [tokenizer.convert_tokens_to_ids(f"<s_c_{i}>") for i in range(CODEBOOK_SIZE)]
    assert all(x is not None and x != tokenizer.unk_token_id for x in s_a_ids), "Missing s_a tokens"
    assert all(x is not None and x != tokenizer.unk_token_id for x in s_b_ids), "Missing s_b tokens"
    assert all(x is not None and x != tokenizer.unk_token_id for x in s_c_ids), "Missing s_c tokens"

    # Verify a sample 5-token SID encodes into exactly 5 tokens without BPE splitting
    sample_sid = "<|sid_begin|><s_a_123><s_b_4567><s_c_890><|sid_end|>"
    enc = tokenizer.encode(sample_sid, add_special_tokens=False)
    expected = [sid_begin_id, s_a_ids[123], s_b_ids[4567], s_c_ids[890], sid_end_id]
    assert enc == expected, f"SID tokenization mismatch: {enc} vs {expected}"

    yes_enc = tokenizer.encode("是", add_special_tokens=False)
    no_enc = tokenizer.encode("否", add_special_tokens=False)
    assert len(yes_enc) == 1 and len(no_enc) == 1, f"Unexpected yes/no tokenization: {yes_enc}, {no_enc}"

    meta = {
        "sid_begin_id": int(sid_begin_id),
        "sid_end_id": int(sid_end_id),
        "im_end_id": int(im_end_id),
        "pad_token_id": int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id),
        "yes_token_id": int(yes_enc[0]),
        "no_token_id": int(no_enc[0]),
        "s_a_ids": [int(x) for x in s_a_ids],
        "s_b_ids": [int(x) for x in s_b_ids],
        "s_c_ids": [int(x) for x in s_c_ids],
    }
    print(
        f"[Probe] Token meta OK: sid_begin={meta['sid_begin_id']}, sid_end={meta['sid_end_id']}, "
        f"s_a[0]={meta['s_a_ids'][0]}, s_b[0]={meta['s_b_ids'][0]}, s_c[0]={meta['s_c_ids'][0]}, "
        f"yes={meta['yes_token_id']}, no={meta['no_token_id']}"
    )
    return meta


def build_valid_sid_trie(active_pid2sid_path: Path, out_path: Path) -> dict:
    if out_path.exists():
        print(f"[Trie] Loading cached trie from {out_path}")
        return torch.load(out_path, weights_only=False)

    t0 = time.time()
    tbl = pq.read_table(active_pid2sid_path, columns=["s_a", "s_b", "s_c"])
    sa = tbl["s_a"].to_numpy(zero_copy_only=False).astype(np.int64)
    sb = tbl["s_b"].to_numpy(zero_copy_only=False).astype(np.int64)
    sc = tbl["s_c"].to_numpy(zero_copy_only=False).astype(np.int64)

    # Pack into single int64 key to deduplicate fast via numpy.unique
    keys = (sa << 26) | (sb << 13) | sc
    uniq_keys = np.unique(keys)
    u_a = ((uniq_keys >> 26) & 0x1FFF).astype(np.int32)
    u_b = ((uniq_keys >> 13) & 0x1FFF).astype(np.int32)
    u_c = (uniq_keys & 0x1FFF).astype(np.int32)

    valid_a = np.unique(u_a)
    a_to_b_sets = defaultdict(set)
    ab_to_c_lists = defaultdict(list)
    for a, b, c in zip(u_a.tolist(), u_b.tolist(), u_c.tolist()):
        a_to_b_sets[a].add(b)
        ab_to_c_lists[a * CODEBOOK_SIZE + b].append(c)

    a_to_b = {a: np.array(sorted(bs), dtype=np.int32) for a, bs in a_to_b_sets.items()}
    ab_to_c = {ab: np.array(cs, dtype=np.int32) for ab, cs in ab_to_c_lists.items()}

    trie = {
        "num_unique_sids": int(len(uniq_keys)),
        "valid_a": valid_a,
        "a_to_b": a_to_b,
        "ab_to_c": ab_to_c,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(trie, out_path)
    print(
        f"[Trie] Built & saved {len(uniq_keys):,} unique valid SIDs "
        f"(valid_a={len(valid_a)}, a_to_b={len(a_to_b)}, ab_to_c={len(ab_to_c)}) in {time.time() - t0:.1f}s"
    )
    return trie


def run_unit_tests(cfg: dict, token_meta: dict, trie: dict):
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    _ = torch.zeros(1, device=device)
    torch.cuda.reset_peak_memory_stats(device)
    model, tokenizer = load_model_v100(cfg["model_path"], device="cuda:0")

    raw_base = Path(cfg["data_root"]) / "raw" / "benchmark_data"
    # Test 1: Native ad_test sample + shared KV equivalence vs naive full forward
    pf_ad = pq.ParquetFile(raw_base / "ad/ad_test.parquet")
    row_ad = pf_ad.read_row_group(0).slice(0, 1).to_pylist()[0]
    sys_t, usr_t = extract_native_messages(row_ad["messages"])
    prompt_str = format_qwen3_no_think(sys_t, usr_t)
    prompt_ids = truncate_prompt_ids_keep_tail(
        tokenizer.encode(prompt_str, add_special_tokens=False),
        cfg["track_a"]["max_prompt_tokens"],
    )

    # Pick 5 valid candidates from trie
    test_cands = []
    for a in trie["valid_a"][:5]:
        b = int(trie["a_to_b"][int(a)][0])
        c = int(trie["ab_to_c"][int(a) * CODEBOOK_SIZE + b][0])
        test_cands.append([
            token_meta["sid_begin_id"],
            token_meta["s_a_ids"][int(a)],
            token_meta["s_b_ids"][b],
            token_meta["s_c_ids"][c],
            token_meta["sid_end_id"],
        ])

    scores_fast = score_candidates_shared_kv(model, prompt_ids, test_cands, device, cand_chunk_size=2)
    scores_naive = []
    with torch.no_grad():
        for cand in test_cands:
            full_ids = torch.tensor([prompt_ids + cand], dtype=torch.long, device=device)
            out = model(input_ids=full_ids, use_cache=False)
            L = len(prompt_ids)
            # positions L-1 .. L+3 predict cand[0..4]
            logits = out.logits[0, L - 1 : L + 4, :].float()
            lp = F.log_softmax(logits, dim=-1)
            tgt = torch.tensor(cand, dtype=torch.long, device=device)
            scores_naive.append(float(lp[torch.arange(5, device=device), tgt].sum().item()))
    scores_naive = np.array(scores_naive, dtype=np.float64)
    max_diff = float(np.max(np.abs(scores_fast - scores_naive)))
    print(f"[UnitTest 1] Shared-KV vs Naive full forward max_abs_diff = {max_diff:.6f}")
    assert np.all(np.isfinite(scores_fast)), "NaN/Inf in shared KV scores!"
    assert max_diff < 0.25, f"Shared-KV mismatch too large: {max_diff}"

    # Test 2: Constrained Beam-32 SID generation
    t0 = time.time()
    beams = constrained_beam32_sid(model, prompt_ids, token_meta, trie, device, num_beams=32)
    dt = time.time() - t0
    assert len(beams) == 32, f"Expected 32 beams, got {len(beams)}"
    seen = set()
    for a, b, c, sc in beams:
        assert math.isfinite(sc) if "math" in globals() else np.isfinite(sc)
        assert (a, b, c) not in seen, "Duplicate beam!"
        seen.add((a, b, c))
        assert c in set(trie["ab_to_c"][a * CODEBOOK_SIZE + b].tolist()), "Invalid SID generated!"
    print(f"[UnitTest 2] Constrained Beam-32 OK: 32/32 valid unique SIDs in {dt*1000:.1f} ms, top1={beams[0]}")

    # Test 3: label_pred batch scoring
    pf_lp = pq.ParquetFile(raw_base / "label_pred/label_pred_test.parquet")
    rows_lp = pf_lp.read_row_group(0).slice(0, 4).to_pylist()
    lp_prompts = []
    for r in rows_lp:
        st, ut = extract_native_messages(r["messages"])
        lp_prompts.append(
            truncate_prompt_ids_keep_tail(
                tokenizer.encode(format_qwen3_no_think(st, ut), add_special_tokens=False),
                cfg["track_b"]["label_pred_max_tokens"],
            )
        )
    lp_scores = score_label_pred_batch(
        model, lp_prompts, token_meta["pad_token_id"], token_meta["yes_token_id"], token_meta["no_token_id"], device
    )
    assert np.all(np.isfinite(lp_scores)), f"Non-finite label_pred scores: {lp_scores}"
    print(f"[UnitTest 3] label_pred batch OK: scores={np.round(lp_scores, 4).tolist()}")

    # Test 4: Target-Only sliced lm_head loss equivalence
    with torch.no_grad():
        seq = prompt_ids + test_cands[0] + [token_meta["im_end_id"]]
        inp = torch.tensor([seq], dtype=torch.long, device=device)
        labels = torch.full_like(inp, -100)
        labels[0, len(prompt_ids) :] = inp[0, len(prompt_ids) :]

        # Full lm_head loss
        out_full = model(input_ids=inp, use_cache=False)
        shift_logits = out_full.logits[:, :-1, :].contiguous().float()
        shift_labels = labels[:, 1:].contiguous()
        loss_full = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100)

        # Target-Only sliced lm_head loss
        out_base = model.model(input_ids=inp, use_cache=False)
        h = out_base.last_hidden_state[:, :-1, :]  # [B, L-1, H]
        mask = shift_labels != -100
        h_sel = h[mask]  # [N_tgt, H]
        t_sel = shift_labels[mask]  # [N_tgt]
        logits_sel = model.lm_head(h_sel).float()
        loss_sliced = F.cross_entropy(logits_sel, t_sel)
        loss_diff = abs(float(loss_full.item()) - float(loss_sliced.item()))
        print(f"[UnitTest 4] Target-Only sliced lm_head loss diff = {loss_diff:.8f} (full={loss_full.item():.4f})")
        assert loss_diff < 1e-4, f"Sliced loss mismatch: {loss_diff}"

    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    print(f"[Probe] All unit tests PASSED! Peak VRAM on cuda:0 = {peak_gb:.2f} GB")


def main():
    cfg_path = Path(__file__).resolve().parent / "config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_dir = Path(cfg["output_root"]) / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_path"], trust_remote_code=True)
    token_meta = build_token_meta(tokenizer)
    (out_dir / "token_meta.json").write_text(json.dumps(token_meta), encoding="utf-8")

    active_p2s = Path(cfg["data_root"]) / "processed/splits/active_pid2sid.parquet"
    trie = build_valid_sid_trie(active_p2s, out_dir / "valid_sid_trie.pt")

    run_unit_tests(cfg, token_meta, trie)


if __name__ == "__main__":
    main()

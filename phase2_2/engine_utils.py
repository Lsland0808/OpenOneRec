import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

CODEBOOK_SIZE = 8192

VIDEO_SYSTEM = "你是一位视频推荐系统专家，擅长捕捉用户的兴趣演变。请根据历史序列推荐后续视频。"
AD_SYSTEM = "你是一个广告点击预测专家，擅长分析用户的观看习惯和广告点击偏好，预测用户的广告兴趣。"
LABEL_PRED_SYSTEM = "你是一个内容推荐专家，擅长分析用户的互动模式，预测用户的内容偏好。"


class FastPid2Sid:
    """Compact sorted-numpy lookup for 14.5M active_pid2sid rows (~250MB RAM)."""

    def __init__(self, parquet_path: str | Path):
        tbl = pq.read_table(parquet_path, columns=["pid", "s_a", "s_b", "s_c"])
        pids = tbl["pid"].to_numpy(zero_copy_only=False).astype(np.int64)
        sa = tbl["s_a"].to_numpy(zero_copy_only=False).astype(np.int32)
        sb = tbl["s_b"].to_numpy(zero_copy_only=False).astype(np.int32)
        sc = tbl["s_c"].to_numpy(zero_copy_only=False).astype(np.int32)
        order = np.argsort(pids)
        self.pids = pids[order]
        self.sa = sa[order]
        self.sb = sb[order]
        self.sc = sc[order]
        self.n = len(self.pids)

    def get_tuple(self, pid: int) -> Optional[Tuple[int, int, int]]:
        idx = int(np.searchsorted(self.pids, pid))
        if idx < self.n and self.pids[idx] == pid:
            return (int(self.sa[idx]), int(self.sb[idx]), int(self.sc[idx]))
        return None

    def get_str(self, pid: int) -> Optional[str]:
        t = self.get_tuple(pid)
        if t is None:
            return None
        return f"<|sid_begin|><s_a_{t[0]}><s_b_{t[1]}><s_c_{t[2]}><|sid_end|>"

    def pids_to_sid_str_concat(self, pids: List[int], max_len: int) -> str:
        if not pids:
            return ""
        out = []
        for p in pids[-max_len * 2 :]:
            s = self.get_str(int(p))
            if s is not None:
                out.append(s)
        return "".join(out[-max_len:])


def extract_native_messages(msgs) -> Tuple[str, str]:
    """Extract (system_text, user_text) from raw RecIF messages column."""
    if isinstance(msgs, str):
        msgs = json.loads(msgs)
    sys_text = ""
    usr_text = ""
    for m in msgs:
        role = m.get("role", "")
        content = m.get("content", "")
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict) and "text" in item:
                    parts.append(str(item["text"]))
                else:
                    parts.append(str(item))
            text = "".join(parts)
        else:
            text = str(content)
        if role == "system":
            sys_text = text
        elif role == "user":
            usr_text = text
    return sys_text, usr_text


def format_qwen3_no_think(
    system_prompt: str,
    user_prompt: str,
    assistant_response: Optional[str] = None,
) -> str:
    """Exact Qwen3 soft-switch /no_think format matching OpenOneRec."""
    text = (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}/no_think<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    if assistant_response is not None:
        text += f"{assistant_response}<|im_end|>\n"
    return text


def build_native_video_prompt(pid2sid: FastPid2Sid, hist_pid: List[int], max_hist: int = 485) -> str:
    hist_sids = pid2sid.pids_to_sid_str_concat(hist_pid, max_len=max_hist)
    user_prompt = f"{hist_sids}\n推荐后续视频："
    return format_qwen3_no_think(VIDEO_SYSTEM, user_prompt)


def build_native_ad_prompt(
    pid2sid: FastPid2Sid,
    hist_longview: List[int],
    hist_ad: List[int],
    max_lv: int = 100,
    max_ad: int = 100,
) -> str:
    lv_sids = pid2sid.pids_to_sid_str_concat(hist_longview, max_len=max_lv)
    ad_sids = pid2sid.pids_to_sid_str_concat(hist_ad, max_len=max_ad)
    user_prompt = (
        f"用户的行为历史：\n"
        f"用户感兴趣的视频：{lv_sids}\n"
        f"用户感兴趣的广告视频：{ad_sids}\n"
        f"根据用户的视频观看和广告点击习惯，推荐用户可能点击的广告视频。"
    )
    return format_qwen3_no_think(AD_SYSTEM, user_prompt)


def truncate_prompt_ids_keep_tail(
    prompt_ids: List[int],
    max_prompt_tokens: int,
    prefix_keep: int = 48,
) -> List[int]:
    """If prompt exceeds max_prompt_tokens, keep system header + most recent history & suffix."""
    if len(prompt_ids) <= max_prompt_tokens:
        return prompt_ids
    tail_keep = max_prompt_tokens - prefix_keep
    return prompt_ids[:prefix_keep] + prompt_ids[-tail_keep:]


def load_model_v100(
    model_path: str,
    lora_dir: Optional[str] = None,
    device: str = "cuda:0",
    merge_lora: bool = True,
):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
        trust_remote_code=True,
    )
    if lora_dir:
        model = PeftModel.from_pretrained(model, lora_dir)
        if merge_lora:
            model = model.merge_and_unload()
    model.to(device)
    model.eval()
    return model, tokenizer


def _repeat_dynamic_cache(past_kv: DynamicCache, batch_size: int) -> DynamicCache:
    new_cache = DynamicCache()
    for layer_idx in range(len(past_kv.key_cache)):
        k = past_kv.key_cache[layer_idx].repeat(batch_size, 1, 1, 1)
        v = past_kv.value_cache[layer_idx].repeat(batch_size, 1, 1, 1)
        new_cache.update(k, v, layer_idx)
    return new_cache


@torch.no_grad()
def score_candidates_shared_kv(
    model,
    prompt_ids: List[int],
    cand_5tok_list: List[Optional[List[int]]],
    device: torch.device,
    cand_chunk_size: int = 10,
) -> np.ndarray:
    """
    Compute exact naive log P(sid_begin, s_a, s_b, s_c, sid_end | prompt)
    using 1x Prefill + chunked Shared-Prefix KV-Cache forward (VRAM < 8.5 GB on V100).
    """
    n_cand = len(cand_5tok_list)
    scores = np.full(n_cand, -1e9, dtype=np.float64)
    valid_indices = [i for i, toks in enumerate(cand_5tok_list) if toks is not None and len(toks) == 5]
    if not valid_indices:
        return scores

    prompt_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    prefill_len = prompt_t.shape[1]
    out_pre = model(input_ids=prompt_t, use_cache=True)
    past_kv = out_pre.past_key_values
    logp_first = F.log_softmax(out_pre.logits[0, -1, :].float(), dim=-1)
    del out_pre

    valid_toks = torch.tensor(
        [cand_5tok_list[i] for i in valid_indices], dtype=torch.long, device=device
    )  # [M, 5]
    first_scores = logp_first[valid_toks[:, 0]]  # [M]

    m_valid = len(valid_indices)
    for start in range(0, m_valid, cand_chunk_size):
        end = min(start + cand_chunk_size, m_valid)
        c_toks = valid_toks[start:end]  # [C, 5]
        c_bs = end - start
        chunk_kv = _repeat_dynamic_cache(past_kv, c_bs)
        inp = c_toks[:, :4]  # [C, 4]
        tgt = c_toks[:, 1:5]  # [C, 4]
        attn_mask = torch.ones((c_bs, prefill_len + 4), dtype=torch.long, device=device)
        pos_ids = torch.arange(prefill_len, prefill_len + 4, dtype=torch.long, device=device).unsqueeze(0).expand(c_bs, -1)
        out_c = model(
            input_ids=inp,
            attention_mask=attn_mask,
            position_ids=pos_ids,
            past_key_values=chunk_kv,
            use_cache=False,
        )
        logp_c = F.log_softmax(out_c.logits.float(), dim=-1)  # [C, 4, V]
        gathered = logp_c.gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)  # [C, 4]
        total_lp = first_scores[start:end] + gathered.sum(dim=-1)
        total_lp_np = total_lp.cpu().numpy()
        for offset, orig_idx in enumerate(valid_indices[start:end]):
            scores[orig_idx] = float(total_lp_np[offset])
        del chunk_kv, out_c, logp_c

    del past_kv
    return scores


@torch.no_grad()
def constrained_beam32_sid(
    model,
    prompt_ids: List[int],
    token_meta: dict,
    trie: dict,
    device: torch.device,
    num_beams: int = 32,
    beam_chunk: int = 8,
) -> List[Tuple[int, int, int, float]]:
    """
    Memory-safe Chunked 3-step Shared-Prefix Prefix-Trie Beam Search for 5-token SID:
    1x Prefill (prompt + <|sid_begin|>) -> chunked [B, 1] decode s_b -> chunked [B, 2] decode s_c.
    Never mutates or duplicates 32x KV-Cache at once; peak VRAM < 8 GB even at L=3072.
    """
    sid_begin_id = int(token_meta["sid_begin_id"])
    sa_ids = torch.tensor(token_meta["s_a_ids"], dtype=torch.long, device=device)  # [8192]
    sb_ids = torch.tensor(token_meta["s_b_ids"], dtype=torch.long, device=device)  # [8192]
    sc_ids = torch.tensor(token_meta["s_c_ids"], dtype=torch.long, device=device)  # [8192]

    # Step 0: Prefill prompt + <|sid_begin|>
    pre_ids = prompt_ids + [sid_begin_id]
    pre_t = torch.tensor([pre_ids], dtype=torch.long, device=device)
    L0 = pre_t.shape[1]
    out0 = model(input_ids=pre_t, use_cache=True)
    past_kv = out0.past_key_values
    logp_a_full = F.log_softmax(out0.logits[0, -1, :].float(), dim=-1)
    logp_a = logp_a_full[sa_ids].cpu().numpy()  # [8192]
    del out0, logp_a_full

    valid_a = trie["valid_a"]
    a_scores = logp_a[valid_a]
    k1 = min(num_beams, len(valid_a))
    top_k1_pos = np.argpartition(-a_scores, k1 - 1)[:k1]
    top_k1_pos = top_k1_pos[np.argsort(-a_scores[top_k1_pos])]
    beam_a = [int(valid_a[p]) for p in top_k1_pos]
    beam_scores_a = [float(a_scores[p]) for p in top_k1_pos]

    # Step 1: Chunked decode s_b given s_a (reusing unmutated past_kv)
    logp_b_chunks = []
    for start in range(0, k1, beam_chunk):
        end = min(start + beam_chunk, k1)
        c_bs = end - start
        chunk_kv = _repeat_dynamic_cache(past_kv, c_bs)
        inp_a = torch.tensor([[token_meta["s_a_ids"][a]] for a in beam_a[start:end]], dtype=torch.long, device=device)
        attn_1 = torch.ones((c_bs, L0 + 1), dtype=torch.long, device=device)
        pos_1 = torch.full((c_bs, 1), L0, dtype=torch.long, device=device)
        out1 = model(input_ids=inp_a, attention_mask=attn_1, position_ids=pos_1, past_key_values=chunk_kv, use_cache=False)
        logp_b_chunks.append(F.log_softmax(out1.logits[:, -1, :].float(), dim=-1)[:, sb_ids].cpu().numpy())
        del chunk_kv, out1
    logp_b_all = np.concatenate(logp_b_chunks, axis=0)  # [k1, 8192]

    cand_ab = []
    a_to_b = trie["a_to_b"]
    for bi in range(k1):
        a_val = beam_a[bi]
        vb = a_to_b.get(a_val)
        if vb is None or len(vb) == 0:
            continue
        sc = beam_scores_a[bi] + logp_b_all[bi, vb]
        take = min(num_beams, len(vb))
        idx_local = np.argpartition(-sc, take - 1)[:take] if take < len(vb) else np.arange(len(vb))
        for p in idx_local:
            cand_ab.append((float(sc[p]), a_val, int(vb[p])))

    cand_ab.sort(key=lambda x: -x[0])
    cand_ab = cand_ab[:num_beams]
    if not cand_ab:
        del past_kv
        return []

    # Step 2: Chunked decode s_c given [s_a, s_b] (reusing unmutated past_kv)
    k2 = len(cand_ab)
    logp_c_chunks = []
    for start in range(0, k2, beam_chunk):
        end = min(start + beam_chunk, k2)
        c_bs = end - start
        chunk_kv = _repeat_dynamic_cache(past_kv, c_bs)
        inp_ab = torch.tensor(
            [[token_meta["s_a_ids"][x[1]], token_meta["s_b_ids"][x[2]]] for x in cand_ab[start:end]],
            dtype=torch.long,
            device=device,
        )
        attn_2 = torch.ones((c_bs, L0 + 2), dtype=torch.long, device=device)
        pos_2 = torch.arange(L0, L0 + 2, dtype=torch.long, device=device).unsqueeze(0).expand(c_bs, -1)
        out2 = model(input_ids=inp_ab, attention_mask=attn_2, position_ids=pos_2, past_key_values=chunk_kv, use_cache=False)
        logp_c_chunks.append(F.log_softmax(out2.logits[:, -1, :].float(), dim=-1)[:, sc_ids].cpu().numpy())
        del chunk_kv, out2
    del past_kv
    logp_c_all = np.concatenate(logp_c_chunks, axis=0)  # [k2, 8192]

    cand_abc = []
    ab_to_c = trie["ab_to_c"]
    for bi in range(k2):
        score_ab, a_val, b_val = cand_ab[bi]
        vc = ab_to_c.get(a_val * CODEBOOK_SIZE + b_val)
        if vc is None or len(vc) == 0:
            continue
        sc = score_ab + logp_c_all[bi, vc]
        take = min(num_beams, len(vc))
        idx_local = np.argpartition(-sc, take - 1)[:take] if take < len(vc) else np.arange(len(vc))
        for p in idx_local:
            cand_abc.append((a_val, b_val, int(vc[p]), float(sc[p])))

    cand_abc.sort(key=lambda x: -x[3])
    return cand_abc[:num_beams]


@torch.no_grad()
def score_label_pred_batch(
    model,
    batch_prompt_ids: List[List[int]],
    pad_token_id: int,
    yes_token_id: int,
    no_token_id: int,
    device: torch.device,
) -> np.ndarray:
    """Right-padded batched single forward pass returning FP32 log P('是') - log P('否')."""
    bs = len(batch_prompt_ids)
    max_len = max(len(x) for x in batch_prompt_ids)
    input_ids = torch.full((bs, max_len), pad_token_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((bs, max_len), dtype=torch.long, device=device)
    last_pos = torch.zeros(bs, dtype=torch.long, device=device)
    for i, seq in enumerate(batch_prompt_ids):
        n = len(seq)
        input_ids[i, :n] = torch.tensor(seq, dtype=torch.long, device=device)
        attn_mask[i, :n] = 1
        last_pos[i] = n - 1

    out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
    batch_idx = torch.arange(bs, device=device)
    last_logits = out.logits[batch_idx, last_pos, :].float()  # [B, V]
    log_probs = F.log_softmax(last_logits, dim=-1)
    diff = (log_probs[:, yes_token_id] - log_probs[:, no_token_id]).cpu().numpy()
    del out, last_logits, log_probs
    return diff

import json
import math
import random
import re
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
import yaml
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

CODEBOOK_SIZE = 8192

VIDEO_SYSTEM = "你是一位视频推荐系统专家，擅长捕捉用户的兴趣演变。请根据历史序列推荐后续视频。"
AD_SYSTEM = "你是一个广告点击预测专家，擅长分析用户的观看习惯和广告点击偏好，预测用户的广告兴趣。"
CAPTION_SYSTEM = "作为视频内容解析助手，你需要根据视频token提供精准的内容描述。"
PERSONA_SYSTEM = "你是一位用户画像与兴趣分析专家，请结合用户的历史互动序列与内容描述，准确理解用户偏好与物料语义。"
BOOTSTRAP_SYSTEM = (
    "你是一位资深的推荐推理专家。请根据用户最相关的历史互动记录与内容描述，"
    "用中文写出简洁、逻辑连贯的推理过程，解释用户为什么会继续点击目标内容。"
    "要求：1) 推理过程中必须显式引用1至3个关键历史物料的SID标记（如<|sid_begin|><s_a_...><s_b_...><s_c_...><|sid_end|>）；"
    "2) 严禁出现“根据目标答案”“给定候选”“ground truth”等事后泄漏表述；"
    "3) 控制在100到200字之间。"
)

SID_PATTERN = re.compile(r"<\|sid_begin\|><s_a_\d+><s_b_\d+><s_c_\d+><\|sid_end\|>")
LEAKAGE_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"根据目标",
        r"目标答案",
        r"给定目标",
        r"给定候选",
        r"正确答案",
        r"ground\s*truth",
        r"target\s*item",
        r"参考答案",
    ]
]


def load_config(cfg_path: str | Path) -> dict:
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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

    def get_5tok_ids(self, pid: int, token_meta: dict) -> Optional[List[int]]:
        t = self.get_tuple(pid)
        if t is None:
            return None
        return [
            int(token_meta["sid_begin_id"]),
            int(token_meta["s_a_ids"][t[0]]),
            int(token_meta["s_b_ids"][t[1]]),
            int(token_meta["s_c_ids"][t[2]]),
            int(token_meta["sid_end_id"]),
        ]

    def pids_to_sid_str_concat(self, pids: List[int], max_len: int) -> str:
        if not pids:
            return ""
        out = []
        for p in pids[-max_len * 2 :]:
            s = self.get_str(int(p))
            if s is not None:
                out.append(s)
        return "".join(out[-max_len:])


def load_captions_for_pids(
    parquet_path: str | Path,
    needed_pids: Set[int],
    max_chars: int = 120,
) -> Dict[int, str]:
    """Stream-filter 5.8GB pid2caption.parquet by row group to keep RAM < 400MB."""
    if not needed_pids:
        return {}
    needed_arr = np.array(sorted(needed_pids), dtype=np.int64)
    pf = pq.ParquetFile(parquet_path)
    out: Dict[int, str] = {}
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=["pid", "dense_caption"])
        pids = tbl["pid"].to_numpy(zero_copy_only=False).astype(np.int64)
        idx = np.searchsorted(needed_arr, pids)
        mask = (idx < len(needed_arr)) & (needed_arr[np.minimum(idx, len(needed_arr) - 1)] == pids)
        hit_pos = np.nonzero(mask)[0]
        if len(hit_pos) == 0:
            continue
        caps = tbl["dense_caption"]
        for pos in hit_pos:
            cap = caps[int(pos)].as_py()
            if cap and isinstance(cap, str):
                cap = cap.strip().replace("\n", " ")
                if cap:
                    out[int(pids[pos])] = cap[:max_chars]
        if len(out) == len(needed_pids):
            break
    return out


def format_qwen3_no_think(
    system_prompt: str,
    user_prompt: str,
    assistant_response: Optional[str] = None,
) -> str:
    text = (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}/no_think<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    if assistant_response is not None:
        text += f"{assistant_response}<|im_end|>\n"
    return text


def format_qwen3_think(
    system_prompt: str,
    user_prompt: str,
    think_text: Optional[str] = None,
    assistant_response: Optional[str] = None,
) -> str:
    text = (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n"
    )
    if think_text is not None:
        text += f"{think_text.strip()}\n</think>\n\n"
        if assistant_response is not None:
            text += f"{assistant_response}<|im_end|>\n"
    return text


def build_video_user_prompt(
    pid2sid: FastPid2Sid,
    hist_pid: List[int],
    max_hist: int = 120,
    hist_not_interested: Optional[List[int]] = None,
) -> str:
    hist_sids = pid2sid.pids_to_sid_str_concat(hist_pid, max_len=max_hist)
    neg_line = ""
    if hist_not_interested and len(hist_not_interested) == len(hist_pid):
        neg_pids = [int(p) for p, flag in zip(hist_pid, hist_not_interested) if int(flag) == 1]
        if neg_pids:
            neg_sids = pid2sid.pids_to_sid_str_concat(neg_pids, max_len=10)
            if neg_sids:
                neg_line = f"\n用户不感兴趣的视频：{neg_sids}"
    return f"{hist_sids}{neg_line}\n推荐后续视频："


def build_ad_user_prompt(
    pid2sid: FastPid2Sid,
    hist_longview: List[int],
    hist_ad: List[int],
    max_lv: int = 60,
    max_ad: int = 40,
) -> str:
    lv_sids = pid2sid.pids_to_sid_str_concat(hist_longview, max_len=max_lv)
    ad_sids = pid2sid.pids_to_sid_str_concat(hist_ad, max_len=max_ad)
    return (
        f"用户的行为历史：\n"
        f"用户感兴趣的视频：{lv_sids}\n"
        f"用户感兴趣的广告视频：{ad_sids}\n"
        f"根据用户的视频观看和广告点击习惯，推荐用户可能点击的广告视频。"
    )


def truncate_prompt_ids_keep_tail(
    prompt_ids: List[int],
    max_prompt_tokens: int,
    prefix_keep: int = 48,
) -> List[int]:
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


def _get_base_backbone_and_lm_head(model):
    m = model
    if hasattr(m, "base_model") and hasattr(m.base_model, "model"):
        m = m.base_model.model
    if hasattr(m, "model") and hasattr(m, "lm_head"):
        return m.model, m.lm_head
    raise RuntimeError(f"Unsupported model wrapper structure: {type(model)}")


def sliced_ce_loss_fp32(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    chunk_size: int = 64,
) -> torch.Tensor:
    """
    V100 memory-safe exact Cross-Entropy loss:
    Runs backbone, slices ONLY valid (labels != -100) hidden states before lm_head,
    and computes log_softmax + NLL in FP32 in chunks of `chunk_size`.
    """
    backbone, lm_head = _get_base_backbone_and_lm_head(model)
    out = backbone(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
        return_dict=True,
    )
    hidden = out.last_hidden_state[:, :-1, :].contiguous()  # [B, L-1, H]
    shift_labels = labels[:, 1:].contiguous()  # [B, L-1]

    valid_mask = shift_labels != -100
    valid_hidden = hidden[valid_mask]  # [N, H]
    valid_targets = shift_labels[valid_mask]  # [N]
    n_valid = valid_targets.shape[0]
    if n_valid == 0:
        return hidden.sum() * 0.0

    total_loss = torch.zeros((), dtype=torch.float32, device=input_ids.device)
    for start in range(0, n_valid, chunk_size):
        end = min(start + chunk_size, n_valid)
        h_chunk = valid_hidden[start:end]
        t_chunk = valid_targets[start:end]
        logits = lm_head(h_chunk).float()  # [C, V] in FP32
        total_loss = total_loss + F.cross_entropy(logits, t_chunk, reduction="sum")
    return total_loss / float(n_valid)


def sliced_token_logprobs_fp32(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    comp_start: int,
    chunk_size: int = 64,
) -> torch.Tensor:
    """
    Compute exact per-token FP32 log P(input_ids[t] | input_ids[:t]) for t in [comp_start, L-1].
    input_ids shape: [1, L]. Returns shape [L - comp_start] in FP32.
    """
    backbone, lm_head = _get_base_backbone_and_lm_head(model)
    out = backbone(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
        return_dict=True,
    )
    # hidden at pos t-1 predicts token at pos t
    h_slice = out.last_hidden_state[0, comp_start - 1 : -1, :]  # [M, H]
    t_slice = input_ids[0, comp_start:]  # [M]
    m = t_slice.shape[0]
    if m == 0:
        return torch.zeros((0,), dtype=torch.float32, device=input_ids.device)

    logps = []
    for start in range(0, m, chunk_size):
        end = min(start + chunk_size, m)
        logits = lm_head(h_slice[start:end]).float()  # [C, V]
        lp = F.log_softmax(logits, dim=-1)
        gathered = lp.gather(dim=-1, index=t_slice[start:end].unsqueeze(-1)).squeeze(-1)
        logps.append(gathered)
    return torch.cat(logps, dim=0)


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
    """1x Prefill + chunked Shared-Prefix KV-Cache scoring for Track A Top-50."""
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
    )
    first_scores = logp_first[valid_toks[:, 0]]

    m_valid = len(valid_indices)
    for start in range(0, m_valid, cand_chunk_size):
        end = min(start + cand_chunk_size, m_valid)
        c_toks = valid_toks[start:end]
        c_bs = end - start
        chunk_kv = _repeat_dynamic_cache(past_kv, c_bs)
        inp = c_toks[:, :4]
        tgt = c_toks[:, 1:5]
        attn_mask = torch.ones((c_bs, prefill_len + 4), dtype=torch.long, device=device)
        pos_ids = torch.arange(prefill_len, prefill_len + 4, dtype=torch.long, device=device).unsqueeze(0).expand(c_bs, -1)
        out_c = model(
            input_ids=inp,
            attention_mask=attn_mask,
            position_ids=pos_ids,
            past_key_values=chunk_kv,
            use_cache=False,
        )
        logp_c = F.log_softmax(out_c.logits.float(), dim=-1)
        gathered = logp_c.gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)
        total_lp = first_scores[start:end] + gathered.sum(dim=-1)
        total_lp_np = total_lp.cpu().numpy()
        for offset, orig_idx in enumerate(valid_indices[start:end]):
            scores[orig_idx] = float(total_lp_np[offset])
        del chunk_kv, out_c, logp_c

    del past_kv
    return scores


@torch.no_grad()
def constrained_beam_k_sid(
    model,
    prompt_ids: List[int],
    token_meta: dict,
    trie: dict,
    device: torch.device,
    num_beams: int = 16,
    beam_chunk: int = 8,
) -> List[Tuple[int, int, int, float]]:
    """Chunked 3-step Prefix-Trie Beam Search for (s_a, s_b, s_c). Used by Track B, GRPO Rollout-Beam & Faithfulness Diag."""
    sid_begin_id = int(token_meta["sid_begin_id"])
    sa_ids = torch.tensor(token_meta["s_a_ids"], dtype=torch.long, device=device)
    sb_ids = torch.tensor(token_meta["s_b_ids"], dtype=torch.long, device=device)
    sc_ids = torch.tensor(token_meta["s_c_ids"], dtype=torch.long, device=device)

    pre_ids = prompt_ids + [sid_begin_id]
    pre_t = torch.tensor([pre_ids], dtype=torch.long, device=device)
    L0 = pre_t.shape[1]
    out0 = model(input_ids=pre_t, use_cache=True)
    past_kv = out0.past_key_values
    logp_a_full = F.log_softmax(out0.logits[0, -1, :].float(), dim=-1)
    logp_a = logp_a_full[sa_ids].cpu().numpy()
    del out0, logp_a_full

    valid_a = trie["valid_a"]
    a_scores = logp_a[valid_a]
    k1 = min(num_beams, len(valid_a))
    top_k1_pos = np.argpartition(-a_scores, k1 - 1)[:k1]
    top_k1_pos = top_k1_pos[np.argsort(-a_scores[top_k1_pos])]
    beam_a = [int(valid_a[p]) for p in top_k1_pos]
    beam_scores_a = [float(a_scores[p]) for p in top_k1_pos]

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
    logp_b_all = np.concatenate(logp_b_chunks, axis=0)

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
    logp_c_all = np.concatenate(logp_c_chunks, axis=0)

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
def constrained_beam_ab_prefix(
    model,
    prompt_ids: List[int],
    token_meta: dict,
    trie: dict,
    device: torch.device,
    num_beams: int = 8,
    beam_chunk: int = 8,
) -> List[Tuple[int, int, float]]:
    """Think-Ahead Stage 1: decode ONLY the first two SID tokens (s_a, s_b)."""
    sid_begin_id = int(token_meta["sid_begin_id"])
    sa_ids = torch.tensor(token_meta["s_a_ids"], dtype=torch.long, device=device)
    sb_ids = torch.tensor(token_meta["s_b_ids"], dtype=torch.long, device=device)

    pre_ids = prompt_ids + [sid_begin_id]
    pre_t = torch.tensor([pre_ids], dtype=torch.long, device=device)
    L0 = pre_t.shape[1]
    out0 = model(input_ids=pre_t, use_cache=True)
    past_kv = out0.past_key_values
    logp_a_full = F.log_softmax(out0.logits[0, -1, :].float(), dim=-1)
    logp_a = logp_a_full[sa_ids].cpu().numpy()
    del out0, logp_a_full

    valid_a = trie["valid_a"]
    a_scores = logp_a[valid_a]
    k1 = min(num_beams, len(valid_a))
    top_k1_pos = np.argpartition(-a_scores, k1 - 1)[:k1]
    top_k1_pos = top_k1_pos[np.argsort(-a_scores[top_k1_pos])]
    beam_a = [int(valid_a[p]) for p in top_k1_pos]
    beam_scores_a = [float(a_scores[p]) for p in top_k1_pos]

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
    del past_kv
    logp_b_all = np.concatenate(logp_b_chunks, axis=0)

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
            cand_ab.append((a_val, int(vb[p]), float(sc[p])))

    cand_ab.sort(key=lambda x: -x[2])
    return cand_ab[:num_beams]


@torch.no_grad()
def constrained_beam_c_given_ab(
    model,
    prompt_ids: List[int],
    prefix_ab_list: List[Tuple[int, int]],
    token_meta: dict,
    trie: dict,
    device: torch.device,
    num_beams: int = 32,
    beam_chunk: int = 8,
) -> List[Tuple[int, int, int, float]]:
    """
    Think-Ahead Stage 2: Online real-time finalization.
    Given cached prefix set C_u = [(a, b), ...], score (a, b) under the online model
    and decode ONLY the final SID token s_c restricted to C_u.
    """
    if not prefix_ab_list:
        return constrained_beam_k_sid(model, prompt_ids, token_meta, trie, device, num_beams=num_beams, beam_chunk=beam_chunk)

    sid_begin_id = int(token_meta["sid_begin_id"])
    sa_ids = torch.tensor(token_meta["s_a_ids"], dtype=torch.long, device=device)
    sb_ids = torch.tensor(token_meta["s_b_ids"], dtype=torch.long, device=device)
    sc_ids = torch.tensor(token_meta["s_c_ids"], dtype=torch.long, device=device)

    pre_ids = prompt_ids + [sid_begin_id]
    pre_t = torch.tensor([pre_ids], dtype=torch.long, device=device)
    L0 = pre_t.shape[1]
    out0 = model(input_ids=pre_t, use_cache=True)
    past_kv = out0.past_key_values
    logp_a_full = F.log_softmax(out0.logits[0, -1, :].float(), dim=-1)
    logp_a = logp_a_full[sa_ids].cpu().numpy()
    del out0, logp_a_full

    k2 = len(prefix_ab_list)
    cand_abc = []
    ab_to_c = trie["ab_to_c"]
    for start in range(0, k2, beam_chunk):
        end = min(start + beam_chunk, k2)
        c_bs = end - start
        chunk_kv = _repeat_dynamic_cache(past_kv, c_bs)
        batch_ab = prefix_ab_list[start:end]
        inp_ab = torch.tensor(
            [[token_meta["s_a_ids"][a], token_meta["s_b_ids"][b]] for a, b in batch_ab],
            dtype=torch.long,
            device=device,
        )
        attn_2 = torch.ones((c_bs, L0 + 2), dtype=torch.long, device=device)
        pos_2 = torch.arange(L0, L0 + 2, dtype=torch.long, device=device).unsqueeze(0).expand(c_bs, -1)
        out2 = model(input_ids=inp_ab, attention_mask=attn_2, position_ids=pos_2, past_key_values=chunk_kv, use_cache=False)
        # logits[:, 0, :] predicts s_b given s_a; logits[:, 1, :] predicts s_c given [s_a, s_b]
        lp_b = F.log_softmax(out2.logits[:, 0, :].float(), dim=-1)[:, sb_ids].cpu().numpy()
        lp_c = F.log_softmax(out2.logits[:, 1, :].float(), dim=-1)[:, sc_ids].cpu().numpy()
        del chunk_kv, out2
        for bi, (a_val, b_val) in enumerate(batch_ab):
            vc = ab_to_c.get(a_val * CODEBOOK_SIZE + b_val)
            if vc is None or len(vc) == 0:
                continue
            score_ab = float(logp_a[a_val]) + float(lp_b[bi, b_val])
            sc = score_ab + lp_c[bi, vc]
            take = min(num_beams, len(vc))
            idx_local = np.argpartition(-sc, take - 1)[:take] if take < len(vc) else np.arange(len(vc))
            for p in idx_local:
                cand_abc.append((a_val, b_val, int(vc[p]), float(sc[p])))
    del past_kv
    cand_abc.sort(key=lambda x: -x[3])
    return cand_abc[:num_beams]


def has_leakage(text: str) -> bool:
    for pat in LEAKAGE_PATTERNS:
        if pat.search(text):
            return True
    return False


def count_sid_refs(text: str) -> int:
    return len(SID_PATTERN.findall(text))

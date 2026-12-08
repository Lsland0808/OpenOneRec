import math
import random
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Set, Tuple

import torch
import torch.nn.functional as F

from transformers import DynamicCache


def _expand_pkv(past_key_values, batch_size: int):
    cache = DynamicCache()
    if hasattr(past_key_values, "key_cache"):
        for idx in range(len(past_key_values.key_cache)):
            k = past_key_values.key_cache[idx].expand(batch_size, -1, -1, -1).contiguous()
            v = past_key_values.value_cache[idx].expand(batch_size, -1, -1, -1).contiguous()
            cache.update(k, v, idx)
    else:
        for idx, (k, v) in enumerate(past_key_values):
            cache.update(
                k.expand(batch_size, -1, -1, -1).contiguous(),
                v.expand(batch_size, -1, -1, -1).contiguous(),
                idx,
            )
    return cache

from phase4_4.sid_utils import (
    get_sid_log_prior,
    parse_think_and_sid,
    sid_tuple_to_token_ids,
)


class HardNegativeMiner:
    """Fast SID-prefix neighbor + popularity hard negative sampler for R_rank."""

    def __init__(self, target_sids: List[Tuple[int, int, int]], seed: int = 42):
        self.rng = random.Random(seed)
        self.l2_map: Dict[Tuple[int, int], List[Tuple[int, int, int]]] = defaultdict(list)
        self.l1_map: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)
        cnt = Counter(target_sids)
        seen = set()
        for t in target_sids:
            if t in seen:
                continue
            seen.add(t)
            self.l2_map[(t[0], t[1])].append(t)
            self.l1_map[t[0]].append(t)
        self.pop_pool = [t for t, _ in cnt.most_common(500)]
        if not self.pop_pool:
            self.pop_pool = [(0, 0, 0)]

    def sample(self, pos_sid: Tuple[int, int, int], k: int = 5) -> List[Tuple[int, int, int]]:
        negs = []
        used = {pos_sid}

        # 1) Same (s_a, s_b) neighbors
        c2 = [t for t in self.l2_map.get((pos_sid[0], pos_sid[1]), []) if t not in used]
        if c2:
            pick = self.rng.sample(c2, min(2, len(c2)))
            for t in pick:
                negs.append(t)
                used.add(t)

        # 2) Same s_a neighbors
        if len(negs) < k - 1:
            c1 = self.l1_map.get(pos_sid[0], [])
            for _ in range(min(20, len(c1))):
                if len(negs) >= k - 1:
                    break
                t = self.rng.choice(c1)
                if t not in used:
                    negs.append(t)
                    used.add(t)

        # 3) Popularity fill
        for _ in range(50):
            if len(negs) >= k:
                break
            t = self.rng.choice(self.pop_pool)
            if t not in used:
                negs.append(t)
                used.add(t)

        while len(negs) < k:
            negs.append(self.pop_pool[0])
        return negs[:k]


@torch.no_grad()
def score_pos_and_hard_negs_kv(
    model,
    tokenizer,
    prefix_text: str,
    pos_sid: Tuple[int, int, int],
    neg_sids: List[Tuple[int, int, int]],
    priors_domain: Dict[str, float],
    device: torch.device,
    alpha: float = 0.2,
) -> Tuple[float, float, Tuple[int, int, int]]:
    """
    Reuse prefix KV-Cache once to score [pos_sid] + neg_sids (total 1+K=6 candidates).
    Returns (s_pos, max_s_neg, top1_sid).
    """
    cands = [pos_sid] + neg_sids
    K = len(cands)
    enc = tokenizer(prefix_text, return_tensors="pt", truncation=True, max_length=1150, add_special_tokens=False).to(device)
    out_p = model(input_ids=enc["input_ids"], use_cache=True)
    last_logp = F.log_softmax(out_p.logits[:, -1, :].float(), dim=-1)

    cand_tok = torch.tensor([sid_tuple_to_token_ids(*t) for t in cands], dtype=torch.long, device=device)
    lp0 = last_logp[0, cand_tok[:, 0]]

    pkv = _expand_pkv(out_p.past_key_values, K)
    out_c = model(input_ids=cand_tok[:, :4], past_key_values=pkv, use_cache=False)
    cand_lp = F.log_softmax(out_c.logits.float(), dim=-1)
    lp_rest = cand_lp.gather(-1, cand_tok[:, 1:5].unsqueeze(-1)).squeeze(-1)
    raw_ll = ((lp0 + lp_rest.sum(dim=-1)) / 5.0).cpu().tolist()

    scores = [ll - alpha * get_sid_log_prior(priors_domain, t) for ll, t in zip(raw_ll, cands)]
    s_pos = scores[0]
    max_s_neg = max(scores[1:]) if len(scores) > 1 else s_pos - 1.0
    best_idx = max(range(K), key=lambda i: scores[i])
    return s_pos, max_s_neg, cands[best_idx]


def compute_verifiable_reward(
    gen_text: str,
    think_tok_len: int,
    target_sid: Tuple[int, int, int],
    neg_hist_sids: Set[Tuple[int, int, int]],
    domain: str,
    reward_cfg: dict,
    rank_info: Optional[Tuple[float, float, Tuple[int, int, int]]] = None,
) -> Tuple[float, dict]:
    think_body, pred_sid = parse_think_and_sid(gen_text)
    fmt_ok = (think_body is not None) and (len(think_body) >= 10) and (pred_sid is not None)

    r_format = 0.2 if fmt_ok else -1.0

    # Hierarchical SID hit
    r_hit = 0.0
    if pred_sid is not None:
        if pred_sid == target_sid:
            r_hit = 1.0
        elif pred_sid[0] == target_sid[0] and pred_sid[1] == target_sid[1]:
            r_hit = 0.35
        elif pred_sid[0] == target_sid[0]:
            r_hit = 0.15

    # Ranking margin reward
    r_rank = 0.0
    top1_sid = pred_sid
    if fmt_ok and rank_info is not None:
        s_pos, max_s_neg, top1_sid = rank_info
        tau = float(reward_cfg.get("tau_rank", 1.0))
        margin = max(-20.0, min(20.0, tau * (s_pos - max_s_neg)))
        r_rank = 1.0 / (1.0 + math.exp(-margin))

    # Negative feedback avoidance penalty (exact or L2 prefix conflict)
    r_neg = 0.0
    if neg_hist_sids:
        neg_l2 = {(a, b) for (a, b, _) in neg_hist_sids}
        conflict = False
        for cand in (pred_sid, top1_sid):
            if cand is not None and (cand in neg_hist_sids or (cand[0], cand[1]) in neg_l2):
                conflict = True
                break
        if conflict:
            r_neg = float(reward_cfg.get("neg_penalty", 0.5))

    # Thinking length regularization
    len_thr = int(reward_cfg.get("len_threshold", 160))
    r_len = max(0.0, float(think_tok_len - len_thr) / float(max(len_thr, 1)))

    w_d = float(reward_cfg["w_ad"]) if domain == "ad" else float(reward_cfg["w_video"])
    lam_rank = float(reward_cfg.get("lambda_rank", 0.5))
    lam_neg = float(reward_cfg.get("lambda_neg", 1.0))
    lam_len = float(reward_cfg.get("lambda_len", 0.2))

    total = r_format + w_d * (r_hit + lam_rank * r_rank) - lam_neg * r_neg - lam_len * r_len
    info = {
        "total": total,
        "r_format": r_format,
        "r_hit": r_hit,
        "r_rank": r_rank,
        "r_neg": r_neg,
        "r_len": r_len,
        "fmt_ok": fmt_ok,
    }
    return total, info

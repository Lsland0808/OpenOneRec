import numpy as np
import torch
from candidate_trie import conditional
from common import CFG


def tokens(m, pids, meta):
    paths = []
    for pid in pids:
        a, b, c = m.get_tuple(int(pid))
        paths.append(
            (
                meta["sid_begin_id"],
                meta["s_a_ids"][a],
                meta["s_b_ids"][b],
                meta["s_c_ids"][c],
                meta["sid_end_id"],
            )
        )
    return paths


@torch.inference_mode()
def forward(model, ids, paths, size):
    from phase2_2.engine_utils import _repeat_dynamic_cache

    device = model.device
    x = torch.tensor([ids], device=device)
    pre = model(input_ids=x, use_cache=True)
    kv = pre.past_key_values
    first = pre.logits[0, -1].float().log_softmax(-1)[paths[0][0]]
    del pre
    rows = []
    for i in range(0, len(paths), size):
        t = torch.tensor(paths[i : i + size], device=device)
        n = len(t)
        out = model(
            input_ids=t[:, :4],
            attention_mask=torch.ones(
                (n, len(ids) + 4), dtype=torch.long, device=device
            ),
            position_ids=torch.arange(len(ids), len(ids) + 4, device=device).expand(
                n, -1
            ),
            past_key_values=_repeat_dynamic_cache(kv, n),
            use_cache=False,
        )
        rows.append(
            out.logits.float().log_softmax(-1).gather(-1, t[:, 1:, None]).squeeze(-1)
        )
        del out
    lp = torch.cat(rows)
    ll = (first + lp.sum(-1)).cpu().numpy().astype(float)
    trie = conditional([p[1:4] for p in paths], lp[:, :3].cpu().numpy())
    return ll, trie


def score(model, ids, paths):
    # Keep Phase 2-2 batch geometry. conditional() already collapses shared edges.
    _, first = np.unique(paths, axis=0, return_index=True)
    for size in CFG["chunks"]:
        try:
            ll, trie = forward(model, ids, paths, size)
            assert np.isfinite(ll).all() and np.isclose(np.exp(trie[first]).sum(), 1)
            return ll, trie, size
        except torch.cuda.OutOfMemoryError:
            if size == 1:
                raise
        torch.cuda.empty_cache()


@torch.inference_mode()
def independent(model, ids, path):
    x = torch.tensor([ids + list(path[:-1])], device=model.device)
    logits = model(input_ids=x, use_cache=False).logits[0, -5:].float()
    return logits.log_softmax(-1)[range(5), list(path)].sum().item()

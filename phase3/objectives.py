import numpy as np
from scipy.special import expit
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score
import torch
from torch.nn import functional as F


def loss(z, d, mode):
    z = z.float()
    y = torch.zeros_like(z)
    y[:, 0] = 1
    bce = F.binary_cross_entropy_with_logits(z, y, reduction="none")
    ad = bce
    if "focal" in mode:
        ad = ad * (1 - (-bce).exp()).square()
    ad = ad.mean(1)
    if "pair" in mode:
        ad = ad + 0.3 * F.softplus(z[:, 1:] - z[:, :1]).mean(1)
    if "list" in mode:
        ad = ad - 0.3 * z.log_softmax(-1)[:, 0]
    return torch.where(d.bool(), ad, bce.mean(1)).mean()


def nll(y, z):
    return float((np.logaddexp(0, z) - y * z).mean())


def temperature(y, z):
    r = minimize_scalar(lambda t: nll(y, z / t), bounds=(0.05, 50), method="bounded")
    return float(r.x) if r.fun < nll(y, z) else 1.0


def reliability(y, z):
    p = expit(z)
    bins = np.minimum((p * 15).astype(int), 14).flatten()
    err = np.bincount(bins, weights=(p - y).flatten())
    return dict(
        ece=float(abs(err).sum() / y.size),
        brier=float(((p - y) ** 2).mean()),
        logloss=nll(y, z),
    )


def metrics(y, z):
    if not len(y):
        return dict(n=0)
    p = z[y == 1][:, None]
    rank = 1 + ((z > p) | ((z == p) & (y.cumsum(1) == 0))).sum(1)
    hit = rank <= 10
    return dict(
        n=len(y),
        auc=float(roc_auc_score(y.ravel(), z.ravel())),
        gauc=float((((z < p) + 0.5 * (z == p)).sum(1) - 0.5).mean() / (y.shape[1] - 1)),
        ndcg=float((hit / np.log2(rank + 1)).mean()),
        mrr=float((hit / rank).mean()),
        hr=float(hit.mean()),
    )


def evaluate(ev, z, n, covered, temp):
    y = ev["y"]
    assert np.isfinite(z).all()
    pid = ev["x"]["c"].numpy()[y == 1]
    masks = {
        "oov": pid >= n,
        "in_vocab": pid < n,
        "caption": covered[pid],
        "missing_caption": ~covered[pid],
    }
    for name in ["cold_0", "sparse_1_5", "freq_gt5"]:
        masks[name] = ev["bucket"] == name
    detail = {k: metrics(y[m], z[m]) for k, m in masks.items() if m.any()}
    for key in ["sasrec_hard", "sid_neighbor"]:
        m = (y == 1) | np.char.startswith(ev["source"].astype(str), key)
        if m.sum() > len(y):
            detail[key] = dict(auc=float(roc_auc_score(y[m], z[m])))
    return dict(
        **metrics(y, z),
        slices=detail,
        raw=reliability(y, z),
        scaled=reliability(y, z / temp),
        temperature=temp
    )

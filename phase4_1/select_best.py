import numpy as np
from sklearn.metrics import roc_auc_score


def perquery(y, s):
    # Phase 0 stable sorting, GAUC ties get half credit.
    assert np.all(y.sum(1) == 1)
    pos = s[y.astype(bool)][:, None]
    g = ((s < pos).sum(1) + 0.5 * ((s == pos).sum(1) - 1)) / (s.shape[1] - 1)
    rank = (
        np.take_along_axis(y, np.argsort(-s, axis=1, kind="stable"), axis=1).argmax(1)
        + 1
    )
    return np.stack(
        [
            g,
            (rank <= 10) / np.log2(1 + rank),
            (rank <= 10) / rank,
            rank == 1,
            rank <= 10,
        ],
        axis=1,
    )


def metrics(y, s):
    vals = perquery(y, s).mean(0)
    return dict(
        zip(["gauc", "ndcg@10", "mrr@10", "hr@1", "hr@10"], vals),
        auc=float(roc_auc_score(y.ravel(), s.ravel())),
        num_samples=len(y),
    )


def best(rows):
    rows = [r for r in rows if r["p"] < 4]
    for key in ["gauc", "ndcg@10"]:
        top = max(r[key] for r in rows)
        rows = [r for r in rows if r[key] >= top - 0.0005]
    return min(rows, key=lambda r: (r["mean_ms"], r["p"], r["s"], r["alpha"]))


def adjust(scores, logprior, alpha):
    return scores - alpha * logprior if alpha else scores


def bootstrap(uid, y, s, b, n, seed):
    delta = perquery(y, s)[:, :2] - perquery(y, b)[:, :2]
    _, i = np.unique(uid, return_inverse=True)
    sizes = np.bincount(i)
    sums = np.zeros((len(sizes), 2))
    np.add.at(sums, i, delta)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n):
        k = rng.integers(len(sizes), size=len(sizes))
        values.append(sums[k].sum(0) / sizes[k].sum())
    return {
        key: dict(
            delta=delta.mean(0)[j],
            ci95=np.percentile(values, [2.5, 97.5], axis=0)[:, j].tolist(),
        )
        for j, key in enumerate(["gauc", "ndcg@10"])
    }

import numpy as np


def conditional(paths, logp):
    # log softmax over the full vocabulary differs by a common offset at each prefix.
    children = {}
    for i, path in enumerate(paths):
        for j, node in enumerate(path):
            children.setdefault(tuple(path[:j]), {}).setdefault(node, float(logp[i, j]))
    edges = {}
    for prefix, sub in children.items():
        norm = np.logaddexp.reduce(list(sub.values()))
        for token, value in sub.items():
            edges[prefix + (token,)] = value - norm
    return np.array(
        [sum(edges[tuple(path[: j + 1])] for j in range(len(path))) for path in paths]
    )

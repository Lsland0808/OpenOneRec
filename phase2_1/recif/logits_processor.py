import torch
from transformers import LogitsProcessor
from common import DEVICE


class PrefixTrie(LogitsProcessor):
    """Dense first two levels, sorted last-level edges on device."""

    def __init__(self, codes, k=8192):
        self.k = k
        self.codes = torch.as_tensor(codes, dtype=torch.long, device=DEVICE)
        self.second = torch.zeros(k * k, dtype=torch.bool, device=DEVICE)
        self.second[self.codes // k] = True
        self.second = self.second.view(k, k)
        self.first = self.second.any(1)

    def __call__(self, input_ids, scores):
        d = input_ids.size(1) - 1
        k = self.k
        if d == 0:
            allowed = self.first
        elif d == 1:
            allowed = self.second[input_ids[:, 1]]
        else:
            prefix = input_ids[:, 1] * k + input_ids[:, 2] - k
            lo = torch.searchsorted(self.codes, prefix * k)
            hi = torch.searchsorted(self.codes, (prefix + 1) * k)
            lengths = hi - lo
            row = torch.repeat_interleave(
                torch.arange(len(lo), device=lo.device), lengths
            )
            col = (
                torch.arange(len(row), device=lo.device) + (hi - lengths.cumsum(0))[row]
            )
            allowed = torch.zeros((len(lo), k), device=lo.device, dtype=torch.bool)
            allowed[row, self.codes[col] % k] = True
        scores[:, : d * k] = -torch.inf
        scores[:, (d + 1) * k :] = -torch.inf
        scores[:, d * k : (d + 1) * k].masked_fill_(~allowed, -torch.inf)
        return scores

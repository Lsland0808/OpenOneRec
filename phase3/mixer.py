import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, w, kind):
        super().__init__()
        self.norm = nn.LayerNorm(w)
        self.out = nn.LayerNorm(w)
        # Per-token weights. Exchange each head with the matching token.
        self.up = nn.Parameter(torch.randn(8, w, 4 * w) / w**0.5)
        self.down = nn.Parameter(torch.randn(8, 4 * w, w) / (4 * w) ** 0.5)
        if kind != "dense":
            self.router = nn.Linear(w, 4)
            if kind == "domain":
                self.bias = nn.Embedding(2, 4)
            self.experts = nn.ModuleList(
                [
                    nn.Sequential(nn.Linear(w, 4 * w), nn.GELU(), nn.Linear(4 * w, w))
                    for _ in range(4)
                ]
            )

    def forward(self, x, d):
        n, t, w = x.shape
        x = self.norm(x + x.reshape(n, t, t, w // t).transpose(1, 2).reshape_as(x))
        z = torch.bmm(
            torch.nn.functional.gelu(torch.bmm(x.transpose(0, 1), self.up)), self.down
        ).transpose(0, 1)
        self.balance = x.new_zeros(())
        if hasattr(self, "router"):
            logits = self.router(x)
            if hasattr(self, "bias"):
                logits = logits + self.bias(d)[:, None]
            prob = logits.float().softmax(-1).flatten(0, 1)
            weight, choice = prob.max(-1)
            freq = torch.nn.functional.one_hot(choice, 4).float().mean(0)
            self.load = freq.detach()
            self.balance = 4 * (freq * prob.mean(0)).sum()
            routed = torch.zeros_like(x.flatten(0, 1))
            for j, expert in enumerate(self.experts):
                ix = torch.where(choice == j)[0]
                result = expert(x.flatten(0, 1)[ix]) * weight[ix, None]
                routed.index_copy_(0, ix, result.to(routed.dtype))
            z = z + routed.view_as(x)
        return self.out(x + z)


class Mixer(nn.Module):
    def __init__(self, kind, width, depth):
        super().__init__()
        self.proj = nn.Linear(128, width)
        self.blocks = nn.ModuleList([Block(width, kind) for _ in range(depth)])
        self.head = nn.Linear(width * 8, 1)

    def forward(self, x, d):
        b, k = x.shape[:2]
        x = self.proj(x.flatten(0, 1))
        dom = d.repeat_interleave(k)
        for layer in self.blocks:
            x = layer(x, dom)
        self.balance = torch.stack([l.balance for l in self.blocks]).mean()
        return self.head(x.flatten(1)).reshape(b, k)

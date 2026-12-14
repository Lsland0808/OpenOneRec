import torch
from torch import nn
import data
from model_din_dcnv2 import DINAttention, LowRankCrossNetV2
from model_ple_din import PLEDIN


class Ranker(PLEDIN):
    def __init__(self, n, cfg, sid=None, cap=None):
        super().__init__(n)
        self.cfg = cfg
        self.register_buffer("sid", sid if cfg.get("sid") else None, persistent=False)
        # Frozen lookup may remain on the host if the active catalog exceeds GPU budget.
        self.cap = cap if cfg.get("cap") else None
        if self.sid is not None:
            self.levels = nn.ModuleList(
                [nn.Embedding(int(m) + 1, 64, padding_idx=0) for m in sid.amax(0)]
            )
            self.semantic = nn.Linear(192, 128, bias=False)
        if self.cap is not None:
            self.text = nn.Linear(1024, 128, bias=False)
        if self.sid is not None or self.cap is not None:
            self.fuse = nn.Linear(386, 128 if cfg.get("concat") else 256, bias=False)
        self.att = nn.ModuleList(
            [DINAttention(128, 64) for _ in range(cfg.get("fb", 0))]
        )
        self.weights = nn.ModuleList([nn.Linear(256, 128) for _ in self.att])
        if cfg.get("gate"):
            self.transfer = nn.Linear(386, 128)
        self.kind = cfg.get("kind", "ple")
        if self.kind != "ple":
            del self.ple_layers, self.tower_a, self.tower_v
            if self.kind == "dcn":
                self.cross = LowRankCrossNetV2(704)
                self.deep = nn.Sequential(
                    nn.Linear(704, 256),
                    nn.SiLU(),
                    nn.Dropout(0.2),
                    nn.Linear(256, 128),
                    nn.SiLU(),
                )
                self.head = nn.Linear(832, 1)
            else:
                from mixer import Mixer

                del self.in_ln
                self.mixer = Mixer(
                    self.kind, cfg.get("width", 128), cfg.get("depth", 2)
                )

    def embed(self, i):
        e = self.item_emb(i.masked_fill(i >= self.vocab_size, 1))
        s = t = torch.zeros_like(e)
        if self.sid is not None:
            ids = self.sid[i]
            s = self.semantic(
                torch.cat([emb(ids[..., j]) for j, emb in enumerate(self.levels)], -1)
            )
        if self.cap is not None:
            t = self.text(
                self.cap[i.to(self.cap.device)].to(device=e.device, dtype=e.dtype)
            )
        if hasattr(self, "fuse"):
            meta = torch.stack([s.ne(0).any(-1), t.ne(0).any(-1)], -1)
            v = self.fuse(torch.cat([e, s, t, meta.to(e.dtype)], -1))
            if self.cfg.get("concat"):
                e = torch.where(meta.any(-1, keepdim=True), v, e)
            else:
                gs, gt = v.sigmoid().chunk(2, -1)
                e = e + s * gs + t * gt
        return e, s, t

    def forward(self, c, h, a, d, b, l, f):
        e, s, t = self.embed(c)
        hist = self.embed(h)[0]
        u = self.din_pri(e, hist, h != 0)
        aux = self.din_aux(e, self.embed(a)[0], a != 0)
        pos = neg = torch.zeros_like(u)
        for j, (att, gate) in enumerate(zip(self.att, self.weights)):
            v = att(e, hist, f[:, j] & (h != 0))
            v = v * gate(torch.cat([e, v], -1)).sigmoid()
            if j == 0:
                pos = v
            else:
                neg = v
        u = u + pos - neg
        if self.cfg.get("gate"):
            g = self.transfer(
                torch.cat([e, u, aux, l[:, None].expand(-1, c.size(1), -1)], -1)
            ).sigmoid()
            g = torch.where((l[:, 0] == 0)[:, None, None], 0.0, g)
            g = torch.where(((d == 0) | (l[:, 1] == 0))[:, None, None], 1.0, g)
            u, aux = u * g, aux * (1 - g)
        ctx = torch.cat(
            [
                self.domain_emb(d),
                self.pri_len_emb(b[:, 0]),
                self.aux_len_emb(b[:, 1]),
                self.dense_proj(l),
            ],
            -1,
        )[:, None].expand(-1, c.size(1), -1)
        if hasattr(self, "mixer"):
            return self.mixer(
                torch.stack(
                    [e, s, t, u, pos, neg, aux, torch.nn.functional.pad(ctx, (0, 64))],
                    2,
                ),
                d,
            )
        x = self.in_ln(torch.cat([e, u, aux, e * u, e * aux, ctx], -1))
        if self.kind == "dcn":
            return self.head(torch.cat([self.cross(x), self.deep(x)], -1)).squeeze(-1)
        v = w = z = x
        for layer in self.ple_layers:
            v, w, z = layer(v, w, z)
        return torch.where(
            d[:, None].bool(), self.tower_a(w).squeeze(-1), self.tower_v(v).squeeze(-1)
        )

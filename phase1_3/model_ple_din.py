import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/root/lixuanlin/project2/Phase0/OpenOneRec/phase1_2")
from model_din_dcnv2 import DINAttention


class ExpertMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )
        self.skip = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + self.skip(x)


class CGCLayer(nn.Module):
    """
    Customized Gate Control (CGC) layer for Video (domain=0) & Ad (domain=1).
    Each domain gate attends to (domain_specific_experts + shared_experts).
    The shared gate attends to all experts (video + ad + shared) for next layer.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_shared: int = 2,
        num_specific: int = 2,
        dropout: float = 0.2,
        is_last: bool = False,
    ):
        super().__init__()
        self.is_last = is_last
        self.v_experts = nn.ModuleList([ExpertMLP(in_dim, out_dim, dropout) for _ in range(num_specific)])
        self.a_experts = nn.ModuleList([ExpertMLP(in_dim, out_dim, dropout) for _ in range(num_specific)])
        self.s_experts = nn.ModuleList([ExpertMLP(in_dim, out_dim, dropout) for _ in range(num_shared)])

        n_v_total = num_specific + num_shared
        n_a_total = num_specific + num_shared
        n_all = 2 * num_specific + num_shared

        self.gate_v = nn.Linear(in_dim, n_v_total)
        self.gate_a = nn.Linear(in_dim, n_a_total)
        self.gate_s = nn.Linear(in_dim, n_all) if not is_last else None

    def _mix(self, gate_logits: torch.Tensor, expert_outs: list[torch.Tensor]) -> torch.Tensor:
        # gate_logits: [..., E], expert_outs: list of E tensors [..., D]
        w = torch.softmax(gate_logits.float(), dim=-1).to(expert_outs[0].dtype)  # [..., E]
        stacked = torch.stack(expert_outs, dim=-2)                               # [..., E, D]
        return torch.sum(w.unsqueeze(-1) * stacked, dim=-2)                      # [..., D]

    def forward(self, x_v: torch.Tensor, x_a: torch.Tensor, x_s: torch.Tensor):
        v_outs = [e(x_v) for e in self.v_experts]
        a_outs = [e(x_a) for e in self.a_experts]
        s_outs = [e(x_s) for e in self.s_experts]

        out_v = self._mix(self.gate_v(x_v), v_outs + s_outs)
        out_a = self._mix(self.gate_a(x_a), a_outs + s_outs)
        out_s = None if self.is_last else self._mix(self.gate_s(x_s), v_outs + a_outs + s_outs)
        return out_v, out_a, out_s


class PLEDIN(nn.Module):
    """
    Phase 1-3 Baseline 3: Multi-Domain PLE + DIN (Tier 1 information boundary).
    Directly compares against Phase 1-2 DIN+DCN-V2 on identical inputs & negative sampling.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        din_hidden: int = 64,
        ple_layers: int = 2,
        expert_dim: int = 256,
        num_shared_experts: int = 2,
        num_specific_experts: int = 2,
        tower_hidden: int = 128,
        dropout: float = 0.2,
        use_aux: bool = True,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.use_aux = use_aux

        self.item_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.domain_emb = nn.Embedding(2, 16)
        self.pri_len_emb = nn.Embedding(6, 16)
        self.aux_len_emb = nn.Embedding(6, 16)
        self.dense_proj = nn.Sequential(nn.Linear(2, 16), nn.LayerNorm(16), nn.ReLU())

        self.din_pri = DINAttention(d_model, din_hidden)
        self.din_aux = DINAttention(d_model, din_hidden) if use_aux else None

        in_dim = (5 * d_model if use_aux else 3 * d_model) + 64
        self.in_ln = nn.LayerNorm(in_dim)

        layers = []
        cur_dim = in_dim
        for i in range(ple_layers):
            layers.append(
                CGCLayer(
                    in_dim=cur_dim,
                    out_dim=expert_dim,
                    num_shared=num_shared_experts,
                    num_specific=num_specific_experts,
                    dropout=dropout,
                    is_last=(i == ple_layers - 1),
                )
            )
            cur_dim = expert_dim
        self.ple_layers = nn.ModuleList(layers)

        self.tower_v = nn.Sequential(
            nn.Linear(expert_dim, tower_hidden),
            nn.LayerNorm(tower_hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(tower_hidden, 1),
        )
        self.tower_a = nn.Sequential(
            nn.Linear(expert_dim, tower_hidden),
            nn.LayerNorm(tower_hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(tower_hidden, 1),
        )
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.item_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.item_emb.weight[0].zero_()
        nn.init.normal_(self.domain_emb.weight, mean=0.0, std=0.05)
        nn.init.normal_(self.pri_len_emb.weight, mean=0.0, std=0.05)
        nn.init.normal_(self.aux_len_emb.weight, mean=0.0, std=0.05)

    def forward(
        self,
        cand_ids: torch.Tensor,
        hist_pri: torch.Tensor,
        domain_id: torch.Tensor,
        pri_len_bkt: torch.Tensor,
        aux_len_bkt: torch.Tensor,
        dense: torch.Tensor,
        hist_aux: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, K = cand_ids.shape
        e_t = self.item_emb(cand_ids)
        e_pri = self.item_emb(hist_pri)
        mask_pri = hist_pri != 0
        u_pri = self.din_pri(e_t, e_pri, mask_pri)

        ctx = torch.cat(
            [
                self.domain_emb(domain_id),
                self.pri_len_emb(pri_len_bkt),
                self.aux_len_emb(aux_len_bkt),
                self.dense_proj(dense),
            ],
            dim=-1,
        )
        ctx_bk = ctx.unsqueeze(1).expand(B, K, -1)

        if self.use_aux:
            assert hist_aux is not None
            e_aux = self.item_emb(hist_aux)
            mask_aux = hist_aux != 0
            u_aux = self.din_aux(e_t, e_aux, mask_aux)
            x0 = torch.cat([e_t, u_pri, u_aux, e_t * u_pri, e_t * u_aux, ctx_bk], dim=-1)
        else:
            x0 = torch.cat([e_t, u_pri, e_t * u_pri, ctx_bk], dim=-1)

        x0 = self.in_ln(x0)
        x_v, x_a, x_s = x0, x0, x0
        for layer in self.ple_layers:
            x_v, x_a, x_s = layer(x_v, x_a, x_s)

        logits_v = self.tower_v(x_v).squeeze(-1)  # [B, K]
        logits_a = self.tower_a(x_a).squeeze(-1)  # [B, K]

        is_ad = (domain_id == 1).unsqueeze(1)     # [B, 1]
        logits = torch.where(is_ad, logits_a, logits_v)
        return logits


def _run_unit_tests():
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for use_aux in (False, True):
        m = PLEDIN(vocab_size=10000, d_model=128, use_aux=use_aux).to(device)
        m.eval()
        B, K, L = 8, 16, 50
        cand = torch.randint(2, 9999, (B, K), device=device)
        h_pri = torch.randint(2, 9999, (B, L), device=device)
        h_pri[0, :] = 0
        h_aux = torch.randint(2, 9999, (B, 50), device=device) if use_aux else None
        if use_aux:
            h_aux[0, :] = 0
        dom = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1], device=device)
        pb = torch.randint(0, 6, (B,), device=device)
        ab = torch.randint(0, 6, (B,), device=device)
        dn = torch.randn(B, 2, device=device)

        with torch.no_grad():
            out1 = m(cand, h_pri, dom, pb, ab, dn, h_aux)
            assert torch.isfinite(out1).all()
            orig0 = m.item_emb.weight[0].clone()
            m.item_emb.weight[0].fill_(99.0)
            out2 = m(cand, h_pri, dom, pb, ab, dn, h_aux)
            m.item_emb.weight[0].copy_(orig0)
            max_diff = (out1 - out2).abs().max().item()
            assert max_diff == 0.0, f"PAD leakage: {max_diff}"

        m.train()
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            logits = m(cand, h_pri, dom, pb, ab, dn, h_aux)
            labels = torch.zeros_like(logits)
            labels[:, 0] = 1.0
            loss = F.binary_cross_entropy_with_logits(logits.float(), labels.float())
        loss.backward()
        assert torch.isfinite(loss).all()
        print(f"[UnitTest OK] PLEDIN(use_aux={use_aux}): shape={tuple(out1.shape)}, pad_max_diff={max_diff:.1e}, loss={loss.item():.4f}")


if __name__ == "__main__":
    _run_unit_tests()

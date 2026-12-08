import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class DINAttention(nn.Module):
    """
    Mathematically equivalent, memory-efficient DIN Local Activation Unit.
    Since W_1 e_t + W_2 e_j + W_3 (e_t - e_j) + W_4 (e_t * e_j)
    = (W_1 + W_3) e_t + (W_2 - W_3) e_j + W_4 (e_t * e_j),
    factorizing into W_q(e_t) + W_k(e_j) + W_p(e_t * e_j) avoids materializing [B, K, L, 4D]
    while preserving exact DIN expressive power.
    """

    def __init__(self, d_model: int, hidden_dim: int = 64):
        super().__init__()
        self.d_model = d_model
        self.w_q = nn.Linear(d_model, hidden_dim, bias=True)
        self.w_k = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_p = nn.Linear(d_model, hidden_dim, bias=False)
        self.act = nn.PReLU(hidden_dim)
        self.out = nn.Linear(hidden_dim, 1, bias=True)
        self.scale = 1.0 / math.sqrt(d_model)

    def forward(self, query: torch.Tensor, keys: torch.Tensor, key_mask: torch.Tensor) -> torch.Tensor:
        """
        query:    [B, K, D]
        keys:     [B, L, D]
        key_mask: [B, L] bool (True = valid, False = PAD)
        returns:  [B, K, D]
        """
        # Mask PAD keys explicitly to zero before projection
        keys_clean = keys * key_mask.unsqueeze(-1).to(keys.dtype)

        q_proj = self.w_q(query).unsqueeze(2)                 # [B, K, 1, H]
        k_proj = self.w_k(keys_clean).unsqueeze(1)            # [B, 1, L, H]
        prod = query.unsqueeze(2) * keys_clean.unsqueeze(1)   # [B, K, L, D]
        p_proj = self.w_p(prod)                               # [B, K, L, H]

        h = q_proj + k_proj + p_proj                          # [B, K, L, H]
        B, K, L, H = h.shape
        h = self.act(h.reshape(-1, H)).reshape(B, K, L, H)
        scores = self.out(h).squeeze(-1) * self.scale         # [B, K, L]

        # Compute masked softmax in FP32 for numerical stability under AMP
        scores_f32 = scores.float()
        mask_b1l = key_mask.unsqueeze(1)                      # [B, 1, L]
        scores_f32 = scores_f32.masked_fill(~mask_b1l, -1e9)
        attn = torch.softmax(scores_f32, dim=-1)              # [B, K, L]
        attn = attn * mask_b1l.float()

        # Zero out completely empty sequences (cold_0 safety, prevents NaN/garbage)
        has_any = key_mask.any(dim=-1).float().view(B, 1, 1)  # [B, 1, 1]
        attn = (attn * has_any).to(keys_clean.dtype)

        out = torch.bmm(attn, keys_clean)                     # [B, K, D]
        return out


class LowRankCrossNetV2(nn.Module):
    def __init__(self, in_dim: int, num_layers: int = 3, rank: int = 64):
        super().__init__()
        self.num_layers = num_layers
        self.V = nn.ModuleList([nn.Linear(in_dim, rank, bias=False) for _ in range(num_layers)])
        self.U = nn.ModuleList([nn.Linear(rank, in_dim, bias=True) for _ in range(num_layers)])

    def forward(self, x0: torch.Tensor) -> torch.Tensor:
        xl = x0
        for v_layer, u_layer in zip(self.V, self.U):
            xl = x0 * u_layer(v_layer(xl)) + xl
        return xl


class DINDCNv2(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        din_hidden: int = 64,
        cross_layers: int = 3,
        cross_rank: int = 64,
        deep_dims: list[int] | None = None,
        dropout: float = 0.2,
        use_aux: bool = False,
    ):
        super().__init__()
        if deep_dims is None:
            deep_dims = [512, 256, 128]
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.use_aux = use_aux

        self.item_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.domain_emb = nn.Embedding(2, 16)
        self.pri_len_emb = nn.Embedding(6, 16)
        self.aux_len_emb = nn.Embedding(6, 16)
        self.dense_proj = nn.Sequential(
            nn.Linear(2, 16),
            nn.LayerNorm(16),
            nn.ReLU(),
        )

        self.din_pri = DINAttention(d_model, din_hidden)
        self.din_aux = DINAttention(d_model, din_hidden) if use_aux else None

        # x0 dim:
        # single: [e_t, u_pri, e_t*u_pri] (3*128=384) + domain(16) + pri_bkt(16) + aux_bkt(16) + dense(16) = 448
        # dual:   [e_t, u_pri, u_aux, e_t*u_pri, e_t*u_aux] (5*128=640) + 64 = 704
        in_dim = (5 * d_model if use_aux else 3 * d_model) + 64
        self.in_ln = nn.LayerNorm(in_dim)
        self.cross_net = LowRankCrossNetV2(in_dim, num_layers=cross_layers, rank=cross_rank)

        deep_layers = []
        prev = in_dim
        for h in deep_dims:
            deep_layers.extend([nn.Linear(prev, h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(dropout)])
            prev = h
        self.deep_net = nn.Sequential(*deep_layers)
        self.head = nn.Linear(in_dim + prev, 1)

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
        """
        cand_ids:    [B, K]
        hist_pri:    [B, L_pri]
        hist_aux:    [B, L_aux] or None
        domain_id:   [B]
        pri_len_bkt: [B]
        aux_len_bkt: [B]
        dense:       [B, 2]
        returns:     logits [B, K]
        """
        B, K = cand_ids.shape
        e_t = self.item_emb(cand_ids)                  # [B, K, D]
        e_pri = self.item_emb(hist_pri)                # [B, L_pri, D]
        mask_pri = hist_pri != 0                       # [B, L_pri]
        u_pri = self.din_pri(e_t, e_pri, mask_pri)     # [B, K, D]

        ctx = torch.cat(
            [
                self.domain_emb(domain_id),
                self.pri_len_emb(pri_len_bkt),
                self.aux_len_emb(aux_len_bkt),
                self.dense_proj(dense),
            ],
            dim=-1,
        )                                              # [B, 64]
        ctx_bk = ctx.unsqueeze(1).expand(B, K, -1)     # [B, K, 64]

        if self.use_aux:
            assert hist_aux is not None
            e_aux = self.item_emb(hist_aux)
            mask_aux = hist_aux != 0
            u_aux = self.din_aux(e_t, e_aux, mask_aux)
            x0 = torch.cat([e_t, u_pri, u_aux, e_t * u_pri, e_t * u_aux, ctx_bk], dim=-1)
        else:
            x0 = torch.cat([e_t, u_pri, e_t * u_pri, ctx_bk], dim=-1)

        x0 = self.in_ln(x0)
        x_cross = self.cross_net(x0)
        x_deep = self.deep_net(x0)
        logits = self.head(torch.cat([x_cross, x_deep], dim=-1)).squeeze(-1)  # [B, K]
        return logits


def _run_unit_tests():
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for use_aux in (False, True):
        m = DINDCNv2(vocab_size=10000, d_model=128, use_aux=use_aux).to(device)
        m.eval()
        B, K, L = 8, 16, 50
        cand = torch.randint(2, 9999, (B, K), device=device)
        h_pri = torch.randint(2, 9999, (B, L), device=device)
        h_pri[:, :10] = 0
        # Row 0 completely empty history (cold_0 test)
        h_pri[0, :] = 0
        h_aux = torch.randint(2, 9999, (B, 50), device=device) if use_aux else None
        if use_aux:
            h_aux[0, :] = 0
            h_aux[1, :20] = 0
        dom = torch.randint(0, 2, (B,), device=device)
        pb = torch.randint(0, 6, (B,), device=device)
        ab = torch.randint(0, 6, (B,), device=device)
        dn = torch.randn(B, 2, device=device)

        with torch.no_grad():
            out1 = m(cand, h_pri, dom, pb, ab, dn, h_aux)
            assert torch.isfinite(out1).all(), f"Non-finite output for use_aux={use_aux}"

        # Test PAD zero-leakage: perturb embedding[0] temporarily and verify max_diff == 0.0
        with torch.no_grad():
            orig0 = m.item_emb.weight[0].clone()
            m.item_emb.weight[0].fill_(99.0)
            out2 = m(cand, h_pri, dom, pb, ab, dn, h_aux)
            m.item_emb.weight[0].copy_(orig0)
            max_diff = (out1 - out2).abs().max().item()
            assert max_diff == 0.0, f"PAD leakage detected: max_diff={max_diff}"

        # FP16 forward+backward dry-run
        m.train()
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            logits = m(cand, h_pri, dom, pb, ab, dn, h_aux)
            labels = torch.zeros_like(logits)
            labels[:, 0] = 1.0
            loss = F.binary_cross_entropy_with_logits(logits.float(), labels.float())
        loss.backward()
        assert torch.isfinite(loss).all()
        print(f"[UnitTest OK] DINDCNv2(use_aux={use_aux}): shape={tuple(out1.shape)}, pad_max_diff={max_diff:.1e}, loss={loss.item():.4f}")


if __name__ == "__main__":
    _run_unit_tests()

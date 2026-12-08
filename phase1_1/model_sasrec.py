import torch
import torch.nn as nn
import torch.nn.functional as F


class SASRec(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        max_len: int = 100,
        d_model: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.d_model = d_model

        self.item_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.emb_drop = nn.Dropout(dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

        self.register_buffer(
            "causal_mask",
            torch.triu(torch.ones(max_len, max_len, dtype=torch.bool), diagonal=1),
            persistent=False,
        )
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.item_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.item_emb.weight[0].zero_()
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.02)

    def encode_all(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, L] right-aligned with 0=PAD on the left; last position is guaranteed non-PAD.
        Returns L2-normalized hidden states [B, L, D].
        """
        bsz, seqlen = x.shape
        pos = torch.arange(seqlen, device=x.device).unsqueeze(0).expand(bsz, seqlen)
        h = self.emb_drop(self.item_emb(x) + self.pos_emb(pos))
        pad_mask = x == 0
        causal = self.causal_mask[:seqlen, :seqlen]
        h = self.encoder(h, mask=causal, src_key_padding_mask=pad_mask)
        h = self.norm(h)
        return F.normalize(h, dim=-1, eps=1e-8)

    def encode_last(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode_all(x)[:, -1, :]

    def get_normalized_item_emb(self, item_ids: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.item_emb(item_ids), dim=-1, eps=1e-8)

    @torch.no_grad()
    def score_candidates(self, x: torch.Tensor, cand_ids: torch.Tensor) -> torch.Tensor:
        """
        x: [B, L], cand_ids: [B, C]
        Returns cosine scores [B, C], with OOV/PAD (<2) set to 0.0.
        """
        u_vec = self.encode_last(x)  # [B, D]
        c_vec = self.get_normalized_item_emb(cand_ids)  # [B, C, D]
        scores = torch.einsum("bd,bcd->bc", u_vec, c_vec)
        oov_mask = cand_ids < 2
        if oov_mask.any():
            scores = scores.masked_fill(oov_mask, 0.0)
        return scores

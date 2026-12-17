import contextlib
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class DomainLoRALinear(nn.Module):
    """
    Shared + Domain-Specific (video / ad) LoRA wrapper around a frozen fp16 nn.Linear.
    All trainable LoRA weights & gates are kept in float32 for V100 numerical stability.
    Supports:
      - mode="active":   W0 x + dW_shared x + g_d * dW_d x
      - mode="disabled": W0 x  (pure base M0)
      - mode="ref":      W0 x + dW_shared_ref x + g_d_ref * dW_d_ref x  (frozen M2 snapshot, ~100MB fp16)
    """

    def __init__(
        self,
        base_layer: nn.Linear,
        lora_state: dict,
        r: int = 16,
        alpha: int = 32,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.base_layer = base_layer
        self.lora_state = lora_state
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.r = r
        self.alpha = alpha
        self.scaling = float(alpha) / float(r)
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()

        for p in self.base_layer.parameters():
            p.requires_grad = False

        # Shared adapter (fp32)
        self.lora_A_shared = nn.Parameter(torch.empty(r, self.in_features, dtype=torch.float32))
        self.lora_B_shared = nn.Parameter(torch.zeros(self.out_features, r, dtype=torch.float32))
        # Video adapter (fp32)
        self.lora_A_video = nn.Parameter(torch.empty(r, self.in_features, dtype=torch.float32))
        self.lora_B_video = nn.Parameter(torch.zeros(self.out_features, r, dtype=torch.float32))
        self.gate_video = nn.Parameter(torch.ones(1, dtype=torch.float32))
        # Ad adapter (fp32)
        self.lora_A_ad = nn.Parameter(torch.empty(r, self.in_features, dtype=torch.float32))
        self.lora_B_ad = nn.Parameter(torch.zeros(self.out_features, r, dtype=torch.float32))
        self.gate_ad = nn.Parameter(torch.ones(1, dtype=torch.float32))

        nn.init.kaiming_uniform_(self.lora_A_shared, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.lora_A_video, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.lora_A_ad, a=math.sqrt(5))

        # Optional frozen M2 snapshot for GRPO Reference KL (stored as non-parameter fp16 buffers)
        self.ref_snapshot: Optional[Dict[str, torch.Tensor]] = None

    def snapshot_ref(self):
        self.ref_snapshot = {
            "A_shared": self.lora_A_shared.detach().to(torch.float16).clone(),
            "B_shared": self.lora_B_shared.detach().to(torch.float16).clone(),
            "A_video": self.lora_A_video.detach().to(torch.float16).clone(),
            "B_video": self.lora_B_video.detach().to(torch.float16).clone(),
            "gate_video": self.gate_video.detach().to(torch.float32).clone(),
            "A_ad": self.lora_A_ad.detach().to(torch.float16).clone(),
            "B_ad": self.lora_B_ad.detach().to(torch.float16).clone(),
            "gate_ad": self.gate_ad.detach().to(torch.float32).clone(),
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        mode = self.lora_state.get("mode", "active")
        if mode == "disabled":
            return base_out

        domain = self.lora_state.get("domain", "video")
        orig_dtype = base_out.dtype

        if mode == "ref":
            if self.ref_snapshot is None:
                return base_out
            x_f = x.float()
            dev = x.device
            a_s = self.ref_snapshot["A_shared"].to(dev, dtype=torch.float32)
            b_s = self.ref_snapshot["B_shared"].to(dev, dtype=torch.float32)
            delta = F.linear(F.linear(x_f, a_s), b_s) * self.scaling
            if domain == "video":
                a_d = self.ref_snapshot["A_video"].to(dev, dtype=torch.float32)
                b_d = self.ref_snapshot["B_video"].to(dev, dtype=torch.float32)
                g_d = self.ref_snapshot["gate_video"].to(dev)
                delta = delta + g_d * (F.linear(F.linear(x_f, a_d), b_d) * self.scaling)
            elif domain == "ad":
                a_d = self.ref_snapshot["A_ad"].to(dev, dtype=torch.float32)
                b_d = self.ref_snapshot["B_ad"].to(dev, dtype=torch.float32)
                g_d = self.ref_snapshot["gate_ad"].to(dev)
                delta = delta + g_d * (F.linear(F.linear(x_f, a_d), b_d) * self.scaling)
            return base_out + delta.to(orig_dtype)

        # Active mode
        x_d = self.dropout(x).float()
        delta = F.linear(F.linear(x_d, self.lora_A_shared), self.lora_B_shared) * self.scaling
        if domain == "video":
            delta = delta + self.gate_video * (
                F.linear(F.linear(x_d, self.lora_A_video), self.lora_B_video) * self.scaling
            )
        elif domain == "ad":
            delta = delta + self.gate_ad * (
                F.linear(F.linear(x_d, self.lora_A_ad), self.lora_B_ad) * self.scaling
            )
        return base_out + delta.to(orig_dtype)


def _get_parent_module(model: nn.Module, module_name: str):
    parts = module_name.split(".")
    parent = model
    for p in parts[:-1]:
        parent = getattr(parent, p)
    return parent, parts[-1]


def inject_domain_lora(
    model: nn.Module,
    target_modules: List[str],
    r: int = 16,
    alpha: int = 32,
    dropout: float = 0.05,
) -> nn.Module:
    """Freeze base model and wrap all target nn.Linear modules with DomainLoRALinear."""
    for p in model.parameters():
        p.requires_grad = False

    lora_state = {"mode": "active", "domain": "video"}
    model._lora_state = lora_state
    model._domain_lora_cfg = {
        "target_modules": list(target_modules),
        "r": r,
        "alpha": alpha,
        "dropout": dropout,
    }

    target_set = set(target_modules)
    replaced = 0
    for name, module in list(model.named_modules()):
        leaf = name.split(".")[-1]
        if leaf in target_set and isinstance(module, nn.Linear):
            parent, attr = _get_parent_module(model, name)
            device = module.weight.device
            wrapped = DomainLoRALinear(module, lora_state=lora_state, r=r, alpha=alpha, dropout=dropout).to(device)
            setattr(parent, attr, wrapped)
            replaced += 1

    attach_lora_helpers(model)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"[DomainLoRA] Wrapped {replaced} linear layers | trainable={n_train:,} / {n_total:,} ({100*n_train/n_total:.2f}%)")
    return model


def attach_lora_helpers(model: nn.Module):
    def set_domain(domain: str):
        assert domain in ("video", "ad", "shared_only"), f"Invalid domain: {domain}"
        model._lora_state["domain"] = domain

    @contextlib.contextmanager
    def disable_lora():
        prev = model._lora_state["mode"]
        model._lora_state["mode"] = "disabled"
        try:
            yield
        finally:
            model._lora_state["mode"] = prev

    @contextlib.contextmanager
    def use_ref_lora():
        prev = model._lora_state["mode"]
        model._lora_state["mode"] = "ref"
        try:
            yield
        finally:
            model._lora_state["mode"] = prev

    def snapshot_ref_lora():
        for m in model.modules():
            if isinstance(m, DomainLoRALinear):
                m.snapshot_ref()
        print("[DomainLoRA] Captured frozen M2 LoRA reference snapshot (~100MB fp16).")

    model.set_domain = set_domain
    model.disable_lora = disable_lora
    model.use_ref_lora = use_ref_lora
    model.snapshot_ref_lora = snapshot_ref_lora


def set_trainable_domains(model: nn.Module, trainable_domains: Iterable[str]):
    """Set requires_grad only on selected adapter groups: subset of {'shared', 'video', 'ad'}."""
    allowed = set(trainable_domains)
    for name, p in model.named_parameters():
        if "lora_A_shared" in name or "lora_B_shared" in name:
            p.requires_grad = "shared" in allowed
        elif "lora_A_video" in name or "lora_B_video" in name or "gate_video" in name:
            p.requires_grad = "video" in allowed
        elif "lora_A_ad" in name or "lora_B_ad" in name or "gate_ad" in name:
            p.requires_grad = "ad" in allowed
        else:
            p.requires_grad = False
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[DomainLoRA] Trainable groups={sorted(allowed)} | trainable params={n_train:,}")


def save_domain_lora(model: nn.Module, save_dir: str | Path):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    # Unwrap DDP if needed
    raw_model = model.module if hasattr(model, "module") else model
    lora_sd = {}
    for k, v in raw_model.state_dict().items():
        if any(tag in k for tag in ("lora_A_", "lora_B_", "gate_video", "gate_ad")):
            lora_sd[k] = v.detach().cpu()
    torch.save(lora_sd, save_dir / "domain_lora.pt")
    (save_dir / "domain_lora_config.json").write_text(
        json.dumps(raw_model._domain_lora_cfg, indent=2), encoding="utf-8"
    )
    print(f"[DomainLoRA] Saved {len(lora_sd)} tensors -> {save_dir / 'domain_lora.pt'}")


def load_domain_lora(model: nn.Module, load_dir: str | Path) -> nn.Module:
    load_dir = Path(load_dir)
    cfg = json.loads((load_dir / "domain_lora_config.json").read_text(encoding="utf-8"))
    raw_model = model.module if hasattr(model, "module") else model
    if not hasattr(raw_model, "_lora_state"):
        inject_domain_lora(
            raw_model,
            target_modules=cfg["target_modules"],
            r=cfg["r"],
            alpha=cfg["alpha"],
            dropout=cfg.get("dropout", 0.05),
        )
    sd = torch.load(load_dir / "domain_lora.pt", map_location="cpu", weights_only=True)
    missing, unexpected = raw_model.load_state_dict(sd, strict=False)
    assert len(unexpected) == 0, f"Unexpected keys loading DomainLoRA: {unexpected}"
    print(f"[DomainLoRA] Loaded {len(sd)} tensors from {load_dir}")
    return raw_model

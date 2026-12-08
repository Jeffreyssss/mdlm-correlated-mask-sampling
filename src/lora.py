"""LoRA for the official MDLM attention projections."""
import math

import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        in_features, out_features = (base.in_features, base.out_features) if isinstance(base, nn.Linear) else base.weight.shape
        self.a = nn.Parameter(base.weight.new_empty(rank, in_features))
        self.b = nn.Parameter(base.weight.new_zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + ((x @ self.a.T) @ self.b.T) * self.scale


def add_attention_lora(model, rank=4, alpha=4):
    """Wrap fused QKV and output projections in each transformer block."""
    model.requires_grad_(False)
    if hasattr(model, "backbone"):
        projections = ((block, ("attn_qkv", "attn_out")) for block in model.backbone.blocks)
    else:
        projections = ((block.attn, ("c_attn", "c_proj")) for block in model.transformer.h)
    for owner, names in projections:
        for name in names:
            setattr(owner, name, LoRALinear(getattr(owner, name), rank, alpha))
    return {name: p for name, p in model.named_parameters() if p.requires_grad}

"""CPU-compatible causal SDPA and RoPE; future/PAD keys are explicitly masked."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def rotary(x: torch.Tensor) -> torch.Tensor:
    dim, length = x.shape[-1], x.shape[-2]
    frequency = torch.exp(-torch.arange(0, dim, 2, device=x.device, dtype=x.dtype) * (9.210340371976184 / dim))
    angle = torch.arange(length, device=x.device, dtype=x.dtype)[:, None] * frequency
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((even * angle.cos() - odd * angle.sin(),
                        even * angle.sin() + odd * angle.cos()), dim=-1).flatten(-2)


class CausalAttention(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        if width % heads or (width // heads) % 2:
            raise ValueError('RoPE requires divisible width and even head dimension')
        self.heads, self.head_dim = heads, width // heads
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.output_projection = nn.Linear(width, width, bias=False)

    def forward(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch, length, width = hidden.shape
        qkv = self.qkv(hidden).view(batch, length, 3, self.heads, self.head_dim)
        q, k, v = (qkv[:, :, i].transpose(1, 2) for i in range(3))
        causal = torch.ones(length, length, device=hidden.device, dtype=torch.bool).tril()
        allowed = causal[None, None] & mask[:, None, None, :]
        output = F.scaled_dot_product_attention(rotary(q), rotary(k), v, attn_mask=allowed, dropout_p=0.)
        return self.output_projection(output.transpose(1, 2).reshape(batch, length, width)) * mask[..., None]

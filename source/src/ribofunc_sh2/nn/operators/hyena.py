"""Small SE/MR/LI adaptation of Savanna training semantics; see NOTICE.md.

No CUDA allocation, distributed state or cached differentiable filters.
Public mixer layout is [B,L,D]. The two gates surround a causal convolution.
"""
from __future__ import annotations

import math
import torch
from torch import nn

from .convolution import causal_convolution


class ExplicitFilter(nn.Module):
    def __init__(self, groups: int, length: int, decay: bool) -> None:
        super().__init__()
        self.coefficients = nn.Parameter(torch.randn(groups, length) / math.sqrt(length))
        # Match weak exponential-decay prior, rather than random inference coefficients.
        if decay:
            with torch.no_grad():
                self.coefficients.mul_(1e-5)
            envelope = torch.exp(-torch.logspace(-2, 2, groups)[:, None] * torch.linspace(0, 1, length)[None])
        else:
            envelope = torch.ones(groups, length)
        self.register_buffer('envelope', envelope)

    def forward(self, length: int) -> torch.Tensor:
        return (self.coefficients * self.envelope)[..., :length]


class ModalFilter(nn.Module):
    def __init__(self, groups: int, order: int) -> None:
        super().__init__()
        self.p = nn.Parameter(-torch.ones(groups, order))
        self.gamma = nn.Parameter((torch.rand(groups, order) * .09 + .01).log())
        self.residues = nn.Parameter(.1 * torch.randn(groups, order) / math.sqrt(order))

    def forward(self, length: int) -> torch.Tensor:
        if length < 1:
            raise ValueError('Positive filter length required')
        # Recreate inexpensive time coordinates for every length: no stale-length cache.
        time = torch.arange(length, device=self.p.device, dtype=self.p.dtype)
        log_poles = -torch.exp(self.p + self.gamma)
        return (self.residues[..., None] * torch.exp(log_poles[..., None] * time)).sum(1)


class HyenaMixer(nn.Module):
    def __init__(self, settings: dict, kind: str) -> None:
        super().__init__()
        width = settings['hidden_size']
        prefix = {'hyena_se': 'se', 'hyena_mr': 'mr', 'hyena_li': 'li'}[kind]
        groups = settings[f'{prefix}_filter_groups']
        if groups < 1 or width % groups:
            raise ValueError('Filter groups must divide hidden_size')
        self.kind, self.width, self.groups = kind, width, groups
        self.input_projection = nn.Linear(width, 3 * width, bias=False)
        self.projection_kernel = nn.Parameter(torch.empty(3 * width, settings['projection_filter_length']))
        nn.init.uniform_(self.projection_kernel, -1 / math.sqrt(settings['projection_filter_length']),
                         1 / math.sqrt(settings['projection_filter_length']))
        if kind == 'hyena_li':
            self.filter = ModalFilter(groups, settings['li_order'])
        else:
            self.filter = ExplicitFilter(groups, settings[f'{prefix}_filter_length'], decay=kind == 'hyena_mr')
        self.skip = nn.Parameter(torch.zeros(width)) if kind != 'hyena_se' else None
        self.output_projection = nn.Linear(width, width, bias=False)

    def forward(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        projected = self.input_projection(hidden) * mask[..., None]
        projected = causal_convolution(projected.transpose(1, 2), self.projection_kernel, 'direct')
        # Named gates make orientation explicit: post_gate * conv(pre_gate * value).
        post_gate, pre_gate, value = projected.chunk(3, dim=1)
        u = pre_gate * value
        kernel = self.filter(hidden.shape[1]).repeat_interleave(self.width // self.groups, dim=0)
        result = causal_convolution(u, kernel, 'direct' if self.kind == 'hyena_se' else 'fft')
        if self.skip is not None:
            result = result + self.skip[None, :, None] * u
        result = (post_gate * result).transpose(1, 2) * mask[..., None]
        return self.output_projection(result) * mask[..., None]

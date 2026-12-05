"""Randomly initialized SH2-inspired supervised reference encoder, not Evo2 weights."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ..operators.attention import CausalAttention
from ..operators.hyena import HyenaMixer


def validate_settings(settings: dict) -> None:
    for key in ['hidden_size', 'max_tokens', 'num_attention_heads', 'inner_mlp_size',
                'projection_filter_length', 'se_filter_length', 'mr_filter_length', 'li_order']:
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f'Invalid model setting {key}')
    width = settings['hidden_size']
    for key in ['se_filter_groups', 'mr_filter_groups', 'li_filter_groups', 'num_attention_heads']:
        if type(settings[key]) is not int or settings[key] < 1 or width % settings[key]:
            raise ValueError(f'{key} must divide hidden_size')
    if (width // settings['num_attention_heads']) % 2 or settings['max_tokens'] > 2048:
        raise ValueError('Invalid head dimension or maximum sequence length')
    if (settings['vocab_size'] != 6 or settings['padding_id'] != 0 or not settings['causal']
            or settings['dtype'] != 'float32' or settings['pooling'] != 'masked_mean'
            or settings['normalization'] != 'rmsnorm' or settings['norm_eps'] <= 0
            or settings['position_encoding'] != 'rope_for_attention'):
        raise ValueError('Unsupported input/model contract')
    if settings['operators'] != ['hyena_se', 'hyena_mr', 'hyena_li', 'attention']:
        raise ValueError('Reference implementation requires the verified four-block layout')


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps) * self.weight


class Block(nn.Module):
    def __init__(self, settings: dict, kind: str, index: int) -> None:
        super().__init__()
        width, inner = settings['hidden_size'], settings['inner_mlp_size']
        self.norm1, self.norm2 = RMSNorm(width, settings['norm_eps']), RMSNorm(width, settings['norm_eps'])
        self.mixer = CausalAttention(width, settings['num_attention_heads']) if kind == 'attention' else HyenaMixer(settings, kind)
        self.gate, self.value = nn.Linear(width, inner, bias=False), nn.Linear(width, inner, bias=False)
        self.output = nn.Linear(inner, width, bias=False)
        self.identity_activation = index > 0 and settings['evo2_style_mlp_activations']

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = (x + self.mixer(self.norm1(x), mask)) * mask[..., None]
        normalized = self.norm2(x)
        gate = self.gate(normalized)
        gate = gate if self.identity_activation else F.gelu(gate)
        return (x + self.output(gate * self.value(normalized))) * mask[..., None]


class SH2Encoder(nn.Module):
    def __init__(self, settings: dict) -> None:
        super().__init__()
        validate_settings(settings)
        self.settings = dict(settings)
        width = settings['hidden_size']
        self.embedding = nn.Embedding(6, width, padding_idx=0)
        nn.init.normal_(self.embedding.weight, std=.02)
        with torch.no_grad():
            self.embedding.weight[0].zero_()
        self.blocks = nn.ModuleList([Block(settings, kind, index) for index, kind in enumerate(settings['operators'])])
        self.norm = RMSNorm(width, settings['norm_eps'])

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if tokens.ndim != 2 or tokens.shape != mask.shape or tokens.dtype != torch.long or mask.dtype != torch.bool:
            raise ValueError('Expected matching int64 tokens[B,L] and bool mask[B,L]')
        if tokens.device.type != 'cpu' or mask.device != tokens.device:
            raise ValueError('This verified reference accepts CPU inputs only')
        if tokens.shape[0] < 1 or not 1 <= tokens.shape[1] <= self.settings['max_tokens']:
            raise ValueError('Invalid batch/sequence length')
        lengths = mask.sum(1)
        expected = torch.arange(tokens.shape[1], device=tokens.device)[None] < lengths[:, None]
        if (lengths == 0).any() or not torch.equal(mask, expected):
            raise ValueError('Require nonempty sequences with contiguous right padding')
        if ((tokens[mask] < 1) | (tokens[mask] > 5)).any() or (tokens[~mask] != 0).any():
            raise ValueError('Invalid DNA6 token or nonzero PAD')
        hidden = self.embedding(tokens) * mask[..., None]
        for block in self.blocks:
            hidden = block(hidden, mask)
        return self.norm(hidden) * mask[..., None]


class RiboFuncEvo2(nn.Module):
    def __init__(self, settings: dict, ko_ids: list[str]) -> None:
        super().__init__()
        if not ko_ids or len(set(ko_ids)) != len(ko_ids):
            raise ValueError('Require a nonempty ordered set of KO IDs')
        self.settings, self.ko_ids = dict(settings), list(ko_ids)
        self.encoder = SH2Encoder(settings)
        self.ko_head = nn.Linear(settings['hidden_size'], len(ko_ids))

    def features(self, tokens: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.encoder(tokens, mask)
        return hidden, hidden.sum(1) / mask.sum(1, keepdim=True)

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        _, pooled = self.features(tokens, mask)
        return self.ko_head(pooled)


def masked_bce(logits: torch.Tensor, labels: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
    if logits.ndim != 2 or labels.shape != logits.shape or observed.shape != logits.shape or observed.dtype != torch.bool:
        raise ValueError('Expected logits/labels[B,K] and bool observed[B,K]')
    if not torch.isfinite(logits).all() or not torch.isfinite(labels).all() or ((labels < 0) | (labels > 1)).any():
        raise ValueError('Invalid logits or labels')
    count = observed.sum(1)
    valid = count > 0
    if not valid.any():
        raise ValueError('No observed labels')
    loss = F.binary_cross_entropy_with_logits(logits, labels, reduction='none')
    return ((loss * observed).sum(1)[valid] / count[valid]).mean()

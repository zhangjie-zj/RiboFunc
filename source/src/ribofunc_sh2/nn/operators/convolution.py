"""Differentiable causal convolution; kernels are stored in lag order h[0], h[1], ... ."""
from __future__ import annotations

import torch
from torch.nn import functional as F


def causal_convolution(x: torch.Tensor, kernel: torch.Tensor, method: str = 'fft') -> torch.Tensor:
    if x.ndim != 3 or kernel.ndim != 2 or kernel.shape[0] != x.shape[1]:
        raise ValueError('Expected x[B,D,L] and channel-expanded kernel[D,K]')
    if min(*x.shape, kernel.shape[-1]) < 1:
        raise ValueError('Empty convolution inputs')
    length = x.shape[-1]
    if method == 'direct':
        return F.conv1d(F.pad(x, (kernel.shape[-1] - 1, 0)), kernel.flip(-1)[:, None], groups=x.shape[1])
    if method != 'fft':
        raise ValueError('Convolution method must be direct or fft')
    # K may exceed L: only lags < L can affect a causal output prefix.
    kernel = kernel[..., :length]
    fft_size = 2 * length
    return torch.fft.irfft(torch.fft.rfft(x, n=fft_size) *
                           torch.fft.rfft(kernel, n=fft_size)[None], n=fft_size)[..., :length]

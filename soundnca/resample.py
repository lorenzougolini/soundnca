"""Differentiable polyphase resampler (torch), equivalent to `scipy.signal.resample_poly`.

Why it exists: waveform judges run at 16/32/48 kHz and Vocos speaks 24 kHz. scipy's
resample_poly is numpy and cannot carry gradients; torchaudio is not a dependency
(NOTES.md §17). This module re-derives resample_poly's filter and alignment exactly, then
evaluates it with one strided conv1d, so for `pad="constant"` it matches scipy to float
rounding (tests/test_resample.py) and is differentiable.

Algorithm (identical to scipy.signal.resample_poly with window=("kaiser", 5.0)):
  up, down = reduced ratio sr_out/sr_in
  h        = firwin(2*half_len + 1, 1/max(up, down), window) * up, half_len = 10*max(up, down)
  y        = (upsample by `up` with zero insertion) * h, keep every `down`-th sample,
             aligned so that output sample k sits at input time k*down/up (zero delay)

Padding modes
  constant  : zeros outside the signal (scipy's default; edge samples are attenuated)
  circular  : the input is ONE PERIOD of a loop. The output is one period of the resampled
              loop, with no edge effect at all. Requires n*up/down to be an integer, i.e. the
              period must exist at the output rate. This is the mode used on the NCA's
              circular grid and on looped references (NOTES.md §20).
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def _design(up: int, down: int, window=("kaiser", 5.0)) -> np.ndarray:
    from scipy.signal import firwin

    max_rate = max(up, down)
    half_len = 10 * max_rate
    h = firwin(2 * half_len + 1, 1.0 / max_rate, window=window) * up
    return h


def _output_len(len_h: int, n_in: int, up: int, down: int) -> int:
    # scipy.signal._upfirdn._output_len
    return ((n_in - 1) * up + len_h - 1) // down + 1


class Resampler(nn.Module):
    """[..., N] at `sr_in` -> [..., ceil(N*up/down)] at `sr_out` (constant) or N*up/down (circular)."""

    def __init__(self, sr_in: int, sr_out: int, window=("kaiser", 5.0)):
        super().__init__()
        self.sr_in, self.sr_out = int(sr_in), int(sr_out)
        frac = Fraction(self.sr_out, self.sr_in)
        self.up, self.down = frac.numerator, frac.denominator
        if self.up > 64 or self.down > 64:
            raise ValueError(f"ratio {self.up}/{self.down} for {sr_in}->{sr_out} is too awkward for a polyphase kernel")
        self.identity = self.up == self.down == 1
        h = _design(self.up, self.down, window) if not self.identity else np.ones(1)
        self.half_len = (len(h) - 1) // 2
        # conv1d is cross-correlation; flip so it computes the convolution scipy computes
        self.register_buffer("kernel", torch.from_numpy(h[::-1].copy()).float().view(1, 1, -1), persistent=False)

    def extra_repr(self) -> str:
        return f"{self.sr_in} -> {self.sr_out} Hz (up {self.up}, down {self.down}, taps {self.kernel.shape[-1]})"

    def out_len(self, n: int, pad: str = "constant") -> int:
        if pad == "circular":
            if (n * self.up) % self.down:
                raise ValueError(
                    f"circular resampling {self.sr_in}->{self.sr_out} needs n*{self.up}/{self.down} integral; n={n}"
                )
            return n * self.up // self.down
        return -(-n * self.up // self.down)

    def _constant(self, x: torch.Tensor) -> torch.Tensor:
        """x [B, N] -> scipy.signal.resample_poly(x, up, down, axis=-1) (zero padding)."""
        up, down = self.up, self.down
        n_in = x.shape[-1]
        n_out = -(-n_in * up // down)
        len_h = self.kernel.shape[-1]
        # scipy's alignment bookkeeping (resample_poly source)
        n_pre_pad = down - self.half_len % down
        n_post_pad = 0
        n_pre_remove = (self.half_len + n_pre_pad) // down
        while _output_len(len_h + n_pre_pad + n_post_pad, n_in, up, down) < n_out + n_pre_remove:
            n_post_pad += 1
        len_hp = len_h + n_pre_pad + n_post_pad
        k = F.pad(self.kernel, (n_post_pad, n_pre_pad))  # kernel is flipped: pre-pad goes on the right
        # zero-insertion upsampling: [B, N] -> [B, N*up] (trailing zeros are harmless)
        b = x.shape[0]
        xu = x.new_zeros(b, n_in * up)
        xu[:, ::up] = x
        # full convolution, evaluated only at the kept output positions:
        # y_full[j] = sum_i h[i] xu[j - i]; kept j = (n_pre_remove + m) * down, m < n_out
        left = len_hp - 1
        start = n_pre_remove * down
        need = start + (n_out - 1) * down + len_hp  # samples of the left-padded signal we read
        xp = F.pad(xu, (left, max(0, need - left - xu.shape[-1])))
        xp = xp[:, start:need]
        return F.conv1d(xp.unsqueeze(1), k.to(xp.dtype), stride=down).squeeze(1)[:, :n_out]

    def forward(self, x: torch.Tensor, pad: str = "constant") -> torch.Tensor:
        if self.identity:
            return x
        shape = x.shape
        x2 = x.reshape(-1, shape[-1])
        with torch.autocast(device_type=x.device.type, enabled=False):
            x2 = x2.float()
            if pad == "constant":
                y = self._constant(x2)
            elif pad == "circular":
                n = x2.shape[-1]
                n_out = self.out_len(n, "circular")
                # Extend periodically by a whole number of `down` periods on each side, wide
                # enough to cover the filter's support, resample, and cut the centre period.
                # Because the extension is a multiple of `down` input samples, it maps to an
                # integer number of output samples and the cut is exact.
                reach = self.half_len // self.up + 2
                ext = -(-reach // self.down) * self.down
                idx = torch.arange(-ext, n + ext, device=x2.device) % n
                y = self._constant(x2[:, idx])
                o = ext * self.up // self.down
                y = y[:, o : o + n_out]
            else:
                raise ValueError(f"unknown pad mode {pad!r}")
        return y.reshape(*shape[:-1], y.shape[-1])


_CACHE: dict[tuple[int, int, str], Resampler] = {}


def resample_torch(x: torch.Tensor, sr_in: int, sr_out: int, pad: str = "constant") -> torch.Tensor:
    """Functional form (kernels cached per device)."""
    key = (sr_in, sr_out, str(x.device))
    if key not in _CACHE:
        _CACHE[key] = Resampler(sr_in, sr_out).to(x.device)
    return _CACHE[key](x, pad=pad)

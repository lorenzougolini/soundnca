"""Plain mel-Gram baseline: no pretrained network.

Statistics of the (normalised) log-mel itself:
  * per-band mean                                          [B, F]
  * lagged cross-band covariances  C_k = x_t x_{t+k}^T / T   [B, F, F] for k in `lags`

With only k=0 this is a pure spectral-covariance model and says nothing about temporal
structure (any frame permutation scores identically). The lagged terms add short-range
temporal dynamics; that is the minimal extension that makes it a *texture* model rather
than a spectrum model. Lags are taken circularly, matching the NCA's circular time axis.
"""

from __future__ import annotations

import torch

from ..audio import MelSpec
from .base import Domain, Judge, MelTensor


class MelGramJudge(Judge):
    name = "melgram"
    domain = Domain.MEL

    def __init__(
        self,
        mel_spec: MelSpec,
        lags: tuple[int, ...] = (0, 1, 4, 16),
        offset: float = -4.2677393,
        scale: float = 9.1379948,
        mean_weight: float = 1.0,
        lag_weights: tuple[float, ...] | None = None,
    ):
        super().__init__()
        if any(k < 0 for k in lags):
            raise ValueError("lags must be >= 0")
        self._spec = mel_spec
        self.lags = tuple(int(k) for k in lags)
        self.offset, self.scale = float(offset), float(scale)
        self.mean_weight = float(mean_weight)
        self.lag_weights = tuple(lag_weights) if lag_weights is not None else (1.0,) * len(self.lags)
        if len(self.lag_weights) != len(self.lags):
            raise ValueError("lag_weights must match lags")
        self.freeze()

    @property
    def mel_spec(self) -> MelSpec:
        return self._spec

    @property
    def wants_loop_reference(self) -> bool:
        return True  # lags are circular: a plain crop's wrap-around pairs straddle a splice

    def check_frames(self, n_frames: int) -> None:
        if n_frames <= max(self.lags):
            raise ValueError(f"melgram: need more than max lag {max(self.lags)} frames, got {n_frames}")

    def _norm(self, x: MelTensor) -> torch.Tensor:
        return (self.model_input(x).float() - self.offset) / self.scale

    def texture_stats(self, x: MelTensor) -> list[torch.Tensor]:
        with torch.autocast(device_type=x.data.device.type, enabled=False):
            z = self._norm(x)  # [B, F, T]
            mu = z.mean(dim=-1)
            zc = z - mu.unsqueeze(-1)
            t = z.shape[-1]
            out = [mu]
            for k in self.lags:
                shifted = torch.roll(zc, shifts=-k, dims=-1) if k else zc
                out.append(torch.einsum("bft,bgt->bfg", zc, shifted) / t)
        return out

    def stat_names(self) -> list[str]:
        return ["mean"] + [f"cov_lag{k}" for k in self.lags]

    def stat_weights(self) -> list[float]:
        return [self.mean_weight, *self.lag_weights]

    def embed(self, x: MelTensor) -> torch.Tensor:
        stats = self.texture_stats(x)
        f = stats[0].shape[1]
        iu = torch.triu_indices(f, f, device=x.data.device)
        parts = [stats[0]] + [s[:, iu[0], iu[1]] for s in stats[1:]]
        return torch.cat(parts, dim=1)

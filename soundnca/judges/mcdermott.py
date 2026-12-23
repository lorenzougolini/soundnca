"""McDermott & Simoncelli (2011) texture statistics, mel-domain approximation.

The original model (Neuron 71:926) uses an ERB-spaced cochlear filterbank on the waveform,
Hilbert envelopes, power-law compression (0.3), and a modulation filterbank on each
envelope. Here we approximate it on the log-mel grid so it is differentiable from the NCA's
output without a vocoder:

  cochlear channel k  -> mel band k
  envelope e_k(t)     -> sqrt(mel power), i.e. amplitude, at the frame rate (100 Hz on the
                         kaldi16k grid, 93.75 Hz on vocos24k)
  compression         -> e_k^0.3                         (= power^0.15)
  modulation bands    -> octave-spaced raised-cosine filters on the FFT of each envelope,
                         capped at the frame-rate Nyquist (50 / 46.9 Hz; the original goes to 200 Hz)

Statistics (all differentiable; same groups as the paper, minus C2):
  M1 mean, M2 var/mean^2 (CV^2), M3 skew, M4 kurtosis of each compressed envelope  [B, F] x4
  C   Pearson correlation between envelopes                                        [B, F, F]
  MP  modulation power per band / envelope variance                                [B, F, M]
  C1  correlation between envelopes within each modulation band                    [B, M, F, F]

Deviations from the paper are listed in NOTES.md §7. In particular: no C2 statistics (phase
relations between modulation bands), mel instead of ERB spacing, and Kaldi-mel low bands
that are empty filters (constant floor) are excluded from correlation statistics.
"""

from __future__ import annotations

import math

import torch

from ..audio import MelSpec, empty_mel_bins
from .base import Domain, Judge, MelTensor

_DEFAULT_WEIGHTS = {"m1": 1.0, "m2": 1.0, "m3": 1.0, "m4": 1.0, "corr": 1.0, "modpow": 1.0, "c1": 1.0}


class McDermottJudge(Judge):
    name = "mcdermott"
    domain = Domain.MEL

    def __init__(
        self,
        mel_spec: MelSpec,
        compression: float = 0.3,
        mod_centres_hz: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0),
        weights: dict[str, float] | None = None,
        eps: float = 1e-6,
    ):
        super().__init__()
        self._spec = mel_spec
        self.compression = float(compression)
        nyq = mel_spec.frame_rate / 2
        centres = [c for c in mod_centres_hz if c < nyq]
        if len(centres) < len(mod_centres_hz):
            print(f"[mcdermott] dropping modulation bands >= frame-rate Nyquist {nyq:g} Hz")
        self.mod_centres = tuple(centres)
        w = dict(_DEFAULT_WEIGHTS)
        unknown = set(weights or {}) - set(w)
        if unknown:
            raise ValueError(f"unknown McDermott stat weights {unknown}; valid {sorted(w)}")
        w.update(weights or {})
        self.weights = w
        self.eps = eps
        empty = set(empty_mel_bins(mel_spec))
        self.register_buffer(
            "active", torch.tensor([i not in empty for i in range(mel_spec.n_mels)]), persistent=False
        )
        self.freeze()

    @property
    def mel_spec(self) -> MelSpec:
        return self._spec

    @property
    def wants_loop_reference(self) -> bool:
        return True  # modulation spectra are circular FFTs over the grid

    def check_frames(self, n_frames: int) -> None:
        # need at least one FFT bin inside the lowest modulation band
        df = self._spec.frame_rate / n_frames
        if df > self.mod_centres[0]:
            raise ValueError(
                f"mcdermott: {n_frames} frames gives {df:.2f} Hz modulation resolution, coarser than the lowest "
                f"modulation band ({self.mod_centres[0]} Hz). Use more frames or drop low bands."
            )

    def _mod_filters(self, n_frames: int, device) -> torch.Tensor:
        """[M, n_frames//2+1] raised-cosine octave filters on log2 frequency (half-overlapping)."""
        freqs = torch.fft.rfftfreq(n_frames, d=1.0 / self._spec.frame_rate).to(device)
        logf = torch.log2(freqs.clamp_min(1e-6))
        filt = []
        for c in self.mod_centres:
            d = (logf - math.log2(c)).abs()
            h = torch.where(d < 1.0, 0.5 * (1 + torch.cos(math.pi * d)), torch.zeros_like(d))
            h[0] = 0.0  # never pass DC
            filt.append(h)
        return torch.stack(filt)

    def _corr(self, a: torch.Tensor) -> torch.Tensor:
        """a [..., F, T] zero-mean -> Pearson correlation [..., F, F]."""
        cov = torch.einsum("...ft,...gt->...fg", a, a) / a.shape[-1]
        sd = cov.diagonal(dim1=-2, dim2=-1).clamp_min(self.eps).sqrt()
        return cov / (sd.unsqueeze(-1) * sd.unsqueeze(-2))

    def texture_stats(self, x: MelTensor) -> list[torch.Tensor]:
        with torch.autocast(device_type=x.data.device.type, enabled=False):
            logp = x.spec.to_log_power(self.model_input(x).float())  # ln of mel POWER, any convention
            env = torch.exp(logp * (0.5 * self.compression))  # amplitude^c = power^(c/2)
            mu = env.mean(dim=-1)
            ec = env - mu.unsqueeze(-1)
            var = ec.pow(2).mean(dim=-1)
            sd = var.clamp_min(self.eps).sqrt()
            m2 = var / mu.pow(2).clamp_min(self.eps)
            m3 = (ec.pow(3).mean(dim=-1)) / sd.pow(3)
            m4 = (ec.pow(4).mean(dim=-1)) / sd.pow(4)

            act = self.active.to(env.device)
            ea = ec[:, act]  # drop empty (constant) bands from correlation stats
            corr = self._corr(ea)

            n = env.shape[-1]
            spec = torch.fft.rfft(ea, dim=-1)  # circular, consistent with the grid
            filt = self._mod_filters(n, env.device)  # [M, K]
            power = spec.abs().pow(2)  # [B, F', K]
            modpow = torch.einsum("bfk,mk->bfm", power, filt.pow(2)) / (n * n)
            modpow = modpow / var[:, act].clamp_min(self.eps).unsqueeze(-1)

            band = torch.fft.irfft(spec.unsqueeze(1) * filt[None, :, None, :], n=n, dim=-1)  # [B, M, F', T]
            c1 = self._corr(band)
        return [mu, m2, m3, m4, corr, modpow, c1]

    def stat_names(self) -> list[str]:
        return ["m1", "m2", "m3", "m4", "corr", "modpow", "c1"]

    def stat_weights(self) -> list[float]:
        return [self.weights[k] for k in self.stat_names()]

    def embed(self, x: MelTensor) -> torch.Tensor:
        stats = self.texture_stats(x)
        return torch.cat([s.flatten(1) for s in stats], dim=1)

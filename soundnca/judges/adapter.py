"""Shared adapter: NCA log-mel (grid convention) -> a judge's declared input convention.

Rules
-----
1. Identical MelSpec  -> pass through (plus flooring).
2. Different MelSpec  -> refuse with the field diff, unless `allow_mel_remap=True`, in which
   case we convert through the linear power spectrum:
        P_grid (mel power) --NNLS-ish pinv--> linear power --judge filterbank--> P_judge
   Only *filterbank / log* differences are compensated. Frame rate (sample_rate/hop) must
   match exactly -- we never resample the time axis of a log-mel -- and STFT-level
   differences (window, n_fft, pre-emphasis) are NOT compensated; they are reported as a
   warning because they bias spectral tilt and level.
3. Waveform judges (CLAP, PANNs, AST-wave): grid -> vocoder -> resample -> judge, with
        * the grid convention EXACTLY equal to the vocoder's (zero conversion; there is no
          remap option on this path),
        * circular synthesis (vocoder.Vocos) and circular resampling (resample.Resampler),
          so the judge receives one period of a seamless loop (`WaveTensor.periodic`),
        * ONE vocoder instance shared by every waveform judge (common-mode artefacts,
          NOTES.md §9).

Flooring: the NCA can drive cells below the convention's log floor (= digital silence),
which no real feature extractor can produce. We floor with a straight-through estimator:
the forward value is floored (in-distribution for the judge), the gradient is the identity
(so the NCA still learns that it should be louder/quieter there). See NOTES.md §2.
"""

from __future__ import annotations

import math
import warnings

import torch
from torch import nn

from ..audio import MelSpec, log_to_power, mel_filterbank, power_to_log
from ..resample import Resampler
from .base import Domain, Judge, MelConventionError, MelTensor, WaveTensor

_STFT_FIELDS = ("n_fft", "win_length", "window", "preemphasis", "remove_dc", "center")


def floor_ste(x: torch.Tensor, floor: float) -> torch.Tensor:
    return x + (x.clamp_min(floor) - x).detach()


class JudgeAdapter(nn.Module):
    def __init__(self, source: MelSpec, judge: Judge, allow_mel_remap: bool = False, vocoder=None):
        super().__init__()
        self.source, self.judge = source, judge
        self.mode = "identity"
        if judge.domain == Domain.WAVE:
            if vocoder is None:
                raise MelConventionError(
                    f"judge {judge.name!r} is waveform-domain and needs the shared differentiable vocoder "
                    "(vocoder.name: vocos, with the vocos24k grid; configs/grid/vocos24k.yaml)"
                )
            if not getattr(vocoder, "differentiable", False):
                raise MelConventionError(f"vocoder {type(vocoder).__name__} is not differentiable (Griffin-Lim is listening-only)")
            if vocoder.mel_spec != source:
                raise MelConventionError(
                    f"grid convention != vocoder convention; the waveform path does no mel conversion. "
                    f"Differing fields (grid, vocoder): {source.diff(vocoder.mel_spec)}. Use configs/grid/vocos24k.yaml."
                )
            self.vocoder = vocoder  # registered as a submodule: moves with .to(device)
            self.resampler = Resampler(source.sample_rate, judge.sample_rate)
            self.mode = "vocoder"
            return
        target = judge.mel_spec
        if target is None:
            raise MelConventionError(f"mel-domain judge {judge.name!r} does not declare a mel_spec")
        if target == source:
            return
        diff = source.diff(target)
        if not allow_mel_remap:
            raise MelConventionError(
                f"grid mel convention != judge {judge.name!r} convention. Differing fields (grid, judge): {diff}. "
                "Either set mel.* in the config to the judge's convention (preferred), or set "
                "judge.allow_mel_remap=true to convert through the linear spectrum."
            )
        if source.sample_rate / source.hop_length != target.sample_rate / target.hop_length:
            raise MelConventionError(
                f"frame rates differ ({source.frame_rate} vs {target.frame_rate} Hz); refusing to resample time"
            )
        if source.sample_rate != target.sample_rate or source.n_freqs != target.n_freqs:
            raise MelConventionError(
                "mel remap requires the same sample rate and n_fft (shared linear-frequency axis); got "
                f"{source.sample_rate}/{source.n_fft} vs {target.sample_rate}/{target.n_fft}"
            )
        if source.power != target.power:
            raise MelConventionError(
                f"mel remap between |X|^{source.power:g} and |X|^{target.power:g} filterbank domains is not linear; refusing"
            )
        stft_diff = {k: v for k, v in diff.items() if k in _STFT_FIELDS}
        if stft_diff:
            warnings.warn(
                f"[adapter -> {judge.name}] STFT-level differences are NOT compensated by mel remap: {stft_diff}",
                stacklevel=2,
            )
        fb_s = mel_filterbank(source).double()
        fb_t = mel_filterbank(target).double()
        remap = (fb_t @ torch.linalg.pinv(fb_s)).float()
        self.register_buffer("remap", remap, persistent=False)
        self.mode = "remap"

    def wave(self, w: WaveTensor) -> WaveTensor:
        """A waveform at the GRID's rate -> the judge's rate (circular iff periodic). Used for
        the `reference_path: audio` option and the vocoder-transparency control."""
        if w.sample_rate != self.source.sample_rate:
            raise MelConventionError(f"expected audio at the grid rate {self.source.sample_rate}, got {w.sample_rate}")
        pad = "circular" if w.periodic else "constant"
        out = WaveTensor(self.resampler(w.data, pad=pad), self.judge.sample_rate, periodic=w.periodic)
        self.judge.check_input(out)
        return out

    def forward(self, x: MelTensor):
        if not isinstance(x, MelTensor):
            raise MelConventionError(f"adapter expects a MelTensor, got {type(x).__name__}")
        if x.spec != self.source:
            raise MelConventionError(f"adapter built for {self.source.describe()} got {x.spec.describe()}")
        if self.mode == "vocoder":
            w = self.vocoder.mel_to_wave(MelTensor(floor_ste(x.data, self.source.log_floor), self.source), circular=True)
            return self.wave(w)
        target = self.judge.mel_spec
        if self.mode == "identity":
            out = floor_ste(x.data, self.source.log_floor)
        else:
            with torch.autocast(device_type=x.data.device.type, enabled=False):
                p = log_to_power(floor_ste(x.data.float(), self.source.log_floor), self.source)
                p_t = torch.einsum("ms,bst->bmt", self.remap, p)
                # pinv can produce small negatives; floor in power then log
                out = power_to_log(p_t.clamp_min(target.floor), target)
                out = floor_ste(out, target.log_floor)
        y = MelTensor(out, target)
        self.judge.check_input(y)
        return y


def log_conversion_factor(src: str, dst: str) -> float:
    """Multiply a log-power value in `src` convention by this to get `dst` (ln <-> dB)."""
    if src == dst:
        return 1.0
    return 10.0 / math.log(10.0) if (src, dst) == ("ln", "db") else math.log(10.0) / 10.0

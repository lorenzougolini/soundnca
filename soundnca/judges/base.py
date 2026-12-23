"""Judge interface.

A Judge is a FROZEN function from audio (in its declared domain and convention) to
  * embed(x)         -> [B, D]               pooled embedding, for similarity scoring
  * texture_stats(x) -> list[[B, ...]]       per-layer statistics (Gram matrices for deep
                                             judges), compared by the texture loss
  * text_embed(p)    -> [len(p), D]          optional (CLAP); raises otherwise

Conventions travel WITH the data: judges accept `MelTensor` / `WaveTensor`, never bare
tensors, and `check_input` refuses anything whose MelSpec differs from `self.mel_spec`.
The only sanctioned way to turn the NCA's log-mel into a judge's input is
`judges.adapter.JudgeAdapter`, which converts explicitly or raises.

Judges also document the exact tensor that enters their network (`model_input` /
`model_input_shape`) so tests can check the adapter + preprocessing end-to-end.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum

import torch
from torch import nn

from ..audio import MelSpec


class Domain(str, Enum):
    MEL = "mel"
    WAVE = "wave"


class MelConventionError(ValueError):
    """Raised whenever a tensor's mel convention does not match what a consumer expects."""


class UnsupportedError(NotImplementedError):
    pass


@dataclass
class MelTensor:
    """A log-mel batch [B, n_mels, T] together with the convention it is expressed in."""

    data: torch.Tensor
    spec: MelSpec

    def __post_init__(self):
        if self.data.dim() != 3:
            raise MelConventionError(f"MelTensor must be [B, n_mels, T], got shape {tuple(self.data.shape)}")
        if self.data.shape[1] != self.spec.n_mels:
            raise MelConventionError(
                f"MelTensor has {self.data.shape[1]} mel bins but its spec says {self.spec.n_mels}"
            )

    @property
    def n_frames(self) -> int:
        return self.data.shape[-1]


@dataclass
class WaveTensor:
    """A waveform batch [B, N] (float, nominally in [-1, 1]) with its sample rate.

    `periodic=True` asserts that each row is exactly ONE PERIOD of a seamless loop (the NCA's
    circular grid through the circular vocoder, or a crossfaded reference loop). Judges that
    tile their input to a fixed length (CLAP `loop`, AST-wave) require it, and judges that
    frame their input analyse periodic inputs circularly, so generator and reference are
    always seen in the same geometry (NOTES.md §21).
    """

    data: torch.Tensor  # [B, N], float in [-1, 1]
    sample_rate: int
    periodic: bool = False

    def __post_init__(self):
        if self.data.dim() != 2:
            raise ValueError(f"WaveTensor must be [B, N], got {tuple(self.data.shape)}")

    @property
    def n_samples(self) -> int:
        return self.data.shape[-1]


# Plausible value ranges per log convention, used to catch a tensor whose *label* is right
# but whose *values* are in another convention (e.g. dB values wrapped as natural-log, or
# already-normalised features). The lower bound is the discriminating one: real log-mels
# are floored (ln: -15.9, dB: -69.2 for the float32-eps floor), so a min far below the
# floor means a wrong convention. Upper bounds are loose: a diverging NCA may legitimately
# overshoot for a while and that must not kill a 9-hour run (the overflow loss handles it).
_PLAUSIBLE = {
    "ln": (-40.0, 200.0),
    "db": (-160.0, 900.0),
}


def check_mel_values(x: MelTensor, where: str) -> None:
    d = x.data.detach()
    if not torch.isfinite(d).all():
        raise MelConventionError(f"{where}: non-finite values in log-mel input")
    lo, hi = _PLAUSIBLE[x.spec.log]
    mn, mx = float(d.min()), float(d.max())
    if mn < lo or mx > hi:
        raise MelConventionError(
            f"{where}: values in [{mn:.2f}, {mx:.2f}] are implausible for log={x.spec.log!r} "
            f"(expected within [{lo}, {hi}]). Is this tensor in another convention "
            f"(dB vs ln, or already normalised)?"
        )
    floor = x.spec.log_floor
    if mn < floor - 1e-3 * max(1.0, abs(floor)):
        raise MelConventionError(
            f"{where}: min {mn:.3f} is below the spec's log floor {floor:.3f}; inputs must be floored "
            "(JudgeAdapter does this)"
        )


class Judge(nn.Module, ABC):
    """Frozen feature extractor. Subclasses set `name`, `domain`, and implement the abstracts."""

    name: str = "judge"
    domain: Domain = Domain.MEL
    supports_text: bool = False

    def __init__(self):
        super().__init__()

    # ---- conventions -------------------------------------------------------------------

    @property
    def mel_spec(self) -> MelSpec | None:
        """The exact log-mel convention a MEL-domain judge accepts. None for WAVE judges."""
        return None

    @property
    def sample_rate(self) -> int:
        spec = self.mel_spec
        if spec is None:
            raise NotImplementedError
        return spec.sample_rate

    @property
    def n_mels(self) -> int | None:
        spec = self.mel_spec
        return None if spec is None else spec.n_mels

    @property
    def expects_db(self) -> bool:
        spec = self.mel_spec
        return spec is not None and spec.log == "db"

    # ---- input validation --------------------------------------------------------------

    def check_input(self, x) -> None:
        if self.domain == Domain.MEL:
            if not isinstance(x, MelTensor):
                raise MelConventionError(f"{self.name}: expected MelTensor, got {type(x).__name__}")
            if x.spec != self.mel_spec:
                raise MelConventionError(
                    f"{self.name}: mel convention mismatch, fields differ (input, judge): {x.spec.diff(self.mel_spec)}"
                )
            check_mel_values(x, self.name)
            self.check_frames(x.n_frames)
        else:
            if not isinstance(x, WaveTensor):
                raise TypeError(f"{self.name}: expected WaveTensor, got {type(x).__name__}")
            if x.sample_rate != self.sample_rate:
                raise MelConventionError(f"{self.name}: expects {self.sample_rate} Hz audio, got {x.sample_rate} Hz")
            if not torch.isfinite(x.data).all():
                raise MelConventionError(f"{self.name}: non-finite waveform")

    def check_frames(self, n_frames: int) -> None:
        """Override to restrict admissible input lengths."""

    @property
    def wants_loop_reference(self) -> bool:
        """True if this judge's statistics treat its input as circular or tile it, so that
        reference crops must be crossfaded LOOPS (circular log-mels) rather than ordinary
        slices; otherwise the target contains a splice the generator cannot produce
        (NOTES.md §14, §21). `data.reference_mode: auto` follows this."""
        return self.domain == Domain.WAVE

    # ---- what actually enters the network ----------------------------------------------

    def model_input(self, x) -> torch.Tensor:
        """The tensor fed to the underlying network (after judge-internal normalisation)."""
        self.check_input(x)
        return x.data

    def model_input_shape(self, batch: int, n_frames: int) -> tuple[int, ...]:
        """Documented shape of `model_input` for a grid of `n_frames` frames."""
        return (batch, self.n_mels, n_frames)

    # ---- outputs -----------------------------------------------------------------------

    @abstractmethod
    def embed(self, x) -> torch.Tensor:
        """[B, D] pooled embedding."""

    @abstractmethod
    def texture_stats(self, x) -> list[torch.Tensor]:
        """Per-layer statistics, each [B, ...]. Must be differentiable w.r.t. x.data."""

    def stat_names(self) -> list[str]:
        return [f"stat{i}" for i in range(len(self.stat_weights()))]

    def stat_weights(self) -> list[float]:
        """Loss weight for each element of texture_stats (same order)."""
        raise NotImplementedError

    def text_embed(self, prompts: list[str]) -> torch.Tensor:
        raise UnsupportedError(f"judge {self.name!r} has no text tower")

    # ---- frozen-ness -------------------------------------------------------------------

    def freeze(self) -> "Judge":
        for p in self.parameters():
            p.requires_grad_(False)
        return self.eval()

    def train(self, mode: bool = True):  # judges are always in eval mode (dropout, norms)
        return super().train(False)


def gram(feats: torch.Tensor) -> torch.Tensor:
    """feats [B, N, D] -> [B, D, D] Gram normalised by the number of positions N (fp32)."""
    f = feats.float()
    return torch.einsum("bnd,bne->bde", f, f) / f.shape[1]


def l2_normalise(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


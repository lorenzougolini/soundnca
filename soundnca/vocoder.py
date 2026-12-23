"""mel -> waveform.

GriffinLimVocoder  any convention, NOT differentiable, listening only (stage 1 exports).
Vocos              `charactr/vocos-mel-24khz` (Siuzdak 2023), differentiable, the single
                   shared bridge from the NCA grid to every waveform-domain judge (stage 2).

Why one shared vocoder (NOTES.md §9): every waveform judge sees the NCA through the SAME
Vocos, so vocoder artefacts are a common mode across judges and cannot bias the cross-judge
audit in favour of one judge. The grid is in Vocos's own convention (`audio.VOCOS24K`), so
the vocoder input needs zero conversion; `check_vocoder_input` asserts exact equality.

The Vocos architecture is re-implemented here (≈60 lines) instead of importing the `vocos`
package, because that package imports torchaudio (NOTES.md §17). Weights are the published
checkpoint, loaded from the HF hub; `tests/test_vocoder.py` checks that our feature
extractor reproduces the mel filterbank and window stored IN that checkpoint, and the slow
test checks resynthesis quality on real audio.

Circular synthesis: the NCA grid is circular in time. Vocos's convolutions zero-pad, so
vocoding the grid as-is would create edge artefacts at both ends, and a tiled output would
click at every seam. `Vocos.forward(circular=True)` pads the grid periodically by
`circular_pad` frames (> the receptive field: 7-tap embed + 8 x 7-tap depthwise convs = 27
frames, plus 2 frames of ISTFT overlap), synthesises, and cuts exactly one period of
T * hop samples. The result is a seamless loop (tested), aligned so that sample n of the
output corresponds to time n / sr of the grid (frame t is centred on sample t * hop).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn.functional as F
from torch import nn

from .audio import VOCOS24K, MelSpec, logmel_to_wave
from .judges.base import MelConventionError, MelTensor, WaveTensor

VOCOS_CHECKPOINT = "charactr/vocos-mel-24khz"
# Pinned hub revision (snapshot hash) so a re-upload cannot silently change the vocoder.
VOCOS_REVISION = "0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21"


class Vocoder(ABC):
    differentiable: bool = False

    @property
    @abstractmethod
    def mel_spec(self) -> MelSpec | None: ...

    @abstractmethod
    def mel_to_wave(self, x: MelTensor) -> WaveTensor: ...


def check_vocoder_input(voc: "Vocoder", x: MelTensor) -> None:
    if not isinstance(x, MelTensor):
        raise MelConventionError(f"vocoder expects a MelTensor, got {type(x).__name__}")
    if voc.mel_spec is not None and x.spec != voc.mel_spec:
        raise MelConventionError(f"vocoder convention mismatch (input, vocoder): {x.spec.diff(voc.mel_spec)}")


class GriffinLimVocoder(Vocoder):
    """Any convention, not differentiable (runs under no_grad). For listening/exports only."""

    differentiable = False

    def __init__(self, n_iter: int = 64):
        self.n_iter = n_iter

    @property
    def mel_spec(self) -> None:
        return None  # works on whatever spec the MelTensor carries

    @torch.no_grad()
    def mel_to_wave(self, x: MelTensor) -> WaveTensor:
        return WaveTensor(logmel_to_wave(x.data, x.spec, n_iter=self.n_iter), x.spec.sample_rate)


# --------------------------------------------------------------------------------------
# Vocos (architecture of vocos.models.VocosBackbone + vocos.heads.ISTFTHead)
# --------------------------------------------------------------------------------------


class _ConvNeXtBlock(nn.Module):
    def __init__(self, dim: int, intermediate_dim: int):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, intermediate_dim)
        self.pwconv2 = nn.Linear(intermediate_dim, dim)
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, C, T]
        r = x
        x = self.dwconv(x).transpose(1, 2)
        x = self.pwconv2(F.gelu(self.pwconv1(self.norm(x))))
        return r + (self.gamma * x).transpose(1, 2)


class _Backbone(nn.Module):
    def __init__(self, input_channels: int, dim: int, intermediate_dim: int, num_layers: int):
        super().__init__()
        self.embed = nn.Conv1d(input_channels, dim, kernel_size=7, padding=3)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.convnext = nn.ModuleList([_ConvNeXtBlock(dim, intermediate_dim) for _ in range(num_layers)])
        self.final_layer_norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, n_mels, T] -> [B, T, dim]
        x = self.norm(self.embed(x).transpose(1, 2)).transpose(1, 2)
        for blk in self.convnext:
            x = blk(x)
        return self.final_layer_norm(x.transpose(1, 2))


class _Head(nn.Module):
    def __init__(self, dim: int, n_fft: int, hop: int):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        self.out = nn.Linear(dim, n_fft + 2)
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:  # [B, T, dim] -> [B, (T-1)*hop]
        # fp32: exp() of an fp16 log-magnitude and a half-precision iSTFT are both unsafe
        with torch.autocast(device_type=h.device.type, enabled=False):
            x = self.out(h.float()).transpose(1, 2)
            mag, p = x.chunk(2, dim=1)
            mag = torch.exp(mag).clamp(max=1e2)
            spec = torch.complex(mag * torch.cos(p), mag * torch.sin(p))
            return torch.istft(spec, self.n_fft, self.hop, self.n_fft, self.window.to(h.device), center=True)


class Vocos(nn.Module, Vocoder):
    """Differentiable Vocos on the `vocos24k` grid convention.

    mel_to_wave(MelTensor [B, 100, T]) -> WaveTensor [B, T*hop] (circular) at 24 kHz.
    `checkpoint=None` builds a randomly initialised network of the given size (tests only).
    """

    differentiable = True

    def __init__(
        self,
        checkpoint: str | None = VOCOS_CHECKPOINT,
        revision: str | None = VOCOS_REVISION,
        circular_pad: int = 32,
        dim: int = 512,
        intermediate_dim: int = 1536,
        num_layers: int = 8,
        cache_dir: str | None = None,
    ):
        nn.Module.__init__(self)
        spec = VOCOS24K
        self._spec = spec
        self.circular_pad = int(circular_pad)
        receptive = 3 + 3 * num_layers + 2
        if self.circular_pad < receptive:
            raise ValueError(f"circular_pad={circular_pad} < Vocos receptive field ({receptive} frames): loops would click")
        self.backbone = _Backbone(spec.n_mels, dim, intermediate_dim, num_layers)
        self.head = _Head(dim, spec.n_fft, spec.hop_length)
        if checkpoint is not None:
            self._load(checkpoint, revision, cache_dir)
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def _load(self, checkpoint: str, revision: str | None, cache_dir: str | None) -> None:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(checkpoint, "pytorch_model.bin", revision=revision, cache_dir=cache_dir)
        sd = torch.load(path, map_location="cpu", weights_only=True)
        # The checkpoint stores its own feature extractor: it MUST be our grid convention.
        fb = sd.pop("feature_extractor.mel_spec.mel_scale.fb").T
        win = sd.pop("feature_extractor.mel_spec.spectrogram.window")
        from .audio import analysis_window, mel_filterbank

        if (fb - mel_filterbank(self._spec)).abs().max() > 1e-4 or (win - analysis_window(self._spec)).abs().max() > 1e-5:
            raise MelConventionError(f"{checkpoint}: stored feature extractor does not match audio.VOCOS24K")
        sd.pop("head.istft.window", None)
        missing, unexpected = self.load_state_dict(sd, strict=False)
        missing = [k for k in missing if not k.endswith("window")]
        if missing or unexpected:
            raise RuntimeError(f"Vocos weights do not match the architecture: missing {missing}, unexpected {unexpected}")

    def train(self, mode: bool = True):  # frozen: always eval
        return super().train(False)

    @property
    def mel_spec(self) -> MelSpec:
        return self._spec

    def forward(self, logmel: torch.Tensor, circular: bool = True) -> torch.Tensor:
        """[B, n_mels, T] ln-magnitude mel -> [B, T*hop] (circular) or [B, (T-1)*hop]."""
        if circular:
            p = self.circular_pad
            t = logmel.shape[-1]
            idx = torch.arange(-p, t + p, device=logmel.device) % t
            wave = self.head(self.backbone(logmel[..., idx]))
            hop = self._spec.hop_length
            return wave[:, p * hop : (p + t) * hop]
        return self.head(self.backbone(logmel))

    def mel_to_wave(self, x: MelTensor, circular: bool = True) -> WaveTensor:
        check_vocoder_input(self, x)
        return WaveTensor(self(x.data, circular=circular), self._spec.sample_rate, periodic=circular)


def build_vocoder(name: str, params: dict | None = None) -> Vocoder:
    params = dict(params or {})
    if name == "vocos":
        return Vocos(**params)
    if name == "griffinlim":
        return GriffinLimVocoder(**params)
    raise ValueError(f"unknown vocoder {name!r} (vocos | griffinlim)")

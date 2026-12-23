"""Mel front end (forward + listening-only inverse), datasets and slicing.

The single most important object here is `MelSpec`: a frozen description of a log-mel
convention. Every log-mel tensor that crosses a module boundary travels together with its
MelSpec (see `judges.base.MelTensor`), and judges refuse inputs whose spec differs from the
one they declare. Two specs are equal iff every field is equal -- there is no "close enough".

Forward transform
-----------------
Implemented directly in torch (no torchaudio dependency) so that it is differentiable,
runs on GPU, and its behaviour is pinned by this file rather than by a library version.
With `mel_scale="kaldi"` and the default `MelConfig` it reproduces
`torchaudio.compliance.kaldi.fbank(..., window_type="hanning", dither=0)` and therefore
`transformers.ASTFeatureExtractor` (verified in tests/test_audio.py).

Inverse transform
-----------------
`logmel_to_wave` = non-negative least-squares un-mel + Griffin-Lim + de-emphasis. It is for
LISTENING ONLY: it runs under `torch.no_grad()` and must never be on the loss path.
Griffin-Lim phase artefacts ("phasiness", smeared transients) are expected at stage 1.
"""

from __future__ import annotations

import csv
import math
import shutil
import urllib.request
import zipfile
from dataclasses import asdict, dataclass, fields
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import DataConfig, MelConfig

# --------------------------------------------------------------------------------------
# Mel convention
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class MelSpec:
    sample_rate: int = 16000
    n_fft: int = 512
    win_length: int = 400
    hop_length: int = 160
    n_mels: int = 128
    f_min: float = 20.0
    f_max: float | None = None
    mel_scale: str = "kaldi"
    window: str = "hann_symmetric"
    preemphasis: float = 0.97
    remove_dc: bool = True
    center: bool = False
    log: str = "ln"
    floor: float = 1.1920928955078125e-07
    # Exponent applied to |STFT| before the filterbank: 2 = power (Kaldi, CLAP, PANNs),
    # 1 = magnitude (Vocos / torchaudio MelSpectrogram(power=1)). The log and the floor apply
    # to the mel value in THIS domain, so ln-magnitude and ln-power differ by a factor of 2.
    power: float = 2.0

    @classmethod
    def from_config(cls, c: MelConfig) -> "MelSpec":
        return cls(**{f.name: getattr(c, f.name) for f in fields(cls)})

    @property
    def f_max_hz(self) -> float:
        return float(self.f_max) if self.f_max is not None else self.sample_rate / 2.0

    @property
    def frame_rate(self) -> float:
        return self.sample_rate / self.hop_length

    @property
    def n_freqs(self) -> int:
        return self.n_fft // 2 + 1

    @property
    def log_floor(self) -> float:
        """Value of the log-mel at the floor (i.e. digital silence)."""
        return math.log(self.floor) if self.log == "ln" else 10.0 * math.log10(self.floor)

    def diff(self, other: "MelSpec") -> dict[str, tuple]:
        a, b = asdict(self), asdict(other)
        return {k: (a[k], b[k]) for k in a if a[k] != b[k]}

    def n_frames(self, n_samples: int) -> int:
        if self.center:
            return 1 + n_samples // self.hop_length
        if n_samples < self.win_length:
            return 0
        return 1 + (n_samples - self.win_length) // self.hop_length

    def describe(self) -> str:
        what = {2.0: "power", 1.0: "magnitude"}.get(self.power, f"|X|^{self.power:g}")
        return (
            f"{self.n_mels} {self.mel_scale}-mels @ {self.sample_rate} Hz, "
            f"{self.f_min:g}-{self.f_max_hz:g} Hz, win {self.win_length}/fft {self.n_fft}/hop {self.hop_length}"
            f"{' centred' if self.center else ''}, log={self.log} of {what}, floor={self.floor:g}"
        )

    def to_log_power(self, x):
        """This spec's log-mel values -> natural log of mel POWER (for statistics that are
        defined on power, e.g. envelope compression and silence detection)."""
        k = 2.0 / self.power
        return x * k if self.log == "ln" else x * (k * math.log(10.0) / 10.0)


# Named grid conventions (NOTES.md §1, §9). These are the ONLY two conventions an NCA grid
# is trained on; configs/grid/*.yaml spell them out field by field.
#
# kaldi16k: AST's Kaldi fbank front end (stage 1). The AST mel-direct path needs no conversion.
KALDI16K = MelSpec()
# vocos24k: the training front end of `charactr/vocos-mel-24khz` (torchaudio
# MelSpectrogram(sample_rate=24000, n_fft=1024, hop_length=256, n_mels=100, center=True,
# power=1) -> log(clamp(x, 1e-7))). Every waveform-domain judge is reached through Vocos,
# so this grid needs no conversion for any of them (stage 2).
VOCOS24K = MelSpec(
    sample_rate=24000,
    n_fft=1024,
    win_length=1024,
    hop_length=256,
    n_mels=100,
    f_min=0.0,
    f_max=None,
    mel_scale="htk",
    window="hann_periodic",
    preemphasis=0.0,
    remove_dc=False,
    center=True,
    log="ln",
    floor=1e-7,
    power=1.0,
)
CONVENTIONS = {"kaldi16k": KALDI16K, "vocos24k": VOCOS24K}


# --------------------------------------------------------------------------------------
# Filterbanks
# --------------------------------------------------------------------------------------


def _hz_to_mel(f, scale: str):
    f = np.asarray(f, dtype=np.float64)
    if scale == "kaldi":
        return 1127.0 * np.log(1.0 + f / 700.0)
    if scale == "htk":
        return 2595.0 * np.log10(1.0 + f / 700.0)
    if scale == "slaney":  # librosa / Slaney Auditory Toolbox: linear below 1 kHz, log above
        f_sp = 200.0 / 3
        mels = f / f_sp
        min_log_hz, logstep = 1000.0, math.log(6.4) / 27.0
        min_log_mel = min_log_hz / f_sp
        return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, 1e-10) / min_log_hz) / logstep, mels)
    raise ValueError(scale)


def _mel_to_hz(m, scale: str):
    m = np.asarray(m, dtype=np.float64)
    if scale == "kaldi":
        return 700.0 * (np.exp(m / 1127.0) - 1.0)
    if scale == "htk":
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    if scale == "slaney":
        f_sp = 200.0 / 3
        min_log_hz, logstep = 1000.0, math.log(6.4) / 27.0
        min_log_mel = min_log_hz / f_sp
        return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), f_sp * m)
    raise ValueError(scale)


def mel_filterbank(spec: MelSpec) -> torch.Tensor:
    """[n_mels, n_fft//2 + 1] float32 filterbank in the power domain.

    kaldi : triangles in the *mel* domain, last FFT bin (Nyquist) always zero -- this is
            exactly Kaldi's `MelBanks` / torchaudio's `get_mel_banks` + zero pad column.
    htk   : triangles in Hz between htk-mel-spaced edges, no area normalisation.
    slaney: triangles in Hz between slaney-mel-spaced edges, slaney area normalisation.
    """
    n_freqs = spec.n_freqs
    fmin, fmax = spec.f_min, spec.f_max_hz
    if not (0 <= fmin < fmax <= spec.sample_rate / 2 + 1e-6):
        raise ValueError(f"bad mel range {fmin}-{fmax} for sr {spec.sample_rate}")
    if spec.mel_scale == "kaldi":
        num_fft_bins = spec.n_fft // 2
        bin_width = spec.sample_rate / spec.n_fft
        mel_lo, mel_hi = _hz_to_mel(fmin, "kaldi"), _hz_to_mel(fmax, "kaldi")
        delta = (mel_hi - mel_lo) / (spec.n_mels + 1)
        b = np.arange(spec.n_mels)[:, None]
        left, center, right = mel_lo + b * delta, mel_lo + (b + 1) * delta, mel_lo + (b + 2) * delta
        mel = _hz_to_mel(bin_width * np.arange(num_fft_bins), "kaldi")[None, :]
        up = (mel - left) / (center - left)
        down = (right - mel) / (right - center)
        fb = np.maximum(0.0, np.minimum(up, down))
        fb = np.concatenate([fb, np.zeros((spec.n_mels, 1))], axis=1)  # Nyquist column
    else:
        freqs = np.linspace(0, spec.sample_rate / 2, n_freqs)
        m_pts = np.linspace(_hz_to_mel(fmin, spec.mel_scale), _hz_to_mel(fmax, spec.mel_scale), spec.n_mels + 2)
        f_pts = _mel_to_hz(m_pts, spec.mel_scale)
        f_diff = np.diff(f_pts)
        slopes = f_pts[None, :] - freqs[:, None]
        down = -slopes[:, :-2] / f_diff[:-1]
        up = slopes[:, 2:] / f_diff[1:]
        fb = np.maximum(0.0, np.minimum(down, up)).T
        if spec.mel_scale == "slaney":
            enorm = 2.0 / (f_pts[2 : spec.n_mels + 2] - f_pts[: spec.n_mels])
            fb = fb * enorm[:, None]
    fb = torch.from_numpy(fb.astype(np.float32))
    empty = empty_mel_bins(fb)
    if empty and spec.mel_scale != "kaldi":
        raise ValueError(f"mel filterbank has empty filters {empty[:8]}...: too many mels for n_fft={spec.n_fft}")
    # Kaldi tolerates empty filters (128 kaldi-mels at n_fft=512 leaves a few low bands with
    # no FFT bin inside them). They are part of AST's training convention -- those bands are
    # always log(floor) in AST's inputs -- so we reproduce rather than "fix" them.
    return fb


def empty_mel_bins(fb_or_spec) -> list[int]:
    fb = mel_filterbank(fb_or_spec) if isinstance(fb_or_spec, MelSpec) else fb_or_spec
    return (fb.sum(1) == 0).nonzero().flatten().tolist()


def analysis_window(spec: MelSpec, device=None) -> torch.Tensor:
    n = spec.win_length
    if spec.window == "hann_symmetric":
        w = torch.hann_window(n, periodic=False, dtype=torch.float64)
    elif spec.window == "hann_periodic":
        w = torch.hann_window(n, periodic=True, dtype=torch.float64)
    elif spec.window == "povey":
        w = torch.hann_window(n, periodic=False, dtype=torch.float64).pow(0.85)
    else:
        raise ValueError(f"unknown window {spec.window!r}")
    return w.float().to(device)


# --------------------------------------------------------------------------------------
# Forward: waveform -> log-mel
# --------------------------------------------------------------------------------------


def _frames(wave: torch.Tensor, spec: MelSpec, circular: bool = False) -> torch.Tensor:
    """[B, N] -> [B, T, win] analysis frames.

    circular=False: the convention's own framing (Kaldi: no padding, `snip_edges`; centred
                    conventions: reflect-pad n_fft/2 like torch.stft / torchaudio / librosa).
    circular=True : the signal is ONE PERIOD of a loop (N must be a multiple of hop). Frames
                    are taken from the periodic extension, giving exactly N/hop frames that
                    tile seamlessly: frame t of the loop equals frame t of any longer tiling.
                    This is how both the NCA's (circular) grid and looped references are
                    analysed, so neither sees an edge the other does not (NOTES.md §21).
    """
    if spec.center and spec.win_length != spec.n_fft:
        raise NotImplementedError("centred framing with win_length < n_fft is not implemented (no preset uses it)")
    n = wave.shape[-1]
    if circular:
        if n % spec.hop_length:
            raise ValueError(f"circular framing needs a length that is a multiple of hop {spec.hop_length}, got {n}")
        lead = spec.n_fft // 2 if spec.center else 0
        idx = torch.arange(-lead, n - spec.hop_length + spec.win_length - lead, device=wave.device) % n
        return wave[..., idx].unfold(-1, spec.win_length, spec.hop_length)[..., : n // spec.hop_length, :]
    if spec.center:
        pad = spec.n_fft // 2
        wave = F.pad(wave.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
    if wave.shape[-1] < spec.win_length:
        raise ValueError(f"waveform of {wave.shape[-1]} samples is shorter than one window ({spec.win_length})")
    return wave.unfold(-1, spec.win_length, spec.hop_length)  # [B, T, win]


def power_spectrogram(wave: torch.Tensor, spec: MelSpec, circular: bool = False) -> torch.Tensor:
    """[B, N] float waveform in [-1, 1] -> [B, n_freqs, T] |STFT|^spec.power."""
    if wave.dim() == 1:
        wave = wave.unsqueeze(0)
    fr = _frames(wave.float(), spec, circular)
    if spec.remove_dc:
        fr = fr - fr.mean(dim=-1, keepdim=True)
    if spec.preemphasis:
        prev = torch.cat([fr[..., :1], fr[..., :-1]], dim=-1)  # Kaldi: x[0] -= p * x[0]
        fr = fr - spec.preemphasis * prev
    fr = fr * analysis_window(spec, fr.device)
    spec_c = torch.fft.rfft(fr, n=spec.n_fft, dim=-1)  # zero-pad at the end, like Kaldi
    if spec.power == 2.0:
        out = spec_c.real.square() + spec_c.imag.square()  # no sqrt: finite gradient at 0
    else:
        out = spec_c.abs().pow(spec.power)
    return out.transpose(1, 2)


def power_to_log(p: torch.Tensor, spec: MelSpec) -> torch.Tensor:
    p = p.clamp_min(spec.floor)
    return p.log() if spec.log == "ln" else 10.0 * p.log10()


def log_to_power(x: torch.Tensor, spec: MelSpec) -> torch.Tensor:
    return x.exp() if spec.log == "ln" else torch.pow(10.0, x / 10.0)


class MelTransform(torch.nn.Module):
    """waveform [B, N] -> log-mel [B, n_mels, T] in the convention described by `spec`."""

    def __init__(self, spec: MelSpec):
        super().__init__()
        self.spec = spec
        self.register_buffer("fb", mel_filterbank(spec), persistent=False)

    def forward(self, wave: torch.Tensor, circular: bool = False) -> torch.Tensor:
        # fp32 throughout: under fp16 autocast the FFT and a 1e-10 floor would underflow
        with torch.autocast(device_type=wave.device.type, enabled=False):
            p = power_spectrogram(wave.float(), self.spec, circular)
            mel = torch.matmul(self.fb.to(p.device), p)
            return power_to_log(mel, self.spec)


def wave_to_logmel(wave: torch.Tensor, spec: MelSpec, circular: bool = False) -> torch.Tensor:
    return MelTransform(spec).to(wave.device)(wave, circular=circular)


# --------------------------------------------------------------------------------------
# Inverse: log-mel -> waveform (LISTENING ONLY)
# --------------------------------------------------------------------------------------


@torch.no_grad()
def mel_to_linear_power(mel_power: torch.Tensor, spec: MelSpec, n_iter: int = 100) -> torch.Tensor:
    """Non-negative least-squares inverse of the mel filterbank (multiplicative updates).

    mel_power: [B, n_mels, T] (linear power) -> [B, n_freqs, T] (linear power).
    """
    fb = mel_filterbank(spec).to(mel_power.device, torch.float64)
    m = mel_power.double()
    s = torch.linalg.pinv(fb) @ m
    s = s.clamp_min(0) + 1e-12
    fbt = fb.T
    fbt_m = fbt @ m
    for _ in range(n_iter):
        s = s * fbt_m / (fbt @ (fb @ s) + 1e-20)
    return s.float()


@torch.no_grad()
def griffin_lim(mag: torch.Tensor, spec: MelSpec, n_iter: int = 64, momentum: float = 0.99, seed: int = 0) -> torch.Tensor:
    """Fast Griffin-Lim (Perraudin et al. 2013). mag: [B, n_freqs, T] -> wave [B, N]."""
    win = torch.hann_window(spec.n_fft, periodic=True, device=mag.device)
    kw = dict(n_fft=spec.n_fft, hop_length=spec.hop_length, win_length=spec.n_fft, window=win, center=True)
    length = (mag.shape[-1] - 1) * spec.hop_length
    g = torch.Generator(device="cpu").manual_seed(seed)
    angles = torch.exp(2j * math.pi * torch.rand(mag.shape, generator=g)).to(mag.device)
    prev = torch.zeros_like(angles)
    wave = None
    for _ in range(n_iter):
        wave = torch.istft(mag * angles, length=length, **kw)
        rebuilt = torch.stft(wave, return_complex=True, **kw)
        new = rebuilt - (momentum / (1 + momentum)) * prev if momentum else rebuilt
        prev = rebuilt
        angles = new / new.abs().clamp_min(1e-16)
    return torch.istft(mag * angles, length=length, **kw)


@torch.no_grad()
def logmel_to_wave(logmel: torch.Tensor, spec: MelSpec, n_iter: int = 64, nnls_iter: int = 100) -> torch.Tensor:
    """log-mel [B, n_mels, T] (or [n_mels, T]) -> waveform [B, N]. Listening only."""
    if logmel.dim() == 2:
        logmel = logmel.unsqueeze(0)
    # un-mel in the spec's own domain (|X|^p), then to magnitude
    lin = mel_to_linear_power(log_to_power(logmel.float(), spec), spec, n_iter=nnls_iter)
    mag = lin.clamp_min(0).pow(1.0 / spec.power)
    # The expected |STFT|^2 of a stationary signal scales with sum(w^2) of the analysis
    # window; Griffin-Lim's STFT uses a periodic Hann of length n_fft. Rescale so a
    # re-analysis of the output has the input's level (needed for the roundtrip test;
    # irrelevant after peak-normalisation).
    w_ana = analysis_window(spec, lin.device)
    w_gl = torch.hann_window(spec.n_fft, periodic=True, device=lin.device)
    mag = mag * (w_gl.pow(2).sum() / w_ana.pow(2).sum()).sqrt()
    wave = griffin_lim(mag, spec, n_iter=n_iter)
    if not spec.center:
        # Griffin-Lim's (centred) frame t is centred on sample t*hop; a non-centred analysis
        # frame t is centred on t*hop + win/2. Without this shift re-analysis is misaligned by
        # ~1.25 frames (measured: 7 dB -> 1.5 dB roundtrip error).
        half = spec.win_length // 2
        wave = F.pad(wave, (half, spec.win_length - half))
    if spec.preemphasis:
        wave = deemphasis(wave, spec.preemphasis)
    return wave


def deemphasis(wave: torch.Tensor, coef: float) -> torch.Tensor:
    from scipy.signal import lfilter

    out = lfilter([1.0], [1.0, -coef], wave.detach().cpu().double().numpy(), axis=-1)
    return torch.from_numpy(out).float().to(wave.device)


def normalise_peak(wave: torch.Tensor, peak: float = 0.9) -> torch.Tensor:
    m = wave.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    return wave / m * peak


# --------------------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------------------


def resample(wave: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return wave
    from scipy.signal import resample_poly

    frac = Fraction(sr_out, sr_in).limit_denominator(10000)
    return resample_poly(wave, frac.numerator, frac.denominator).astype(np.float32)


def load_audio(path: str | Path, sample_rate: int) -> torch.Tensor:
    """Mono float32 in [-1, 1] at `sample_rate`. (Note: NOT scaled to int16 -- the HF AST
    checkpoint's normalisation constants were computed on float audio.)"""
    import soundfile as sf

    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    return torch.from_numpy(resample(x, sr, sample_rate))


def save_wav(path: str | Path, wave: torch.Tensor, sample_rate: int) -> None:
    import soundfile as sf

    x = wave.detach().float().cpu().flatten().clamp(-1, 1).numpy()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), x, sample_rate, subtype="PCM_16")


# --------------------------------------------------------------------------------------
# Datasets
# --------------------------------------------------------------------------------------


class TextureSource:
    """Interface for anything that can provide reference texture clips.

    Subclasses: ESC50 (implemented), FSD50K (hook), SyntheticTexture (tests/offline).
    """

    def categories(self) -> list[str]:
        raise NotImplementedError

    def files(self, category: str) -> list[str]:
        raise NotImplementedError

    def load(self, file_id: str, sample_rate: int) -> torch.Tensor:
        raise NotImplementedError

    def category_of(self, file_id: str) -> str:
        raise NotImplementedError


class ESC50(TextureSource):
    """ESC-50 (Piczak 2015), 2000 x 5 s clips, 50 classes, CC BY-NC. Auto-downloads (~650 MB).

    Note: ESC-50 has a `rain` class but no specific "rain on a roof" class; several rain
    clips are recorded on/under roofs. Pick a reference by listening, then pin it by filename
    with `data.ref_file`.
    """

    N_CLIPS = 2000

    def __init__(self, root: str | Path, download: bool = True, url: str | None = None):
        self.root = Path(root)
        self.base = self.root / "ESC-50-master"
        if not (self.base / "meta" / "esc50.csv").exists():
            if not download:
                raise FileNotFoundError(f"ESC-50 not found under {self.base} and data.download is false")
            self._download(url or DataConfig().esc50_url)
        with open(self.base / "meta" / "esc50.csv") as f:
            self.meta = list(csv.DictReader(f))
        if len(self.meta) != self.N_CLIPS:
            raise RuntimeError(f"ESC-50 metadata has {len(self.meta)} rows, expected {self.N_CLIPS}: corrupt download?")
        self._by_file = {r["filename"]: r for r in self.meta}

    def _download(self, url: str) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        zpath = self.root / "esc50.zip"
        tmp = zpath.with_suffix(".zip.part")
        print(f"[ESC-50] downloading {url} -> {zpath}")
        with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f, length=1 << 20)
        tmp.rename(zpath)
        print("[ESC-50] extracting")
        with zipfile.ZipFile(zpath) as z:
            z.extractall(self.root)
        zpath.unlink()
        n = len(list((self.base / "audio").glob("*.wav")))
        if n != self.N_CLIPS:
            raise RuntimeError(f"ESC-50 extraction produced {n} wavs, expected {self.N_CLIPS}")

    def categories(self) -> list[str]:
        return sorted({r["category"] for r in self.meta})

    def files(self, category: str) -> list[str]:
        out = sorted(r["filename"] for r in self.meta if r["category"] == category)
        if not out:
            raise KeyError(f"no ESC-50 clips for category {category!r}; valid: {self.categories()}")
        return out

    def category_of(self, file_id: str) -> str:
        return self._by_file[file_id]["category"]

    def load(self, file_id: str, sample_rate: int) -> torch.Tensor:
        if file_id not in self._by_file:
            raise KeyError(f"{file_id!r} is not an ESC-50 file name")
        return load_audio(self.base / "audio" / file_id, sample_rate)


class FSD50K(TextureSource):
    """Hook for FSD50K (Fonseca et al. 2022). Not implemented at stage 1.

    Expected layout under `root`: FSD50K.dev_audio/*.wav, FSD50K.ground_truth/dev.csv
    (columns fname, labels, mids, split). Implement `files(category)` by filtering `labels`
    on an AudioSet ontology name, and keep `load` identical to ESC50.load.
    """

    def __init__(self, root: str | Path, download: bool = False, url: str | None = None):
        raise NotImplementedError(
            "FSD50K source is a stage-2 hook. Download manually (Zenodo record 4060432) and "
            "implement files()/load() in soundnca/audio.py::FSD50K."
        )


class SyntheticTexture(TextureSource):
    """Deterministic procedural 'rain-like' texture: coloured noise + random clicks + a
    slowly modulated band. Used by tests and by offline smoke runs (no download)."""

    def __init__(self, seconds: float = 3.0, seed: int = 0):
        self.seconds, self.seed = seconds, seed

    def categories(self) -> list[str]:
        return ["synthetic"]

    def files(self, category: str) -> list[str]:
        return ["synthetic-0"]

    def category_of(self, file_id: str) -> str:
        return "synthetic"

    def load(self, file_id: str, sample_rate: int) -> torch.Tensor:
        from scipy.signal import butter, sosfilt

        rng = np.random.default_rng(self.seed)
        n = int(self.seconds * sample_rate)
        t = np.arange(n) / sample_rate
        noise = sosfilt(butter(4, [1500, 5000], btype="band", fs=sample_rate, output="sos"), rng.standard_normal(n))
        clicks = np.zeros(n)
        idx = rng.integers(0, n - 64, size=int(40 * self.seconds))
        for i in idx:
            clicks[i : i + 64] += rng.uniform(0.3, 1.0) * np.exp(-np.arange(64) / 8.0) * rng.standard_normal(64)
        hum = 0.3 * np.sin(2 * np.pi * 220 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.7 * t))
        x = 0.4 * noise / (np.abs(noise).max() + 1e-9) + 0.5 * clicks + hum
        x = 0.8 * x / np.abs(x).max()
        return torch.from_numpy(x.astype(np.float32))


def build_source(cfg: DataConfig) -> TextureSource:
    if cfg.dataset == "esc50":
        return ESC50(cfg.root, download=cfg.download, url=cfg.esc50_url)
    if cfg.dataset == "fsd50k":
        return FSD50K(cfg.root, download=cfg.download)
    if cfg.dataset == "synthetic":
        return SyntheticTexture(seconds=cfg.synthetic_seconds)
    raise ValueError(cfg.dataset)


def resolve_reference(cfg: DataConfig, source: TextureSource) -> str:
    if cfg.ref_file:
        return cfg.ref_file
    if cfg.texture_classes and cfg.dataset == "esc50":
        unknown = sorted(set(cfg.texture_classes) - set(source.categories()))
        if unknown:
            raise ValueError(f"data.texture_classes has names that are not ESC-50 categories: {unknown}")
    files = source.files(cfg.ref_category)
    if cfg.texture_classes and cfg.ref_category not in cfg.texture_classes and cfg.dataset == "esc50":
        raise ValueError(
            f"ref_category {cfg.ref_category!r} is not in data.texture_classes {cfg.texture_classes}; "
            "add it there deliberately if you really want a non-texture reference"
        )
    if not 0 <= cfg.ref_index < len(files):
        raise IndexError(f"ref_index {cfg.ref_index} out of range for {len(files)} clips of {cfg.ref_category!r}")
    return files[cfg.ref_index]


# --------------------------------------------------------------------------------------
# Slicing
# --------------------------------------------------------------------------------------


def reference_crops(logmel: torch.Tensor, n_frames: int, n_crops: int, spec: MelSpec, silence_db: float) -> torch.Tensor:
    """[F, T_full] log-mel -> [n, F, n_frames] evenly spaced crops, silent crops dropped.

    If the clip is shorter than the grid, it is tiled (textures are assumed stationary).
    """
    if logmel.dim() != 2:
        raise ValueError(f"expected [F, T], got {tuple(logmel.shape)}")
    f, t = logmel.shape
    if t < n_frames:
        reps = math.ceil(n_frames / t)
        logmel = logmel.repeat(1, reps)
        t = logmel.shape[1]
    starts = torch.linspace(0, t - n_frames, n_crops).round().long().unique()
    crops = torch.stack([logmel[:, s : s + n_frames] for s in starts.tolist()])
    return _drop_silent(crops, spec, silence_db)


def _drop_silent(crops: torch.Tensor, spec: MelSpec, silence_db: float) -> torch.Tensor:
    keep = _keep_mask(crops, spec, silence_db)
    if keep.sum() == 0:
        raise RuntimeError("all reference crops were classified as silent")
    return crops[keep]


def slice_frames(logmel: torch.Tensor, n_frames: int, start: int = 0) -> torch.Tensor:
    if logmel.shape[-1] < start + n_frames:
        raise ValueError(f"cannot slice {n_frames} frames from {logmel.shape[-1]} starting at {start}")
    return logmel[..., start : start + n_frames]


# --------------------------------------------------------------------------------------
# Loops: references in the same (circular) geometry as the NCA grid
# --------------------------------------------------------------------------------------


def make_loop(wave: torch.Tensor, period: int, crossfade: int, start: int = 0) -> torch.Tensor:
    """One period of a seamless loop cut from `wave` [N] (or [B, N]) starting at `start`.

    Takes period + crossfade samples and folds the last `crossfade` samples onto the first
    with an equal-power (sin/cos) crossfade, so that sample period-1 continues smoothly into
    sample 0. Equal power keeps the level of uncorrelated (noise-like) textures constant
    through the fade. The seam is not removed, it is *spread* over `crossfade` samples; the
    NCA's grid has no seam at all, so keep crossfades short but not click-short (default
    0.25 s, NOTES.md §14).
    """
    if crossfade < 0 or crossfade > period:
        raise ValueError(f"crossfade must be in [0, period], got {crossfade} for period {period}")
    need = start + period + crossfade
    if wave.shape[-1] < need:
        raise ValueError(f"need {need} samples for a loop of {period} (+{crossfade} crossfade) at {start}, got {wave.shape[-1]}")
    seg = wave[..., start:need]
    out = seg[..., :period].clone()
    if crossfade:
        t = (torch.arange(crossfade, dtype=torch.float64, device=wave.device) + 0.5) / crossfade
        fade_in = torch.sin(0.5 * math.pi * t).to(wave.dtype)
        fade_out = torch.cos(0.5 * math.pi * t).to(wave.dtype)
        out[..., :crossfade] = seg[..., :crossfade] * fade_in + seg[..., period:need - start] * fade_out
    return out


def reference_loops(
    wave: torch.Tensor,
    spec: MelSpec,
    n_frames: int,
    n_loops: int,
    crossfade_s: float,
    silence_db: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evenly spaced crossfaded loops of `wave` [N] and their CIRCULAR log-mels.

    Returns (loops [n, n_frames*hop], logmel [n, F, n_frames]). The log-mel of a loop is
    computed on its periodic extension, so it tiles seamlessly exactly like the NCA's grid
    does; tiling it (AST `tile`, CLAP `loop`) inserts no splice the generator could not
    reproduce. Silent loops are dropped as in `reference_crops`.
    """
    period = n_frames * spec.hop_length
    xf = int(round(crossfade_s * spec.sample_rate))
    if wave.shape[-1] < period + xf:  # short clip: textures are stationary, tile it
        wave = wave.repeat(math.ceil((period + xf) / wave.shape[-1]) + 1)
    last = wave.shape[-1] - period - xf
    starts = torch.linspace(0, last, n_loops).round().long().unique().tolist()
    loops = torch.stack([make_loop(wave, period, xf, s) for s in starts])
    logmel = wave_to_logmel(loops, spec, circular=True)
    keep = _keep_mask(logmel, spec, silence_db)
    if keep.sum() == 0:
        raise RuntimeError("all reference loops were classified as silent")
    return loops[keep], logmel[keep]


def _keep_mask(crops: torch.Tensor, spec: MelSpec, silence_db: float) -> torch.Tensor:
    mean_power = spec.to_log_power(crops.double()).exp().flatten(1).mean(dim=1)
    energy_db = 10.0 * mean_power.clamp_min(1e-30).log10()
    return energy_db >= energy_db.max() - silence_db

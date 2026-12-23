"""Judges: frozen feature extractors that define what a 'good texture' is.

`build_judge(name, params, grid_spec, n_frames)` is the only constructor the rest of the code
uses. Which judges work on which grid (NOTES.md §1, §9, §25):

    judge       domain  kaldi16k grid            vocos24k grid
    melgram     mel     yes (grid-native)        yes (grid-native)
    mcdermott   mel     yes (grid-native)        yes (grid-native)
    ast         mel     yes (zero conversion)    no  -> use ast_wave
    ast_wave    wave    no (needs Vocos)         yes (Vocos -> 16 kHz -> Kaldi fbank)
    clap        wave    no (needs Vocos)         yes (Vocos -> 48 kHz)
    panns       wave    no (needs Vocos)         yes (Vocos -> 32 kHz)
"""

from __future__ import annotations

from fractions import Fraction

from ..audio import MelSpec
from .adapter import JudgeAdapter
from .base import Domain, Judge, MelConventionError, MelTensor, UnsupportedError, WaveTensor

JUDGES = ("melgram", "mcdermott", "ast", "ast_wave", "clap", "panns")


def _tuples(params: dict, keys) -> None:
    for k in keys:
        if k in params and params[k] is not None:
            params[k] = tuple(params[k])


def grid_samples(grid_spec: MelSpec, n_frames: int, sample_rate: int) -> int:
    """Samples in one period of an n_frames grid, at `sample_rate` (must be integral)."""
    n = Fraction(n_frames * grid_spec.hop_length * sample_rate, grid_spec.sample_rate)
    if n.denominator != 1:
        raise ValueError(
            f"{n_frames} grid frames ({n_frames * grid_spec.hop_length} samples at {grid_spec.sample_rate} Hz) is not "
            f"a whole number of samples at {sample_rate} Hz: circular resampling impossible. Choose nca.grid_frames "
            "so the period exists at every judge's rate (vocos24k: a multiple of 15, e.g. 240; NOTES.md §1)."
        )
    return int(n)


def build_judge(
    name: str,
    params: dict | None,
    grid_spec: MelSpec,
    n_frames: int | None = None,
    norm: tuple[float, float] | None = None,
) -> Judge:
    """Grid-native judges (melgram, mcdermott) are defined on the grid's own convention;
    pretrained judges declare their own convention and are reached via `JudgeAdapter`.
    `norm` = (visible_offset, visible_scale) of the grid, used by melgram's normalisation
    unless its params override it."""
    params = dict(params or {})
    if name == "melgram":
        from .melgram import MelGramJudge

        _tuples(params, ("lags", "lag_weights"))
        if norm is not None:
            params.setdefault("offset", norm[0])
            params.setdefault("scale", norm[1])
        return MelGramJudge(grid_spec, **params)
    if name == "mcdermott":
        from .mcdermott import McDermottJudge

        _tuples(params, ("mod_centres_hz",))
        return McDermottJudge(grid_spec, **params)
    if name == "ast":
        from .ast_judge import ASTJudge

        _tuples(params, ("layers", "layer_weights"))
        params.setdefault("n_frames", n_frames)
        return ASTJudge(**params)
    if name == "ast_wave":
        from .ast_judge import ASTWaveJudge

        _tuples(params, ("layers", "layer_weights"))
        n = grid_samples(grid_spec, n_frames, 16000) if n_frames is not None else None
        return ASTWaveJudge(n_samples=n, **params)
    if name == "clap":
        from .clap_judge import CLAPJudge

        _tuples(params, ("stages", "stage_weights"))
        return CLAPJudge(**params)
    if name == "panns":
        from .panns_judge import PANNsJudge

        _tuples(params, ("blocks", "block_weights", "widths"))
        return PANNsJudge(**params)
    raise ValueError(f"unknown judge {name!r}; valid: {JUDGES}")


__all__ = [
    "Domain",
    "Judge",
    "JudgeAdapter",
    "MelConventionError",
    "MelTensor",
    "UnsupportedError",
    "WaveTensor",
    "build_judge",
    "grid_samples",
    "JUDGES",
]

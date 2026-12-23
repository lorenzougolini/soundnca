"""Objectives. Each maps the NCA's log-mel [B, F, T] (grid convention) to a per-sample loss [B].

TextureObjective  reference matching (Niklasson et al. 2021): weighted distance between the
                  judge's texture statistics of the NCA output and of the reference.
PromptObjective   prompt matching (ASAL, Kumar et al. 2024): 1 - cos(judge.embed(audio),
                  judge.text_embed(prompt)). Generic over any judge with a text tower; it
                  becomes usable at stage 2 when a text-capable judge (CLAP) exists.

The overflow penalty lives in nca.py because it acts on the full state, not the log-mel.
"""

from __future__ import annotations

import torch
from torch import nn

from .audio import MelSpec
from .judges import Judge, JudgeAdapter, MelTensor, WaveTensor


def stat_distance(pred: torch.Tensor, target: torch.Tensor, normalisation: str = "relative", eps: float = 1e-12) -> torch.Tensor:
    """Per-sample squared distance between [B, ...] stats and a [...] (or [1, ...]) target.

    relative: ||s - t||^2 / ||t||^2. Makes each statistic's loss scale-free, so per-layer
              weights mean the same thing across layers and judges (Gram magnitudes differ by
              orders of magnitude between, say, AST layer 1 and a mel covariance).
    none    : mean squared error (Gatys/Niklasson style).
    """
    p = pred.float().flatten(1)
    t = target.float().reshape(1, -1).expand_as(p)
    if normalisation == "relative":
        return (p - t).pow(2).sum(dim=1) / (t[0].pow(2).sum() + eps)
    if normalisation == "none":
        return (p - t).pow(2).mean(dim=1)
    raise ValueError(normalisation)


@torch.no_grad()
def compute_target_stats(judge: Judge, adapter: JudgeAdapter, crops_logmel: torch.Tensor, spec: MelSpec, chunk: int = 4) -> list[torch.Tensor]:
    """Average each statistic over reference grids [n, F, T] sent through the SAME adapter
    path as the NCA's output (for waveform judges: through the vocoder). Returns [...] tensors."""
    return _average(lambda sl: judge.texture_stats(adapter(MelTensor(crops_logmel[sl].float(), spec))), crops_logmel.shape[0], chunk)


@torch.no_grad()
def compute_target_stats_audio(judge: Judge, adapter: JudgeAdapter, loops: torch.Tensor, sample_rate: int, chunk: int = 4) -> list[torch.Tensor]:
    """`judge.reference_path: audio`: statistics of the ORIGINAL reference loops [n, N] (at
    the grid's sample rate, so band-limited like the grid), bypassing the vocoder."""
    return _average(lambda sl: judge.texture_stats(adapter.wave(WaveTensor(loops[sl].float(), sample_rate, periodic=True))), loops.shape[0], chunk)


def _average(fn, n: int, chunk: int) -> list[torch.Tensor]:
    acc: list[torch.Tensor] | None = None
    for i in range(0, n, chunk):
        sums = [s.float().sum(dim=0) for s in fn(slice(i, i + chunk))]
        acc = sums if acc is None else [a + s for a, s in zip(acc, sums)]
    return [a / n for a in acc]


class TextureObjective(nn.Module):
    def __init__(self, judge: Judge, adapter: JudgeAdapter, target_stats: list[torch.Tensor], spec: MelSpec, normalisation: str = "relative"):
        super().__init__()
        self.judge, self.adapter, self.spec = judge, adapter, spec
        self.normalisation = normalisation
        self.weights = judge.stat_weights()
        self.names = judge.stat_names()
        if len(target_stats) != len(self.weights):
            raise ValueError(f"{len(target_stats)} target stats but judge reports {len(self.weights)} weights")
        for i, t in enumerate(target_stats):
            self.register_buffer(f"target_{i}", t.detach().float().clone(), persistent=True)
        self.n_stats = len(target_stats)
        self.last_terms: dict[str, float] = {}

    def target_state(self) -> dict[str, torch.Tensor]:
        """Only the target statistics (what a checkpoint needs; NOT the judge's weights)."""
        return {f"target_{i}": t.detach().cpu() for i, t in enumerate(self.targets())}

    def targets(self) -> list[torch.Tensor]:
        return [getattr(self, f"target_{i}") for i in range(self.n_stats)]

    def per_term(self, logmel: torch.Tensor) -> list[torch.Tensor]:
        stats = self.judge.texture_stats(self.adapter(MelTensor(logmel, self.spec)))
        return [stat_distance(s, t, self.normalisation) for s, t in zip(stats, self.targets())]

    def forward(self, logmel: torch.Tensor) -> torch.Tensor:
        terms = self.per_term(logmel)
        self.last_terms = {n: float(t.detach().mean()) for n, t in zip(self.names, terms)}
        wsum = sum(self.weights)
        return sum(w * t for w, t in zip(self.weights, terms)) / wsum


class PromptObjective(nn.Module):
    def __init__(self, judge: Judge, adapter: JudgeAdapter, prompt: str, spec: MelSpec):
        super().__init__()
        if not judge.supports_text:
            raise ValueError(f"judge {judge.name!r} has no text tower; prompt matching needs e.g. CLAP (stage 2)")
        self.judge, self.adapter, self.spec = judge, adapter, spec
        with torch.no_grad():
            self.register_buffer("text", nn.functional.normalize(judge.text_embed([prompt]).float(), dim=-1))
        self.last_terms: dict[str, float] = {}

    def target_state(self) -> dict[str, torch.Tensor]:
        return {"text": self.text.detach().cpu()}

    def forward(self, logmel: torch.Tensor) -> torch.Tensor:
        a = nn.functional.normalize(self.judge.embed(self.adapter(MelTensor(logmel, self.spec))).float(), dim=-1)
        cos = (a * self.text).sum(dim=-1)
        self.last_terms = {"cos": float(cos.detach().mean())}
        return 1.0 - cos

"""Spectrogram filmstrips, loss curves, audio export."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from .audio import MelSpec, logmel_to_wave, normalise_peak, save_wav  # noqa: E402


@torch.no_grad()
def rollout_snapshots(model, seed: torch.Tensor, snapshot_steps: list[int]) -> dict[int, torch.Tensor]:
    """Roll `seed` forward, returning {step: state} at each requested step (state on CPU)."""
    steps = sorted(set(snapshot_steps))
    out, x, done = {}, seed, 0
    for s in steps:
        if s > done:
            x = model(x, s - done)
            done = s
        out[s] = x.detach().float().cpu()
    return out


def _imshow_mel(ax, logmel: np.ndarray, spec: MelSpec, vmin: float, vmax: float, title: str):
    t = logmel.shape[-1] / spec.frame_rate
    ax.imshow(logmel, origin="lower", aspect="auto", cmap="magma", vmin=vmin, vmax=vmax, extent=[0, t, 0, logmel.shape[0]])
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("s", fontsize=8)
    ax.tick_params(labelsize=7)


def plot_filmstrip(
    frames: list[tuple[str, torch.Tensor]], spec: MelSpec, path: str | Path, reference: torch.Tensor | None = None
) -> Path:
    """frames: [(title, logmel [F, T])]. Shared colour scale (reference's if given)."""
    panels = ([("reference", reference)] if reference is not None else []) + list(frames)
    arrs = [p[1].detach().float().cpu().numpy() for p in panels]
    base = arrs[0]
    vmax = float(np.percentile(base, 99.5))
    vmin = max(float(np.percentile(base, 0.5)), spec.log_floor)
    fig, axes = plt.subplots(1, len(panels), figsize=(2.4 * len(panels), 2.6), squeeze=False)
    for ax, (title, _), a in zip(axes[0], panels, arrs):
        _imshow_mel(ax, a, spec, vmin, vmax, title)
    axes[0][0].set_ylabel("mel bin", fontsize=8)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def plot_loss_curve(rows: list[dict], path: str | Path, keys: tuple[str, ...] = ("loss", "texture", "overflow")) -> Path:
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for k in keys:
        pts = [(r["step"], r[k]) for r in rows if r.get(k) is not None]
        if pts:
            s, v = zip(*pts)
            ax.plot(s, v, label=k, lw=1)
    ax.set_yscale("log")
    ax.set_xlabel("step")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def plot_state_stats(rows: list[dict], path: str | Path) -> Path:
    """For stability_check: per-step statistics of the state."""
    steps = [r["step"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.2))
    for k in ("visible_mean", "visible_std", "visible_min", "visible_max"):
        axes[0].plot(steps, [r[k] for r in rows], label=k, lw=1)
    axes[0].set_title("visible channel (normalised units)")
    for k in ("hidden_absmax", "hidden_std"):
        axes[1].plot(steps, [r[k] for r in rows], label=k, lw=1)
    axes[1].set_yscale("log")
    axes[1].set_title("hidden channels")
    pts = [(r["step"], r["judge_loss"]) for r in rows if r.get("judge_loss") is not None]
    if pts:
        s, v = zip(*pts)
        axes[2].plot(s, v, marker=".", lw=1)
        axes[2].set_yscale("log")
    axes[2].set_title("training-judge loss")
    for ax in axes:
        ax.set_xlabel("NCA step")
        ax.grid(alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7)
    fig.tight_layout()
    path = Path(path)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def export_wav(logmel: torch.Tensor, spec: MelSpec, path: str | Path, n_iter: int = 64, loops: int = 1) -> Path:
    """Griffin-Lim (listening only). `loops` > 1 tiles the circular grid to hear the seam."""
    lm = logmel.detach().float()
    if lm.dim() == 3:
        lm = lm[0]
    if loops > 1:
        lm = lm.repeat(1, loops)
    wave = normalise_peak(logmel_to_wave(lm, spec, n_iter=n_iter))[0]
    save_wav(path, wave, spec.sample_rate)
    return Path(path)


@torch.no_grad()
def export_vocoded(vocoder, logmel: torch.Tensor, spec: MelSpec, path: str | Path, loops: int = 1) -> Path:
    """The grid through the shared differentiable vocoder (circular synthesis, so the tiled
    loop is seamless). This is what the waveform judges hear."""
    from .judges.base import MelTensor

    lm = logmel.detach().float()
    if lm.dim() == 2:
        lm = lm.unsqueeze(0)
    dev = next(vocoder.parameters()).device if hasattr(vocoder, "parameters") else lm.device
    lm = lm[:1].to(dev).clamp_min(spec.log_floor)
    wave = vocoder.mel_to_wave(MelTensor(lm, spec)).data
    wave = normalise_peak(wave.repeat(1, loops))[0]
    save_wav(path, wave, spec.sample_rate)
    return Path(path)

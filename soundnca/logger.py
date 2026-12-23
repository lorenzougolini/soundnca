"""Metrics logging: metrics.jsonl (source of truth, survives on Drive), TensorBoard, W&B offline."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np


class RunLogger:
    def __init__(self, run_dir: Path, cfg, resume_step: int | None = None):
        self.run_dir = Path(run_dir)
        self.path = self.run_dir / "metrics.jsonl"
        if resume_step is not None and self.path.exists():
            # drop rows written after the checkpoint we resumed from, so the log is exactly
            # what an uninterrupted run would have produced
            rows = [json.loads(l) for l in self.path.read_text().splitlines() if l.strip()]
            rows = [r for r in rows if r["step"] <= resume_step]
            self.path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        self.tb = None
        if cfg.log.tensorboard:
            from torch.utils.tensorboard import SummaryWriter

            self.tb = SummaryWriter(str(self.run_dir / "tb"), purge_step=resume_step)
        self.wandb = None
        if cfg.log.wandb:
            os.environ.setdefault("WANDB_MODE", "offline")
            import wandb

            from .config import config_to_dict

            self.wandb = wandb.init(
                project=cfg.log.wandb_project, name=cfg.log.run_name, dir=str(self.run_dir),
                config=config_to_dict(cfg), resume="allow", id=cfg.log.run_name,
            )

    def scalars(self, step: int, d: dict) -> None:
        row = {"step": step, **{k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in d.items()}}
        with open(self.path, "a") as f:
            f.write(json.dumps(row) + "\n")
        if self.tb:
            for k, v in d.items():
                if isinstance(v, (int, float)) and np.isfinite(v):
                    self.tb.add_scalar(k, v, step)
        if self.wandb:
            self.wandb.log(d, step=step)

    def image(self, step: int, tag: str, path: Path) -> None:
        if self.tb:
            import matplotlib.image as mpimg

            img = mpimg.imread(str(path))[..., :3]
            self.tb.add_image(tag, img, step, dataformats="HWC")

    def audio(self, step: int, tag: str, wave, sr: int) -> None:
        if self.tb:
            self.tb.add_audio(tag, wave.reshape(1, -1).clamp(-1, 1).cpu(), step, sample_rate=sr)

    def text(self, tag: str, s: str) -> None:
        if self.tb:
            self.tb.add_text(tag, s)

    def close(self) -> None:
        if self.tb:
            self.tb.close()
        if self.wandb:
            self.wandb.finish()


def read_metrics(path: Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]

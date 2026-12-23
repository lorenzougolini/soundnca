"""Atomic checkpoints with full RNG state, for exact resume after a dead Colab session.

Layout of RUN/checkpoints/ (NOTES.md §27):
    ckpt_00002000.pt   model, optimiser, scheduler, scaler, RNG, config, target stats  (MBs)
    pool_00002000.pt   the sample pool at that step                                    (~1 GiB)
Model checkpoints are written every `log.ckpt_every` steps; pools only every
`log.pool_every` steps, because a 1 GiB write to a Drive FUSE mount costs 30-100 s.

Write order: the pool file first, then the checkpoint. A checkpoint that claims a pool
(`has_pool`) therefore never points at a missing file, even if the session dies between
the two writes. Pruning keeps the newest `keep` checkpoints, the newest `keep_pools` pools,
AND every checkpoint whose pool is kept, so an exact resume point always survives.
"""

from __future__ import annotations

import os
import random
import re
from pathlib import Path

import numpy as np
import torch

_PAT = re.compile(r"ckpt_(\d{8})\.pt$")
_POOL = re.compile(r"pool_(\d{8})\.pt$")


def rng_state(gen: torch.Generator) -> dict:
    d = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "gen": gen.get_state(),
    }
    if torch.cuda.is_available():
        d["cuda"] = torch.cuda.get_rng_state_all()
    return d


def set_rng_state(d: dict, gen: torch.Generator) -> None:
    random.setstate(d["python"])
    np.random.set_state(d["numpy"])
    torch.set_rng_state(d["torch"])
    gen.set_state(d["gen"])
    if "cuda" in d and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(d["cuda"])


def _atomic_save(obj, path: Path) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)  # atomic on POSIX and on the Drive FUSE mount


def pool_path(directory: str | Path, step: int) -> Path:
    return Path(directory) / f"pool_{step:08d}.pt"


def save_checkpoint(
    directory: str | Path, step: int, state: dict, keep: int, pool: dict | None = None, keep_pools: int = 1
) -> Path:
    """Write ckpt_<step>.pt (and pool_<step>.pt first, if `pool` is given), then prune."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    state = dict(state, has_pool=pool is not None)
    if pool is not None:
        _atomic_save(pool, pool_path(directory, step))
    path = directory / f"ckpt_{step:08d}.pt"
    _atomic_save(state, path)
    prune(directory, keep, keep_pools)
    return path


def prune(directory: Path, keep: int, keep_pools: int) -> None:
    pools = list_pools(directory)
    kept_pools = pools[-keep_pools:] if keep_pools > 0 else []
    for p in pools:
        if p not in kept_pools:
            p.unlink(missing_ok=True)
    pool_steps = {step_of(p) for p in kept_pools}
    cks = list_checkpoints(directory)
    newest = set(cks[-keep:]) if keep > 0 else set(cks)
    for c in cks:
        if c not in newest and step_of(c) not in pool_steps:
            c.unlink(missing_ok=True)


def step_of(path: Path) -> int:
    m = _PAT.search(path.name) or _POOL.search(path.name)
    return int(m.group(1))


def _list(directory: str | Path, pat: re.Pattern) -> list[Path]:
    directory = Path(directory)
    if not directory.exists():
        return []
    return sorted((p for p in directory.iterdir() if pat.search(p.name)), key=step_of)


def list_checkpoints(directory: str | Path) -> list[Path]:
    return _list(directory, _PAT)


def list_pools(directory: str | Path) -> list[Path]:
    return _list(directory, _POOL)


def latest_checkpoint(directory: str | Path, require_pool: bool = False) -> Path | None:
    cks = list_checkpoints(directory)
    if require_pool:
        have = {step_of(p) for p in list_pools(directory)}
        cks = [c for c in cks if step_of(c) in have]
    return cks[-1] if cks else None


def load_checkpoint(path: str | Path, map_location="cpu", with_pool: bool = True) -> dict:
    """Load a checkpoint; if its pool file exists (and with_pool), attach it as state['pool'].

    weights_only=False: our checkpoints contain RNG tuples and the config dict. Only load
    checkpoints you wrote yourself."""
    path = Path(path)
    state = torch.load(path, map_location=map_location, weights_only=False)
    if "pool" in state and state["pool"] is not None:  # stage-1 layout: pool inside the checkpoint
        return state
    pp = pool_path(path.parent, int(state["step"]))
    state["pool"] = torch.load(pp, map_location=map_location, weights_only=False) if with_pool and pp.exists() else None
    return state

"""CLI entrypoint.

    python -m soundnca.train --config configs/ast_rain.yaml                 # train (auto-resume)
    python -m soundnca.train --config configs/ast_rain.yaml --dry-run       # peak memory / speed
    python -m soundnca.train --config configs/clap_rain.yaml --dry-run --dry-run-judges clap panns ast_wave
    python -m soundnca.train --config configs/ast_rain.yaml log.out_dir=/content/drive/MyDrive/soundnca/runs

Positional `key=value` arguments override config fields (YAML syntax for values).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import __version__
from .audio import MelSpec, build_source, reference_crops, reference_loops, resolve_reference, wave_to_logmel
from .checkpoint import latest_checkpoint, load_checkpoint, rng_state, save_checkpoint, set_rng_state
from .config import Config, config_to_dict, dump_config, load_config, upgrade_config_dict
from .judges import Domain, JudgeAdapter, MelConventionError, build_judge
from .losses import PromptObjective, TextureObjective, compute_target_stats, compute_target_stats_audio
from .nca import SamplePool, SoundNCA, train_step

# --------------------------------------------------------------------------------------
# Setup
# --------------------------------------------------------------------------------------


def seed_everything(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device=cuda requested but CUDA is not available (Colab: Runtime > Change runtime type)")
    return torch.device(name)


def environment_info() -> dict:
    import transformers

    d = {
        "soundnca": __version__,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "cuda": torch.version.cuda,
    }
    if torch.cuda.is_available():
        d["gpu"] = torch.cuda.get_device_name(0)
    return d


@dataclass
class Experiment:
    cfg: Config
    device: torch.device
    spec: MelSpec
    ref_file: str
    ref_wave: torch.Tensor  # [N] full reference clip at the grid's sample rate
    ref_logmel: torch.Tensor  # [F, T_full], full reference clip
    ref_crops: torch.Tensor  # [n, F, T] reference grids (crops or circular loop log-mels)
    ref_loops: torch.Tensor | None  # [n, T*hop] loop waveforms when reference_mode resolves to loops
    reference_mode: str  # crops | loops (resolved)
    vocoder: object | None
    model: SoundNCA
    judge: object
    adapter: JudgeAdapter
    objective: torch.nn.Module
    pool: SamplePool
    optimizer: torch.optim.Optimizer
    scheduler: torch.optim.lr_scheduler.LRScheduler
    scaler: torch.amp.GradScaler
    gen: torch.Generator


def build_vocoder_for(cfg: Config, device: torch.device):
    """The ONE shared vocoder (or None). Refuses any grid that is not exactly its convention."""
    if cfg.vocoder.name == "none":
        return None
    from .vocoder import build_vocoder

    voc = build_vocoder(cfg.vocoder.name, cfg.vocoder.params)
    spec = MelSpec.from_config(cfg.mel)
    if voc.mel_spec != spec:
        raise ValueError(f"vocoder {cfg.vocoder.name} needs the grid in its convention; differing fields (grid, vocoder): "
                         f"{spec.diff(voc.mel_spec)}. Include configs/grid/vocos24k.yaml.")
    return voc.to(device) if isinstance(voc, torch.nn.Module) else voc


def resolve_reference_mode(cfg: Config, judge) -> str:
    mode = cfg.data.reference_mode
    if mode == "auto":
        mode = "loops" if judge.wants_loop_reference else "crops"
    if judge.wants_loop_reference and mode == "crops":
        print(f"[data] WARNING: judge {judge.name} tiles or treats its input as circular, but data.reference_mode=crops: "
              "the target statistics contain splices the NCA cannot produce (NOTES.md §14, §21)", flush=True)
    return mode


def reference_grids(cfg: Config, judge, spec: MelSpec, wave: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, str]:
    """(grids [n, F, T], loops [n, T*hop] or None, resolved mode) for a reference waveform."""
    t = cfg.nca.grid_frames
    mode = resolve_reference_mode(cfg, judge)
    if mode == "loops":
        loops, grids = reference_loops(wave, spec, t, cfg.data.n_ref_crops, cfg.data.loop_crossfade_s, cfg.data.ref_silence_db)
        return grids, loops, mode
    grids = reference_crops(wave_to_logmel(wave, spec)[0], t, cfg.data.n_ref_crops, spec, cfg.data.ref_silence_db)
    return grids, None, mode


def build_objective(cfg: Config, judge, adapter, spec: MelSpec, wave: torch.Tensor, say=print):
    """Reference grids + target statistics (or prompt) -> objective. Shared by training,
    evaluation and the diagnostics, so every score is computed exactly as in training."""
    crops, loops, mode = reference_grids(cfg, judge, spec, wave)
    if cfg.loss.kind == "texture":
        if judge.domain == Domain.WAVE and cfg.judge.reference_path == "audio":
            if loops is None:
                raise ValueError("judge.reference_path=audio needs reference loops (data.reference_mode: auto or loops)")
            targets = compute_target_stats_audio(judge, adapter, loops, spec.sample_rate)
            say("[judge] target statistics from the ORIGINAL reference audio (vocoder bypassed)")
        else:
            targets = compute_target_stats(judge, adapter, crops, spec)
        objective = TextureObjective(judge, adapter, targets, spec, cfg.loss.gram_normalisation)
    else:
        if not cfg.loss.prompt:
            raise ValueError("loss.kind=prompt needs loss.prompt")
        objective = PromptObjective(judge, adapter, cfg.loss.prompt, spec)
    return objective, crops, loops, mode


def build_experiment(cfg: Config, device: torch.device | None = None, verbose: bool = True, vocoder=None) -> Experiment:
    say = (lambda *a, **k: print(*a, **k, flush=True)) if verbose else (lambda *a, **k: None)
    device = device or resolve_device(cfg.device)
    seed_everything(cfg.seed, cfg.deterministic)
    gen = torch.Generator().manual_seed(cfg.seed + 1)  # host-side choices: pool idx, rollout len, damage
    spec = MelSpec.from_config(cfg.mel)
    t = cfg.nca.grid_frames
    say(f"[grid] {spec.describe()} | {t} frames = {t / spec.frame_rate:.2f} s")
    vocoder = vocoder if vocoder is not None else build_vocoder_for(cfg, device)
    if vocoder is not None:
        say(f"[vocoder] {cfg.vocoder.name}: shared by every waveform judge (common-mode artefacts)")

    judge = build_judge(cfg.judge.name, cfg.judge.params, spec, n_frames=t,
                        norm=(cfg.nca.visible_offset, cfg.nca.visible_scale)).to(device).freeze()
    adapter = JudgeAdapter(spec, judge, allow_mel_remap=cfg.judge.allow_mel_remap, vocoder=vocoder).to(device)
    say(f"[judge] {judge.name} ({judge.domain.value}): adapter mode={adapter.mode}")

    source = build_source(cfg.data)
    ref_file = resolve_reference(cfg.data, source)
    wave = source.load(ref_file, spec.sample_rate).to(device)
    ref_logmel = wave_to_logmel(wave, spec)[0]
    objective, crops, loops, mode = build_objective(cfg, judge, adapter, spec, wave, say=say)
    say(f"[data] reference {ref_file} ({source.category_of(ref_file)}): {ref_logmel.shape[-1]} frames, "
        f"{len(crops)} {mode}" + (f" (crossfade {cfg.data.loop_crossfade_s:g} s)" if mode == "loops" else ""))
    objective = objective.to(device)

    # Re-seed here: building judges/vocoders may consume the global RNG (HF initialises
    # weights before loading them), and the NCA's initial weights and pool must be the SAME
    # for a given seed under every judge -- the cross-judge audit compares like with like.
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    model = SoundNCA(cfg.nca, spec.n_mels).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    say(f"[nca] {model.channels} channels, {n_params:,} params, perception={cfg.nca.perception}, freq_mode={cfg.nca.freq_mode}")

    # pool seeds generated in chunks (a 1024-sample fp32 pool would be >2 GB transiently)
    pool_states = torch.empty(
        (cfg.pool.size, model.channels, spec.n_mels, t),
        dtype={"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}[cfg.pool.store_dtype],
        device=device,
    )
    for i in range(0, cfg.pool.size, 64):
        n = min(64, cfg.pool.size - i)
        pool_states[i : i + n] = model.seed(n, t, device).to(pool_states.dtype)
    pool = SamplePool(pool_states, cfg.pool.store_dtype)
    say(f"[pool] {cfg.pool.size} x {tuple(pool_states.shape[1:])} {cfg.pool.store_dtype} = {pool.nbytes / 2**30:.2f} GiB")

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.train.lr, betas=tuple(cfg.train.adam_betas))
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=cfg.train.lr_milestones, gamma=cfg.train.lr_gamma)
    use_scaler = cfg.train.amp and device.type == "cuda" and cfg.train.amp_dtype == "float16"
    scaler = torch.amp.GradScaler(device.type, enabled=use_scaler)
    return Experiment(cfg, device, spec, ref_file, wave, ref_logmel, crops, loops, mode, vocoder,
                      model, judge, adapter, objective, pool, optimizer, scheduler, scaler, gen)


def run_dir_of(cfg: Config) -> Path:
    return Path(cfg.log.out_dir) / cfg.log.run_name


# --------------------------------------------------------------------------------------
# Checkpoint state
# --------------------------------------------------------------------------------------

_RESUME_IGNORED = {("log", "out_dir"), ("data", "root"), ("data", "download")}


def _config_diff(a: dict, b: dict, prefix=()) -> list[str]:
    out = []
    for k in sorted(set(a) | set(b)):
        key = prefix + (k,)
        if key in _RESUME_IGNORED:
            continue
        va, vb = a.get(k), b.get(k)
        if isinstance(va, dict) and isinstance(vb, dict) and k != "params":
            out += _config_diff(va, vb, key)
        elif va != vb:
            out.append(f"{'.'.join(key)}: checkpoint={va!r} now={vb!r}")
    return out


def make_state(exp: Experiment, step: int) -> dict:
    """Everything except the pool (saved separately, on its own cadence). Only the TARGET
    statistics of the objective are stored, never the frozen judge/vocoder weights (stage 1
    stored the whole judge here: +350 MB per AST checkpoint)."""
    return {
        "step": step,
        "config": config_to_dict(exp.cfg),
        "env": environment_info(),
        "ref_file": exp.ref_file,
        "model": exp.model.state_dict(),
        "objective": exp.objective.target_state(),
        "optimizer": exp.optimizer.state_dict(),
        "scheduler": exp.scheduler.state_dict(),
        "scaler": exp.scaler.state_dict(),
        "rng": rng_state(exp.gen),
    }


def _targets_of(objective_state: dict) -> dict:
    return {k: v for k, v in objective_state.items() if k.startswith("target_") or k == "text"}


def restore_state(exp: Experiment, state: dict, force_config: bool = False) -> int:
    """Returns the step. Exact iff the checkpoint has its pool; otherwise says so loudly."""
    diff = _config_diff(upgrade_config_dict(state["config"]), config_to_dict(exp.cfg))
    if diff and not force_config:
        raise RuntimeError("config changed since checkpoint (pass --force-config to resume anyway):\n  " + "\n  ".join(diff))
    if state["ref_file"] != exp.ref_file:
        raise RuntimeError(f"reference changed: checkpoint {state['ref_file']} vs now {exp.ref_file}")
    # the target statistics were recomputed from the data; they must equal the saved ones,
    # otherwise the data, the mel front end or the judge changed under us
    saved = _targets_of(state["objective"])
    now_state = exp.objective.target_state()
    for k, v in saved.items():
        if not torch.allclose(now_state[k], v.cpu(), rtol=1e-3, atol=1e-5):
            raise RuntimeError(f"target statistic {k} differs from checkpoint: data/judge/front-end changed?")
    exp.model.load_state_dict(state["model"])
    exp.objective.load_state_dict(saved, strict=False)  # targets only; judge weights come from the hub
    exp.optimizer.load_state_dict(state["optimizer"])
    exp.scheduler.load_state_dict(state["scheduler"])
    exp.scaler.load_state_dict(state["scaler"])
    if state.get("pool") is None:
        bar = "!" * 88
        print(f"{bar}\n[resume] WARNING: no pool saved at step {state['step']} (log.pool_every="
              f"{exp.cfg.log.pool_every}). Resume is NOT EXACT: the pool is RE-SEEDED, so the next "
              f"~pool.size/batch_size steps re-grow textures from scratch.\n"
              f"         For an exact resume use log.resume_prefer_exact=true (resumes from the newest step\n"
              f"         that has a pool) or pass --resume RUN/checkpoints/ckpt_<pool step>.pt\n{bar}", flush=True)
    else:
        exp.pool.load_state_dict(state["pool"])
    set_rng_state(state["rng"], exp.gen)
    return int(state["step"])


# --------------------------------------------------------------------------------------
# Previews / exports
# --------------------------------------------------------------------------------------


def export_demo(exp: Experiment, out_dir: Path, rows: list[dict] | None, tag: str = "") -> dict[str, Path]:
    from .viz import export_wav, plot_filmstrip, plot_loss_curve, rollout_snapshots

    out_dir.mkdir(parents=True, exist_ok=True)
    cfg, model, spec = exp.cfg, exp.model, exp.spec
    was_training = model.training
    model.eval()
    # fixed generator: every preview of a run starts from the SAME seed state, so filmstrips at
    # different training steps are directly comparable (and the global RNG is untouched,
    # which keeps resume exact)
    g = torch.Generator(device=exp.device).manual_seed(cfg.seed + 12345)
    seed = model.seed(1, cfg.nca.grid_frames, exp.device, generator=g)
    steps = sorted(set(cfg.log.export_steps) | {cfg.log.export_rollout})
    snaps = rollout_snapshots(model, seed, steps)
    frames = [(f"step {s}", model.to_logmel(snaps[s])[0]) for s in steps]
    paths = {}
    paths["filmstrip"] = plot_filmstrip(frames, spec, out_dir / f"filmstrip{tag}.png", reference=exp.ref_crops[0])
    final = frames[-1][1]
    paths["wav"] = export_wav(final, spec, out_dir / f"texture{tag}.wav", cfg.log.griffin_lim_iters, loops=3)
    # The reference through the SAME mel -> Griffin-Lim path: compare against this, not the
    # original recording, so that phase artefacts are not mistaken for NCA failures.
    paths["ref_wav"] = export_wav(exp.ref_logmel, spec, out_dir / "reference_griffinlim.wav", cfg.log.griffin_lim_iters)
    if exp.vocoder is not None:
        # what the waveform judges actually hear: the grid through the shared vocoder
        from .viz import export_vocoded

        paths["wav_vocoder"] = export_vocoded(exp.vocoder, final, spec, out_dir / f"texture_vocos{tag}.wav", loops=3)
        paths["ref_wav_vocoder"] = export_vocoded(exp.vocoder, exp.ref_crops[0], spec, out_dir / "reference_vocos.wav", loops=3)
    if rows:
        paths["loss_curve"] = plot_loss_curve(rows, out_dir / "loss_curve.png")
    model.train(was_training)
    return paths


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------


def train(cfg: Config, resume: str = "auto", force_config: bool = False, max_steps: int | None = None, verbose: bool = True) -> Path:
    from .logger import RunLogger, read_metrics

    exp = build_experiment(cfg, verbose=verbose)
    run_dir = run_dir_of(cfg)
    ckpt_dir = run_dir / "checkpoints"
    run_dir.mkdir(parents=True, exist_ok=True)

    start = 0
    ck = None
    if resume == "auto":
        ck = latest_checkpoint(ckpt_dir, require_pool=cfg.log.resume_prefer_exact) or latest_checkpoint(ckpt_dir)
    elif resume == "never":
        if latest_checkpoint(ckpt_dir) is not None:
            raise RuntimeError(f"{ckpt_dir} already has checkpoints; use a new log.run_name or --resume auto")
    else:
        ck = Path(resume)
    if ck is not None:
        # load to CPU: mapping straight to GPU would briefly hold two copies of the pool
        start = restore_state(exp, load_checkpoint(ck, map_location="cpu"), force_config=force_config)
        print(f"[resume] from {ck} at step {start}")
    dump_config(cfg, run_dir / "config.yaml")
    (run_dir / "env.json").write_text(json.dumps(environment_info(), indent=2))

    log = RunLogger(run_dir, cfg, resume_step=start if ck is not None else None)
    if ck is None:
        log.text("config", "```\n" + json.dumps(config_to_dict(cfg), indent=1) + "\n```")
        print(f"[seed] {cfg.seed}")
    end = cfg.train.steps if max_steps is None else min(cfg.train.steps, max_steps)
    exp.model.train()
    t_last = time.time()
    if exp.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    step = start
    for step in range(start, end):
        r = train_step(exp.model, exp.pool, exp.objective, exp.optimizer, exp.scaler, cfg, step, exp.gen)
        exp.scheduler.step()
        done = step + 1
        if done % cfg.log.log_every == 0 or done == end:
            dt = (time.time() - t_last) / cfg.log.log_every
            t_last = time.time()
            m = {
                "loss": r.loss, "texture": r.texture, "overflow": r.overflow, "grad_norm": r.grad_norm,
                "rollout": r.n_steps, "lr": exp.scheduler.get_last_lr()[0], "pool_loss_mean": r.pool_loss_mean,
                "amp_skipped": int(r.skipped), "nonfinite": r.n_nonfinite, "sec_per_step": dt,
            }
            m.update({f"term/{k}": v for k, v in getattr(exp.objective, "last_terms", {}).items()})
            if exp.device.type == "cuda":
                m["peak_mem_gib"] = torch.cuda.max_memory_allocated() / 2**30
            log.scalars(done, m)
            if verbose:
                print(f"step {done:6d} | loss {r.loss:.4g} tex {r.texture:.4g} ovf {r.overflow:.3g} | "
                      f"T={r.n_steps} | {dt:.2f}s/step" + (f" | {m['peak_mem_gib']:.1f} GiB" if 'peak_mem_gib' in m else ""),
                      flush=True)
        if done % cfg.log.ckpt_every == 0 or done == end:
            # a pool also at the end of THIS invocation (e.g. --max-steps at the end of a Colab
            # session), so the planned stopping point is always an exact resume point
            with_pool = cfg.log.pool_every > 0 and (done % cfg.log.pool_every == 0 or done == end)
            t0 = time.time()
            save_checkpoint(ckpt_dir, done, make_state(exp, done), cfg.log.keep_ckpts,
                            pool=exp.pool.state_dict() if with_pool else None, keep_pools=cfg.log.keep_pools)
            log.scalars(done, {"ckpt_seconds": time.time() - t0, "ckpt_with_pool": int(with_pool)})
        if cfg.log.preview_every and done % cfg.log.preview_every == 0 and done != end:
            paths = export_demo(exp, run_dir / "previews", None, tag=f"_{done:06d}")
            log.image(done, "filmstrip", paths["filmstrip"])
    paths = export_demo(exp, run_dir / "export", read_metrics(run_dir / "metrics.jsonl"))
    log.image(end, "filmstrip_final", paths["filmstrip"])
    log.close()
    if verbose:
        print("[export] " + ", ".join(f"{k}: {v}" for k, v in paths.items()))
    return run_dir


# --------------------------------------------------------------------------------------
# Dry run
# --------------------------------------------------------------------------------------


def _measure(cfg: Config, device: torch.device, n_steps: int, vocoder=None, label: str = "") -> dict:
    """Build an experiment for `cfg` and time `n_steps` training steps (worst-case rollout)."""
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    exp = build_experiment(cfg, device, verbose=not label, vocoder=vocoder)
    static = torch.cuda.memory_allocated() / 2**30 if device.type == "cuda" else float("nan")
    rep: dict = {"judge": cfg.judge.name, "static_gib": static, "pool_gib": exp.pool.nbytes / 2**30}
    times = []
    try:
        for i in range(n_steps):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            r = train_step(exp.model, exp.pool, exp.objective, exp.optimizer, exp.scaler, cfg, i, exp.gen)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append(time.time() - t0)
            print(f"[dry-run]{' ' + label if label else ''} step {i}: loss {r.loss:.4g}, {times[-1]:.2f}s", flush=True)
    except torch.OutOfMemoryError as e:
        rep["oom"] = True
        rep["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
        print(f"[dry-run] {cfg.judge.name}: OUT OF MEMORY: {str(e).splitlines()[0]}")
        del exp
        return rep
    rep["oom"] = False
    if device.type == "cuda":
        rep["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
        rep["reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
    rep["sec_per_step_worst"] = float(np.mean(times[1:])) if len(times) > 1 else times[0]
    rep["vocoder"] = exp.vocoder
    del exp
    return rep


def dry_run(cfg: Config, n_steps: int = 3, judges: list[str] | None = None) -> dict:
    """Run a few steps at the WORST-CASE rollout length (rollout_max, damage on) and report
    peak memory and speed. Nothing is written to disk.

    judges: also measure the full path (NCA rollout, checkpointed + shared vocoder + judge)
    for each of these judges on the same grid, e.g. ["clap", "panns", "ast_wave", "melgram"],
    using each judge's params from configs/judges/<name>.yaml if it differs from cfg.judge.
    """
    cfg = copy.deepcopy(cfg)
    orig_min = cfg.train.rollout_min
    cfg.train.rollout_min = cfg.train.rollout_max
    cfg.pool.damage_start_step = 0
    device = resolve_device(cfg.device)
    report: dict = {"device": str(device), "batch": cfg.pool.batch_size, "rollout": cfg.train.rollout_max,
                    "grad_ckpt_every": cfg.train.grad_ckpt_every, "grid": MelSpec.from_config(cfg.mel).describe(),
                    "grid_frames": cfg.nca.grid_frames, "vocoder": cfg.vocoder.name}
    if device.type == "cuda":
        report["total_gib"] = torch.cuda.get_device_properties(0).total_memory / 2**30
    mean_roll = (cfg.train.rollout_max + orig_min) / 2
    rows = {}
    main = _measure(cfg, device, n_steps)
    vocoder = main.pop("vocoder", None)
    rows[cfg.judge.name] = main
    for j in judges or []:
        if j == cfg.judge.name:
            continue
        cj = copy.deepcopy(cfg)
        cj.judge.name, cj.judge.params = j, _judge_defaults(j)
        try:
            rows[j] = _measure(cj, device, n_steps, vocoder=vocoder, label=j)
            rows[j].pop("vocoder", None)
        except (ValueError, MelConventionError) as e:  # e.g. a mel-direct judge on the vocos grid
            rows[j] = {"error": str(e).splitlines()[0]}
    for r in rows.values():
        if not r.get("oom") and "error" not in r:
            # cost is ~linear in rollout length; training samples uniformly from [min, max]
            r["projected_hours"] = r["sec_per_step_worst"] * cfg.train.steps / 3600 * (mean_roll / cfg.train.rollout_max)
    report["per_judge"] = rows
    report["oom"] = any(r.get("oom") for r in rows.values())
    print("[dry-run] " + json.dumps(report, indent=1, default=str))
    if len(rows) > 1 or judges:
        print("\n[dry-run] judge        peak GiB   s/step(worst)   projected h")
        for name, r in rows.items():
            if "error" in r:
                print(f"[dry-run] {name:12s} not applicable on this grid: {r['error'][:90]}")
            elif r.get("oom"):
                print(f"[dry-run] {name:12s} OOM ({r.get('peak_gib', float('nan')):.1f} GiB at failure)")
            else:
                print(f"[dry-run] {name:12s} {r.get('peak_gib', float('nan')):8.2f}   {r['sec_per_step_worst']:13.2f}   "
                      f"{r['projected_hours']:11.1f}")
    # flat keys of the training judge, for scripts that read the old format
    report.update({k: v for k, v in main.items() if k in ("peak_gib", "reserved_gib", "static_gib", "pool_gib",
                                                            "sec_per_step_worst", "projected_hours")})
    return report


def _judge_defaults(name: str) -> dict:
    """Per-judge params from configs/judges/<name>.yaml (shipped with the repo), else {}."""
    import yaml

    path = Path(__file__).resolve().parents[1] / "configs" / "judges" / f"{name}.yaml"
    if not path.exists():
        return {}
    return (yaml.safe_load(path.read_text()) or {}).get("judge", {}).get("params", {})


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train a sound-texture NCA")
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*", help="key.sub=value overrides")
    ap.add_argument("--dry-run", action="store_true", help="report peak memory/speed for this config and exit")
    ap.add_argument("--dry-run-steps", type=int, default=3)
    ap.add_argument("--dry-run-judges", nargs="*", default=None,
                    help="with --dry-run: also measure NCA + vocoder + each of these judges (e.g. clap panns ast_wave)")
    ap.add_argument("--resume", default="auto", help="auto (default) | never | path/to/ckpt.pt")
    ap.add_argument("--force-config", action="store_true", help="resume even if the config changed")
    ap.add_argument("--max-steps", type=int, default=None, help="stop early (e.g. to fit a session)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    if args.dry_run:
        rep = dry_run(cfg, args.dry_run_steps, judges=args.dry_run_judges)
        return 1 if rep.get("oom") else 0
    train(cfg, resume=args.resume, force_config=args.force_config, max_steps=args.max_steps)
    return 0


if __name__ == "__main__":
    sys.exit(main())


"""Config system: typed dataclasses <- YAML files (with `_base_` inheritance) <- CLI overrides.

Design goals
------------
* Every number the training loop uses lives here. The loop itself contains no literals
  other than structural ones (0, 1, axis indices).
* Unknown keys are an error, not a warning: a typo in a YAML file must not silently fall
  back to a default (that is how you lose a week to "why did the ablation do nothing").
* The fully-resolved config is written next to every run and inside every checkpoint.
"""

from __future__ import annotations

import copy
import dataclasses
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# --------------------------------------------------------------------------------------
# Sections
# --------------------------------------------------------------------------------------


@dataclass
class MelConfig:
    """Mel front-end convention of the NCA grid. Mirrors `audio.MelSpec` field-for-field.

    Two conventions are supported, spelled out in configs/grid/{kaldi16k,vocos24k}.yaml:
      kaldi16k (these defaults): AST's Kaldi fbank front end; the AST mel-direct judge
                needs no conversion (stage 1).
      vocos24k: the Vocos vocoder's front end; every waveform judge is reached through
                Vocos with no conversion (stage 2). See NOTES.md §1, §9.
    """

    sample_rate: int = 16000
    n_fft: int = 512
    win_length: int = 400
    hop_length: int = 160
    n_mels: int = 128
    f_min: float = 20.0
    f_max: float | None = None  # None -> Nyquist
    mel_scale: str = "kaldi"  # kaldi | htk | slaney
    window: str = "hann_symmetric"  # hann_symmetric | hann_periodic | povey
    preemphasis: float = 0.97
    remove_dc: bool = True
    center: bool = False
    log: str = "ln"  # ln (natural log of power) | db (10*log10 of power)
    floor: float = 1.1920928955078125e-07  # float32 eps, as Kaldi / HF ASTFeatureExtractor
    power: float = 2.0  # |X|^power before the filterbank: 2 = power (Kaldi), 1 = magnitude (Vocos)


@dataclass
class VocoderConfig:
    """mel -> waveform bridge for waveform-domain judges (stage 2).

    none : no differentiable vocoder (kaldi16k grid; mel-domain judges only)
    vocos: `charactr/vocos-mel-24khz`, shared by every waveform judge; requires the
           vocos24k grid exactly (NOTES.md §9)."""

    name: str = "none"  # none | vocos
    params: dict[str, Any] = field(default_factory=dict)  # e.g. circular_pad, cache_dir


@dataclass
class DataConfig:
    dataset: str = "esc50"  # esc50 | fsd50k (hook, not implemented) | synthetic (tests/offline)
    root: str = "./data"
    download: bool = True
    esc50_url: str = "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip"
    # Which classes count as "textures" -- set in configs/data/esc50_textures.yaml.
    texture_classes: list[str] = field(default_factory=list)
    # Reference selection: either an explicit file name, or (category, index-within-category).
    ref_file: str | None = None
    ref_category: str = "rain"
    ref_index: int = 0
    # Reference statistics are averaged over this many crops of `nca.grid_frames` frames.
    n_ref_crops: int = 16
    # Crops whose mean frame energy is this many dB below the clip's loudest crop are dropped
    # (ESC-50 zero-pads short recordings to 5 s; silent tails would bias the target stats).
    ref_silence_db: float = 30.0
    # crops: ordinary grid-length slices of the reference log-mel.
    # loops: crossfaded loops analysed circularly -- the same geometry as the NCA's grid,
    #        so tiling or circular statistics see no splice (NOTES.md §14, §21).
    # auto : loops iff the judge asks for them (Judge.wants_loop_reference).
    reference_mode: str = "auto"  # auto | crops | loops
    loop_crossfade_s: float = 0.25
    # Synthetic source (tests / offline smoke runs only).
    synthetic_seconds: float = 3.0


@dataclass
class NCAConfig:
    visible_channels: int = 1  # stage 1 supports exactly one visible (log-mel) channel
    hidden_channels: int = 15  # K hidden channels; total state channels = 1 + K
    update_hidden: int = 128  # width of the 1x1-conv MLP
    perception: str = "growing"  # growing (3x3 Sobel/Laplacian) | anisotropic
    perception_time_width: int = 7  # time-kernel width for the anisotropic bank (odd)
    fire_rate: float = 0.5  # probability a cell applies its update on a given step
    pad_time: str = "circular"  # circular | replicate | zeros
    pad_freq: str = "replicate"  # replicate | circular | zeros
    # Frequency information (NOTES.md §5):
    #   none : nothing; the rule is frequency-equivariant (up to the frequency boundaries)
    #   seed : the ramp is WRITTEN into the first `freq_pos_channels` hidden channels at seed
    #          time only. They are ordinary mutable state; the rule stays position-blind.
    #   fixed: the ramp is concatenated to the perception vector at every step (stage 1).
    freq_mode: str = "seed"
    freq_pos_channels: int = 1  # ramp (+ sin/cos features beyond 1); used by seed and fixed
    seed_mode: str = "noise"  # noise | noise_hidden | zeros
    seed_noise_std: float = 0.1
    seed_visible_value: float = 0.0  # used by noise_hidden / zeros (normalised units)
    state_clip: float | None = None  # hard clamp of the state after each step (None = off)
    grid_frames: int = 256  # T: time frames on the grid (256 frames @10 ms = 2.56 s)
    # Visible channel <-> log-mel: logmel = visible * visible_scale + visible_offset.
    # Defaults are AST's AudioSet normalisation (mean, 2*std) so visible ~ [-1.3, 1.5].
    visible_offset: float = -4.2677393
    visible_scale: float = 9.1379948


@dataclass
class PoolConfig:
    size: int = 1024
    batch_size: int = 8
    replace_worst: int = 1  # highest-loss samples replaced by fresh seeds each step
    store_dtype: str = "float16"
    damage_n: int = 2  # lowest-loss samples of the batch to damage (0 disables)
    damage_start_step: int = 1000  # no damage until the texture has formed
    damage_time_max_frac: float = 0.3  # max width of a time mask, as fraction of T
    damage_freq_max_frac: float = 0.3  # max height of a freq-band mask, as fraction of F
    damage_kinds: list[str] = field(default_factory=lambda: ["time", "freq"])
    # What a damaged region is filled with (NOTES.md §11):
    #   seed : a fresh seed state (the NCA's initial condition)
    #   floor: visible = log-mel floor (true digital silence), hidden = 0
    #   floor_keep_ramp: as floor, but the freq_mode=seed ramp channel(s) keep their values
    #   zeros: all channels 0 -- in normalised visible units that is a MID-LOUD level, i.e.
    #          "overwritten by a loud block", not "erased" (stage-1 default; ablation only)
    damage_fill: str = "seed"


@dataclass
class TrainConfig:
    steps: int = 8000
    lr: float = 2e-3
    lr_milestones: list[int] = field(default_factory=lambda: [2000])
    lr_gamma: float = 0.1
    adam_betas: list[float] = field(default_factory=lambda: [0.9, 0.999])
    rollout_min: int = 32
    rollout_max: int = 64
    grad_ckpt_every: int = 8  # NCA steps per checkpoint segment; 0 disables checkpointing
    grad_norm: str = "per_param"  # per_param (Growing NCA) | clip | none
    grad_clip: float = 1.0  # only for grad_norm == clip
    grad_norm_eps: float = 1e-8
    amp: bool = True  # only effective on CUDA
    amp_dtype: str = "float16"  # float16 (T4/P100) | bfloat16 (A100+)


@dataclass
class JudgeConfig:
    name: str = "melgram"  # melgram | mcdermott | ast (kaldi16k) | ast_wave | clap | panns (vocos24k)
    params: dict[str, Any] = field(default_factory=dict)
    # Waveform judges only. Where the reference's statistics come from:
    #   grid : reference loop -> grid log-mel -> Vocos -> judge, i.e. EXACTLY the generator's
    #          path; vocoder artefacts are common to target and output and cancel (default)
    #   audio: the original reference loop (band-limited to the grid's rate) -> judge; the
    #          loss then also asks the NCA to undo the vocoder's artefacts (NOTES.md §9)
    reference_path: str = "grid"
    # If the judge's mel convention differs from the grid's, convert through the linear
    # power spectrum instead of failing. Off by default: see NOTES.md §2.
    allow_mel_remap: bool = False


@dataclass
class LossConfig:
    kind: str = "texture"  # texture | prompt (stage 2)
    prompt: str | None = None
    gram_normalisation: str = "relative"  # relative | none
    overflow_weight: float = 1.0
    overflow_bound: float = 2.0  # |state| above this is penalised (normalised units)
    # Hard divergence guard: a pool sample whose |state| exceeds this anywhere is treated as
    # diverged (like NaN): re-seeded, kept out of the judge and the loss. Must stay below the
    # judges' plausibility range: 20 * visible_scale + visible_offset ~= 178 < 200 (ln).
    reseed_bound: float = 20.0


@dataclass
class LogConfig:
    out_dir: str = "./runs"
    run_name: str = "default"
    tensorboard: bool = True
    wandb: bool = False
    wandb_project: str = "soundnca"
    log_every: int = 10
    preview_every: int = 500  # filmstrip + audio to TensorBoard
    # Checkpoint cadence (NOTES.md §27). Model/optimiser/RNG checkpoints are small (MBs) and
    # frequent; the pool (~0.8-1 GiB) is written only every `pool_every` steps, because a
    # 1 GiB write to a Drive FUSE mount takes 30-100 s. Resume is exact from a step that has
    # a pool; from any other step the pool is re-seeded and the run says so loudly.
    ckpt_every: int = 250
    keep_ckpts: int = 2
    pool_every: int = 2000  # 0 = never save the pool (resume always approximate)
    keep_pools: int = 1
    resume_prefer_exact: bool = False  # true: resume from the newest checkpoint WITH a pool
    griffin_lim_iters: int = 64
    export_steps: list[int] = field(default_factory=lambda: [0, 8, 16, 32, 64, 128, 256])
    export_rollout: int = 512  # steps rolled out from a fresh seed for the exported WAV


CONFIG_VERSION = 2


@dataclass
class Config:
    config_version: int = CONFIG_VERSION  # stage 1 = 1 (implicit); see upgrade_config_dict
    seed: int = 0
    device: str = "auto"  # auto | cuda | cpu
    deterministic: bool = False  # torch.use_deterministic_algorithms(warn_only=True)
    mel: MelConfig = field(default_factory=MelConfig)
    vocoder: VocoderConfig = field(default_factory=VocoderConfig)
    data: DataConfig = field(default_factory=DataConfig)
    nca: NCAConfig = field(default_factory=NCAConfig)
    pool: PoolConfig = field(default_factory=PoolConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    judge: JudgeConfig = field(default_factory=JudgeConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    log: LogConfig = field(default_factory=LogConfig)


# --------------------------------------------------------------------------------------
# Loading / merging
# --------------------------------------------------------------------------------------


class ConfigError(ValueError):
    pass


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k != "params":
            out[k] = _deep_merge(out[k], v)
        elif isinstance(v, dict) and isinstance(out.get(k), dict) and k == "params":
            # judge.params is free-form but still merged, so experiments can override one key
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load_yaml_tree(path: Path, _seen: tuple[Path, ...] = ()) -> dict:
    path = path.resolve()
    if path in _seen:
        raise ConfigError(f"circular _base_ include: {' -> '.join(map(str, _seen + (path,)))}")
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    bases = raw.pop("_base_", [])
    if isinstance(bases, str):
        bases = [bases]
    merged: dict = {}
    for b in bases:
        merged = _deep_merge(merged, _load_yaml_tree(path.parent / b, _seen + (path,)))
    return _deep_merge(merged, raw)


def _coerce(value: Any, tp: Any, where: str) -> Any:
    """Light type checking/coercion for YAML scalars (ints given for floats, etc.)."""
    origin = typing.get_origin(tp)
    if tp is Any:
        return value
    if origin in (typing.Union, types.UnionType):
        args = typing.get_args(tp)
        if value is None and type(None) in args:
            return None
        errors = []
        for a in args:
            if a is type(None):
                continue
            try:
                return _coerce(value, a, where)
            except ConfigError as e:
                errors.append(str(e))
        raise ConfigError(f"{where}: {value!r} matches none of {args}")
    if origin is list:
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"{where}: expected a list, got {value!r}")
        (inner,) = typing.get_args(tp) or (Any,)
        return [_coerce(v, inner, f"{where}[{i}]") for i, v in enumerate(value)]
    if origin is dict:
        if not isinstance(value, dict):
            raise ConfigError(f"{where}: expected a mapping, got {value!r}")
        return dict(value)
    if tp is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{where}: expected float, got {value!r}")
        return float(value)
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{where}: expected int, got {value!r}")
        return value
    if tp is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{where}: expected bool, got {value!r}")
        return value
    if tp is str:
        if not isinstance(value, str):
            raise ConfigError(f"{where}: expected str, got {value!r}")
        return value
    return value


def _build(cls: type, data: dict, where: str):
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise ConfigError(f"unknown key(s) in '{where or 'root'}': {sorted(unknown)}; valid: {sorted(names)}")
    kwargs = {}
    for f in dataclasses.fields(cls):
        if f.name not in data:
            continue
        tp = hints[f.name]
        sub = f"{where}.{f.name}" if where else f.name
        if dataclasses.is_dataclass(tp):
            if not isinstance(data[f.name], dict):
                raise ConfigError(f"{sub}: expected a mapping")
            kwargs[f.name] = _build(tp, data[f.name], sub)
        else:
            kwargs[f.name] = _coerce(data[f.name], tp, sub)
    return cls(**kwargs)


def _parse_override(s: str) -> tuple[list[str], Any]:
    if "=" not in s:
        raise ConfigError(f"override must look like key.sub=value, got {s!r}")
    key, val = s.split("=", 1)
    try:
        parsed = yaml.safe_load(val)
    except yaml.YAMLError:
        parsed = val
    return key.strip().split("."), parsed


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    tree: dict = {}
    if path is not None:
        tree = _load_yaml_tree(Path(path))
    for o in overrides or []:
        keys, val = _parse_override(o)
        node = tree
        for k in keys[:-1]:
            node = node.setdefault(k, {})
        node[keys[-1]] = val
    cfg = _build(Config, tree, "")
    validate(cfg)
    return cfg


def config_to_dict(cfg: Config) -> dict:
    return dataclasses.asdict(cfg)


def upgrade_config_dict(d: dict) -> dict:
    """Bring a stored config (e.g. from a stage-1 checkpoint) to the current schema, keeping
    its MEANING: every default that changed in stage 2 is pinned to its stage-1 value, so a
    stage-1 checkpoint evaluates exactly as it was trained (MIGRATION.md)."""
    d = copy.deepcopy(d)
    v = d.get("config_version", 1)
    if v == 1:
        n = d.setdefault("nca", {})
        n.setdefault("freq_mode", "fixed" if n.get("freq_pos_channels", 1) > 0 else "none")
        if n.get("freq_pos_channels", 1) == 0:
            n["freq_pos_channels"] = 1  # unused under freq_mode=none
        d.setdefault("pool", {}).setdefault("damage_fill", "zeros")
        d.setdefault("mel", {}).setdefault("power", 2.0)
        d.setdefault("data", {}).setdefault("reference_mode", "crops")
        j = d.setdefault("judge", {})
        if j.get("name") == "ast":
            j.setdefault("params", {}).setdefault("time_mode", "tile")
        lg = d.setdefault("log", {})
        save_pool = lg.pop("save_pool", True)
        lg.setdefault("pool_every", lg.get("ckpt_every", 250) if save_pool else 0)
        d["config_version"] = 2
    return d


def config_from_dict(d: dict) -> Config:
    cfg = _build(Config, upgrade_config_dict(d), "")
    validate(cfg)
    return cfg


def dump_config(cfg: Config, path: str | Path) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(config_to_dict(cfg), f, sort_keys=False)


def validate(cfg: Config) -> None:
    """Cross-field checks that would otherwise surface as cryptic errors deep in training."""
    n, t, p = cfg.nca, cfg.train, cfg.pool

    def req(cond: bool, msg: str):
        if not cond:
            raise ConfigError(msg)

    req(n.visible_channels == 1, "stage 1 supports exactly one visible channel")
    req(n.hidden_channels >= 0, "nca.hidden_channels must be >= 0")
    req(0.0 < n.fire_rate <= 1.0, "nca.fire_rate must be in (0, 1]")
    req(n.perception in ("growing", "anisotropic"), f"unknown nca.perception {n.perception!r}")
    req(n.perception_time_width % 2 == 1 and n.perception_time_width >= 3, "perception_time_width must be odd >= 3")
    for ax, mode in (("pad_time", n.pad_time), ("pad_freq", n.pad_freq)):
        req(mode in ("circular", "replicate", "zeros"), f"unknown nca.{ax} {mode!r}")
    req(n.seed_mode in ("noise", "noise_hidden", "zeros"), f"unknown nca.seed_mode {n.seed_mode!r}")
    req(n.freq_mode in ("none", "seed", "fixed"), f"unknown nca.freq_mode {n.freq_mode!r} (none | seed | fixed)")
    req(n.freq_pos_channels >= 1, "nca.freq_pos_channels must be >= 1 (use freq_mode=none to disable)")
    req(n.freq_mode != "seed" or n.hidden_channels >= n.freq_pos_channels,
        "nca.freq_mode=seed writes the ramp into hidden channels: need hidden_channels >= freq_pos_channels")
    req(n.visible_scale > 0, "nca.visible_scale must be > 0")
    req(1 <= t.rollout_min <= t.rollout_max, "need 1 <= train.rollout_min <= train.rollout_max")
    req(t.grad_ckpt_every >= 0, "train.grad_ckpt_every must be >= 0")
    req(t.grad_norm in ("per_param", "clip", "none"), f"unknown train.grad_norm {t.grad_norm!r}")
    req(t.amp_dtype in ("float16", "bfloat16"), "train.amp_dtype must be float16 or bfloat16")
    req(p.batch_size <= p.size, "pool.batch_size must be <= pool.size")
    req(0 <= p.replace_worst <= p.batch_size, "pool.replace_worst must be in [0, batch_size]")
    req(p.damage_n + p.replace_worst <= p.batch_size, "pool.damage_n + pool.replace_worst must be <= batch_size")
    req(p.damage_fill in ("zeros", "seed", "floor", "floor_keep_ramp"), f"unknown pool.damage_fill {p.damage_fill!r}")
    req(set(p.damage_kinds) <= {"time", "freq"}, "pool.damage_kinds must be a subset of time/freq")
    req(p.store_dtype in ("float16", "float32", "bfloat16"), "pool.store_dtype invalid")
    req(cfg.mel.log in ("ln", "db"), "mel.log must be ln or db")
    req(cfg.mel.mel_scale in ("kaldi", "htk", "slaney"), "mel.mel_scale must be kaldi/htk/slaney")
    req(cfg.mel.win_length <= cfg.mel.n_fft, "mel.win_length must be <= mel.n_fft")
    req(cfg.loss.kind in ("texture", "prompt"), "loss.kind must be texture or prompt")
    req(cfg.loss.gram_normalisation in ("relative", "none"), "loss.gram_normalisation invalid")
    req(cfg.loss.reseed_bound > cfg.loss.overflow_bound, "loss.reseed_bound must exceed loss.overflow_bound")
    req(cfg.log.ckpt_every > 0 and cfg.log.log_every > 0, "log intervals must be > 0")
    req(cfg.log.pool_every >= 0, "log.pool_every must be >= 0")
    req(cfg.log.pool_every == 0 or cfg.log.pool_every % cfg.log.ckpt_every == 0,
        "log.pool_every must be a multiple of log.ckpt_every (pools are written alongside a checkpoint)")
    req(cfg.config_version == CONFIG_VERSION, f"config_version {cfg.config_version} != {CONFIG_VERSION}")
    req(cfg.mel.power in (1.0, 2.0), "mel.power must be 1 (magnitude) or 2 (power)")
    req(cfg.vocoder.name in ("none", "vocos"), f"unknown vocoder.name {cfg.vocoder.name!r}")
    req(cfg.data.reference_mode in ("auto", "crops", "loops"), "data.reference_mode must be auto/crops/loops")
    req(cfg.data.loop_crossfade_s >= 0, "data.loop_crossfade_s must be >= 0")
    req(cfg.judge.reference_path in ("grid", "audio"), "judge.reference_path must be grid or audio")
    req(cfg.data.dataset in ("esc50", "fsd50k", "synthetic"), f"unknown data.dataset {cfg.data.dataset!r}")


__all__ = [
    "Config",
    "ConfigError",
    "MelConfig",
    "VocoderConfig",
    "DataConfig",
    "NCAConfig",
    "PoolConfig",
    "TrainConfig",
    "JudgeConfig",
    "LossConfig",
    "LogConfig",
    "load_config",
    "config_to_dict",
    "config_from_dict",
    "upgrade_config_dict",
    "CONFIG_VERSION",
    "dump_config",
    "validate",
]

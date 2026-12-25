"""Evaluation of trained checkpoints, and checkpoint-free controls.

    python -m soundnca.evaluate export     --ckpt RUN/checkpoints/ckpt_00008000.pt
    python -m soundnca.evaluate regenerate --ckpt ... [--grow 512 --recover 512 --fills seed floor floor_keep_ramp zeros]
    python -m soundnca.evaluate length     --ckpt ... [--factors 1 2 4 8]
    python -m soundnca.evaluate vocoder_transparency --config configs/vocos/clap_rain.yaml \
                                           [--n-clips 16] [--judges clap panns ast_wave melgram mcdermott]
    python -m soundnca.evaluate cross-judge ...        # stage 5 (not implemented)

Checkpoint commands rebuild the experiment from the config stored IN the checkpoint (stage-1
checkpoints are upgraded with their stage-1 semantics, MIGRATION.md), so they evaluate under
exactly the training conventions. Results go to RUN/eval/<command>/.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
import sys
from pathlib import Path

import torch

from .checkpoint import load_checkpoint
from .config import Config, config_from_dict, load_config
from .nca import apply_damage
from .train import Experiment, build_experiment, build_vocoder_for, export_demo, resolve_device

# --------------------------------------------------------------------------------------
# Checkpoint-based evaluation
# --------------------------------------------------------------------------------------


def load_experiment(ckpt: str | Path, device: str = "auto", overrides: dict | None = None, vocoder=None) -> tuple[Experiment, dict]:
    state = load_checkpoint(ckpt, map_location="cpu", with_pool=False)
    cfg = copy.deepcopy(config_from_dict(state["config"]))
    cfg.pool.size = cfg.pool.batch_size  # evaluation never needs the training pool
    for k, v in (overrides or {}).items():
        sec, key = k.split(".")
        setattr(getattr(cfg, sec), key, v)
    exp = build_experiment(cfg, resolve_device(device), vocoder=vocoder)
    exp.model.load_state_dict(state["model"])
    exp.model.eval()
    return exp, state


def _run_dir(ckpt: Path) -> Path:
    return ckpt.resolve().parent.parent


@torch.no_grad()
def judge_loss(exp: Experiment, state: torch.Tensor) -> torch.Tensor:
    """Per-sample loss of the TRAINING judge on [B, C, F, T] states (crops to grid length)."""
    t = exp.cfg.nca.grid_frames
    lm = exp.model.to_logmel(state[..., :t].float())
    return exp.objective(lm)


@torch.no_grad()
def regenerate(exp: Experiment, out: Path, grow: int, recover: int, n: int = 4, every: int = 8,
               fills: list[str] | None = None) -> dict:
    """Grow from seed, apply a fixed time-mask and a fixed frequency-band mask, then record the
    training-judge loss while the NCA recovers. One curve per (mask, fill):
      seed  - region reset to the NCA's initial condition
      floor - region set to digital silence (log-mel floor), hidden channels 0: ERASURE
              of the texture and (under freq_mode=seed) of the positional ramp
      floor_keep_ramp - as floor, but the ramp channel(s) keep their values: erasure of the
              texture only. floor vs floor_keep_ramp = the cost of rebuilding position info
      zeros - all channels 0 = a mid-loud block in normalised units: CORRUPTION
    `floor` is the regeneration claim in the acoustic sense (NOTES.md §11)."""
    from .viz import plot_filmstrip

    out.mkdir(parents=True, exist_ok=True)
    m, cfg = exp.model, exp.cfg
    fills = fills or [cfg.pool.damage_fill]
    f, t = exp.spec.n_mels, cfg.nca.grid_frames
    x = m(m.seed(n, t, exp.device), grow)
    base = judge_loss(exp, x).mean().item()
    results = {"undamaged_loss": base, "grow_steps": grow, "trained_fill": cfg.pool.damage_fill, "curves": {}}
    masks = {
        "time": torch.zeros(1, 1, f, t, dtype=torch.bool, device=exp.device),
        "freq": torch.zeros(1, 1, f, t, dtype=torch.bool, device=exp.device),
    }
    masks["time"][..., t // 3 : t // 3 + int(cfg.pool.damage_time_max_frac * t)] = True
    masks["freq"][..., f // 3 : f // 3 + int(cfg.pool.damage_freq_max_frac * f), :] = True
    for (name, mask), fill_kind in itertools.product(masks.items(), fills):
        fill = m.damage_fill(fill_kind, n, t, exp.device, exp.spec.log_floor, state=x)
        y = apply_damage(x, mask.expand(n, -1, -1, -1), fill)
        # Same fire masks for every (mask, fill): curves are paired, so the gap between two
        # fills is caused by the fill alone, not by different stochastic updates.
        torch.manual_seed(cfg.seed)
        curve = [(0, judge_loss(exp, y).mean().item())]
        frames = [("undamaged", m.to_logmel(x)[0]), (f"damaged ({fill_kind})", m.to_logmel(y)[0])]
        for s in range(every, recover + 1, every):
            y = m(y, every)
            curve.append((s, judge_loss(exp, y).mean().item()))
            if s in (recover // 8, recover // 4, recover // 2, recover):
                frames.append((f"+{s}", m.to_logmel(y)[0]))
        results["curves"][f"{name}/{fill_kind}"] = curve
        plot_filmstrip(frames, exp.spec, out / f"regenerate_{name}_{fill_kind}.png")
    _plot_curves(results, out / "regenerate_curves.png")
    (out / "regenerate.json").write_text(json.dumps(results, indent=1))
    return results


def _plot_curves(results: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    for name, curve in results["curves"].items():
        s, v = zip(*curve)
        ax.plot(s, v, label=name)
    ax.axhline(results["undamaged_loss"], color="k", ls="--", lw=1, label="undamaged")
    ax.set_yscale("log")
    ax.set_xlabel("steps after damage")
    ax.set_ylabel("training-judge loss")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


@torch.no_grad()
def length_generalisation(exp: Experiment, out: Path, factors: list[int], steps: int, n: int = 2) -> dict:
    """Run the NCA on grids k times longer than in training (the rule is local and the time
    axis is circular, so any length is valid) and score random grid-length crops."""
    out.mkdir(parents=True, exist_ok=True)
    m, t = exp.model, exp.cfg.nca.grid_frames
    res = {}
    g = torch.Generator().manual_seed(exp.cfg.seed)
    for k in factors:
        x = m(m.seed(n, t * k, exp.device), steps)
        losses = []
        for _ in range(8):
            s = int(torch.randint(0, t * k, (1,), generator=g))
            crop = torch.roll(x, -s, dims=-1)[..., :t]
            losses.append(judge_loss(exp, crop).mean().item())
        res[k] = {"loss_mean": sum(losses) / len(losses), "loss_max": max(losses)}
        if k == max(factors):
            from .viz import export_wav

            export_wav(m.to_logmel(x)[0], exp.spec, out / f"length_x{k}.wav", exp.cfg.log.griffin_lim_iters)
    (out / "length.json").write_text(json.dumps(res, indent=1))
    _plot_length(res, out / "length.png")
    return res


def _plot_length(res: dict, path: Path) -> None:
    """Loss of grid-length crops vs grid length (x training length); flat = the rule
    generalises to longer loops."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ks = sorted(res)
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.plot(ks, [res[k]["loss_mean"] for k in ks], marker="o", label="mean over 8 crops")
    ax.plot(ks, [res[k]["loss_max"] for k in ks], marker="v", ls="--", label="worst crop")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks, [f"x{k}" for k in ks])
    ax.set_yscale("log")
    ax.set_xlabel("grid length / training length")
    ax.set_ylabel("training-judge loss")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# Scoring under arbitrary judges (diagnostics, transparency)
# --------------------------------------------------------------------------------------


def judge_params_for(cfg: Config, name: str) -> dict:
    """The config's own params for its training judge, else configs/judges/<name>.yaml."""
    from .train import _judge_defaults

    return dict(cfg.judge.params) if name == cfg.judge.name else _judge_defaults(name)


def build_scoring_judge(cfg: Config, name: str, device, vocoder=None):
    """(judge, adapter) for `name` on cfg's grid, sharing `vocoder` for waveform judges."""
    from .audio import MelSpec
    from .judges import JudgeAdapter, build_judge

    spec = MelSpec.from_config(cfg.mel)
    judge = build_judge(name, judge_params_for(cfg, name), spec, n_frames=cfg.nca.grid_frames,
                        norm=(cfg.nca.visible_offset, cfg.nca.visible_scale)).to(device).freeze()
    adapter = JudgeAdapter(spec, judge, allow_mel_remap=cfg.judge.allow_mel_remap, vocoder=vocoder).to(device)
    return judge, adapter


def applicable_judges(cfg: Config) -> list[str]:
    """Judges that can score a grid of this convention (see judges/__init__.py table)."""
    if cfg.vocoder.name == "vocos":
        return ["melgram", "mcdermott", "panns", "clap", "ast_wave"]
    from .audio import KALDI16K, MelSpec

    return ["melgram", "mcdermott"] + (["ast"] if MelSpec.from_config(cfg.mel) == KALDI16K else [])


# --------------------------------------------------------------------------------------
# Vocoder transparency (NOTES.md §26): how far does Vocos ALONE move each judge's verdict?
# --------------------------------------------------------------------------------------


def weighted_distance(judge, a: list[torch.Tensor], b: list[torch.Tensor]) -> tuple[float, dict]:
    """The training loss of stats `b` against target `a` (single samples): sum_i w_i d_i / sum w."""
    from .losses import stat_distance

    w = judge.stat_weights()
    per = {n: float(stat_distance(sb, sa[0]).mean()) for n, sa, sb in zip(judge.stat_names(), a, b)}
    total = sum(wi * per[n] for wi, n in zip(w, judge.stat_names())) / sum(w)
    return total, per


def _loudest_start(wave: torch.Tensor, period: int, xf: int, align: int, n: int = 8) -> int:
    last = wave.shape[-1] - period - xf
    if last < 0:
        raise ValueError("clip too short for one loop")
    starts = sorted({(int(s) // align) * align for s in torch.linspace(0, last, n).tolist()})
    energy = [float(wave[s : s + period].pow(2).mean()) for s in starts]
    return starts[max(range(len(starts)), key=energy.__getitem__)]


@torch.no_grad()
def vocoder_transparency(cfg: Config, out: Path, n_clips: int, judges: list[str] | None = None,
                         clips: list[str] | None = None, device: str = "auto") -> dict:
    """For N real texture clips and each judge, compare the judge's statistics and embedding of
      (i)   the ORIGINAL clip at the judge's native rate (full bandwidth),
      (ii)  the clip BAND-LIMITED to the grid's rate (24 kHz) and resampled to the judge's,
      (iii) the clip RESYNTHESISED: (ii) -> grid log-mel -> Vocos -> judge's rate,
    all as the same crossfaded loop (same seconds, same crossfade), so the only differences
    are bandwidth (i vs ii) and the vocoder (ii vs iii). No NCA is involved.
    Distances are the TRAINING loss between the two versions (relative stat distance,
    judge-weighted; 1.0 = as far as predicting zero) and embedding cosine similarity.
    Scale: the same quantities between DIFFERENT texture classes (original audio).
    Grid-native judges (melgram, mcdermott): original = grid of the clip, vocoded = grid of
    the Vocos output, i.e. how much the vocoder round trip moves grid statistics."""
    from .audio import MelSpec, build_source, make_loop, save_wav, wave_to_logmel
    from .judges import Domain, MelTensor, WaveTensor

    dev = resolve_device(device)
    spec = MelSpec.from_config(cfg.mel)
    if cfg.vocoder.name != "vocos":
        raise ValueError("vocoder_transparency needs a vocos24k config (e.g. configs/vocos/clap_rain.yaml)")
    vocoder = build_vocoder_for(cfg, dev)
    source = build_source(cfg.data)
    t = cfg.nca.grid_frames
    period_s = t * spec.hop_length / spec.sample_rate
    xf_s = cfg.data.loop_crossfade_s
    if clips is None:  # round-robin over texture classes: 1st clip of each class, then 2nd, ...
        classes = cfg.data.texture_classes or source.categories()
        per_class = [source.files(c) for c in classes]
        clips = [f for tier in itertools.zip_longest(*per_class) for f in tier if f][:n_clips]
    judges = judges or applicable_judges(cfg)
    out.mkdir(parents=True, exist_ok=True)

    # the clip set, as loops at the grid's rate (24 kHz) and grid log-mels
    align = 3 * spec.hop_length  # loop starts that map to integer samples at 16/32/48 kHz
    n_per, n_xf = t * spec.hop_length, round(xf_s * spec.sample_rate)
    loops_g, starts = [], []
    for f in clips:
        w = source.load(f, spec.sample_rate).to(dev)
        s = _loudest_start(w, n_per, n_xf, align)
        loops_g.append(make_loop(w, n_per, n_xf, s))
        starts.append(s / spec.sample_rate)
    loops_g = torch.stack(loops_g)
    grid = wave_to_logmel(loops_g, spec, circular=True)
    voc_wave = vocoder.mel_to_wave(MelTensor(grid.clamp_min(spec.log_floor), spec)).data
    categories = [source.category_of(f) for f in clips]

    results: dict = {"clips": clips, "categories": categories, "loop_seconds": period_s, "crossfade_s": xf_s,
                     "starts_s": starts, "judges": {}}
    for name in judges:
        judge, adapter = build_scoring_judge(cfg, name, dev, vocoder=vocoder)
        if judge.domain == Domain.WAVE:
            sr = judge.sample_rate
            native = []
            for f, s in zip(clips, starts):
                w = source.load(f, sr).to(dev)
                native.append(make_loop(w, round(period_s * sr), round(xf_s * sr), round(s * sr)))
            versions = {
                "original": WaveTensor(torch.stack(native), sr, periodic=True),
                "bandlimited": adapter.wave(WaveTensor(loops_g, spec.sample_rate, periodic=True)),
                "vocoded": adapter.wave(WaveTensor(voc_wave, spec.sample_rate, periodic=True)),
            }
        else:
            regrid = wave_to_logmel(voc_wave, spec, circular=True).clamp_min(spec.log_floor)
            versions = {
                "original": adapter(MelTensor(grid.clamp_min(spec.log_floor), spec)),
                "vocoded": adapter(MelTensor(regrid, spec)),
            }
        stats = {k: [judge.texture_stats(_index(v, i)) for i in range(len(clips))] for k, v in versions.items()}
        embs = {k: torch.cat([judge.embed(_index(v, i)).float() for i in range(len(clips))]) for k, v in versions.items()}
        pairs = [("original", "vocoded", "total")]
        if "bandlimited" in versions:
            pairs += [("bandlimited", "vocoded", "vocoder_only"), ("original", "bandlimited", "bandwidth_only")]
        jr: dict = {"domain": judge.domain.value, "pairs": {}}
        for a, b, label in pairs:
            d = [weighted_distance(judge, stats[a][i], stats[b][i]) for i in range(len(clips))]
            cos = torch.nn.functional.cosine_similarity(embs[a], embs[b]).tolist()
            jr["pairs"][label] = {
                "versions": [a, b],
                "loss_mean": sum(x[0] for x in d) / len(d),
                "loss_per_clip": [x[0] for x in d],
                "loss_per_stat_mean": {n: sum(x[1][n] for x in d) / len(d) for n in judge.stat_names()},
                "cos_mean": sum(cos) / len(cos),
                "cos_min": min(cos),
                "cos_per_clip": cos,
            }
        # scale: between DIFFERENT classes, original versions
        between_d, between_c = [], []
        for i, j in itertools.permutations(range(len(clips)), 2):
            if categories[i] != categories[j]:
                between_d.append(weighted_distance(judge, stats["original"][i], stats["original"][j])[0])
                between_c.append(float(torch.nn.functional.cosine_similarity(embs["original"][i:i + 1], embs["original"][j:j + 1])))
        if between_d:
            med = sorted(between_d)[len(between_d) // 2]
            jr["between_class"] = {"loss_median": med, "cos_median": sorted(between_c)[len(between_c) // 2],
                                   "n_pairs": len(between_d)}
            jr["shift_over_between_class"] = jr["pairs"]["total"]["loss_mean"] / med if med > 0 else math.inf
        results["judges"][name] = jr
        print(f"[transparency] {name}: " + ", ".join(
            f"{k} loss {v['loss_mean']:.4g} cos {v['cos_mean']:.4f}" for k, v in jr["pairs"].items())
            + (f" | between-class loss {jr['between_class']['loss_median']:.4g}" if "between_class" in jr else ""), flush=True)
        del judge, adapter
    (out / "vocoder_transparency.json").write_text(json.dumps(results, indent=1))
    (out / "vocoder_transparency.md").write_text(_transparency_table(results))
    for i in range(min(3, len(clips))):  # listen: band-limited original vs Vocos
        save_wav(out / f"clip{i}_bandlimited.wav", loops_g[i], spec.sample_rate)
        save_wav(out / f"clip{i}_vocos.wav", voc_wave[i], spec.sample_rate)
    print(_transparency_table(results))
    return results


def _index(x, i: int):
    from .judges import MelTensor, WaveTensor

    if isinstance(x, MelTensor):
        return MelTensor(x.data[i : i + 1], x.spec)
    return WaveTensor(x.data[i : i + 1], x.sample_rate, periodic=x.periodic)


def _transparency_table(r: dict) -> str:
    head = ("| judge | loss orig->vocoded | loss band->vocoded (vocoder) | loss orig->band (bandwidth) | "
            "between-class loss (median) | shift / between | cos orig,vocoded (mean / min) | between-class cos |")
    lines = [f"Vocoder transparency: {len(r['clips'])} clips, {r['loop_seconds']:.2f} s loops, crossfade {r['crossfade_s']} s",
             "", head, "|" + "---|" * 8]

    def f(v):
        return "-" if v is None else f"{v:.4g}"

    for name, j in r["judges"].items():
        p = j["pairs"]
        bc = j.get("between_class", {})
        lines.append(f"| {name} | {f(p['total']['loss_mean'])} | {f(p.get('vocoder_only', {}).get('loss_mean'))} | "
                     f"{f(p.get('bandwidth_only', {}).get('loss_mean'))} | {f(bc.get('loss_median'))} | "
                     f"{f(j.get('shift_over_between_class'))} | {p['total']['cos_mean']:.4f} / {p['total']['cos_min']:.4f} | "
                     f"{f(bc.get('cos_median'))} |")
    return "\n".join(lines) + "\n"


def cross_judge_matrix(*args, **kwargs):
    """Stage 5: train under judge A, score under judges B, C (+ gaming quantification).
    The building blocks exist (build_scoring_judge, scripts/diagnose_temporal.py)."""
    raise NotImplementedError("cross-judge matrix is stage 5")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate a trained sound NCA")
    ap.add_argument("command", choices=["export", "regenerate", "length", "vocoder_transparency",
                                        "vocoder-transparency", "cross-judge"])
    ap.add_argument("--ckpt", required=False)
    ap.add_argument("--config", required=False, help="vocoder_transparency: a vocos24k config")
    ap.add_argument("overrides", nargs="*", help="vocoder_transparency: key=value config overrides")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None)
    ap.add_argument("--grow", type=int, default=512)
    ap.add_argument("--recover", type=int, default=512)
    ap.add_argument("--fills", nargs="+", default=["seed", "floor", "floor_keep_ramp", "zeros"])
    ap.add_argument("--factors", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--steps", type=int, default=512)
    ap.add_argument("--n-clips", type=int, default=16)
    ap.add_argument("--clips", nargs="*", default=None, help="explicit file ids instead of round-robin over classes")
    ap.add_argument("--judges", nargs="*", default=None)
    a = ap.parse_args(argv)
    if a.command == "cross-judge":
        cross_judge_matrix()
    if a.command in ("vocoder_transparency", "vocoder-transparency"):
        if not a.config:
            ap.error("--config is required (a vocos24k config, e.g. configs/vocos/clap_rain.yaml)")
        cfg = load_config(a.config, a.overrides)
        out = Path(a.out) if a.out else Path(cfg.log.out_dir) / "vocoder_transparency"
        vocoder_transparency(cfg, out, a.n_clips, a.judges, a.clips, a.device)
        print(f"[eval] results in {out}")
        return 0
    if not a.ckpt:
        ap.error("--ckpt is required")
    ckpt = Path(a.ckpt)
    exp, _ = load_experiment(ckpt, a.device)
    out = Path(a.out) if a.out else _run_dir(ckpt) / "eval" / a.command
    if a.command == "export":
        from .logger import read_metrics

        mpath = _run_dir(ckpt) / "metrics.jsonl"
        rows = read_metrics(mpath) if mpath.exists() else None
        print(export_demo(exp, out, rows))
    elif a.command == "regenerate":
        r = regenerate(exp, out, a.grow, a.recover, fills=a.fills)
        print(json.dumps({k: (v if k != "curves" else {n: c[-1] for n, c in v.items()}) for k, v in r.items()}, indent=1))
    elif a.command == "length":
        print(json.dumps(length_generalisation(exp, out, a.factors, a.steps), indent=1))
    print(f"[eval] results in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

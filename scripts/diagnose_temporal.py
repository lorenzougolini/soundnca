"""Week-one ceiling test: transient / long-lag structure (rain vs wind).

    python scripts/diagnose_temporal.py --config configs/diagnose/temporal_growing.yaml
    python scripts/diagnose_temporal.py --config configs/diagnose/temporal_anisotropic.yaml \
        [--impulsive rain:0 --smooth wind:0] [--judges melgram mcdermott panns clap ast_wave] \
        [--steps 4000] [--skip-train] [--n-heldout 5] [--real-only] [key=value ...]

1. Trains the SAME config twice: on an impulsive texture (default ESC-50 rain #0) and a
   smooth one (wind #0). Runs are ordinary runs (<run_name>_rain, <run_name>_wind) and
   auto-resume; finished runs are not retrained.
2. Generates `--n` samples from each trained NCA (fresh seed, `--gen-steps` steps).
3. For every judge available on the grid, builds target statistics for BOTH references
   (exactly as training would, incl. loops/crops and the shared vocoder) and scores:
       generated[rain], generated[wind]  x  target[rain], target[wind]      -> 2x2 matrix
       real held-out clips (`--n-heldout` per class) x both targets           -> 2x2 matrix
   The real-clip matrix is the ceiling: what separation is possible for this judge at all.
   Separation of one sample = loss(wrong target) / loss(right target): >> 1 good, ~1 means
   the judge cannot tell that sample's class. It is computed PER generated sample and PER
   held-out clip and reported as mean, std, min/max and the fraction of samples placed on
   the right side (> 1x); the matrices hold mean losses. If the generated rows separate much
   less than the real rows, the NCA did not learn what distinguishes the textures; if the
   real rows are ~1x or below, the JUDGE does not separate the two classes at all.
   TWO separations are reported. `separation` uses each judge's training loss, which is
   RELATIVE: ||s - t||^2 / ||t||^2, so the two columns are divided by DIFFERENT target norms
   and a target with a large norm looks "close" to everything. `sym_separation` uses one
   shared scale per statistic, (||t_a||^2 + ||t_b||^2) / 2, so it measures only which target
   is nearer in the judge's statistic space. Read sym_separation for "does the judge tell
   the classes apart"; read separation for "what does the training signal see".
   Held-out clips are the next `--n-heldout` files of the class after the reference (sorted
   by file name, wrapping; the reference itself is never used). `--real-only` skips training
   and generation and answers only the second question.
4. Also reports the per-term losses of the training judge (e.g. melgram cov_lag16,
   mcdermott modpow/c1), which is where transient structure shows up.

Writes <out_dir>/<run_name>_diagnose/{diagnose.json, diagnose.md, filmstrip.png}.
diagnose.json keeps every per-sample and per-clip loss, so other statistics can be computed
later without re-running.
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from soundnca.audio import MelSpec, build_source, wave_to_logmel  # noqa: E402
from soundnca.checkpoint import latest_checkpoint, load_checkpoint  # noqa: E402
from soundnca.config import load_config  # noqa: E402
from soundnca.evaluate import applicable_judges, build_scoring_judge  # noqa: E402
from soundnca.judges.base import MelTensor  # noqa: E402
from soundnca.nca import SoundNCA  # noqa: E402
from soundnca.train import build_objective, build_vocoder_for, reference_grids, resolve_device, run_dir_of, train  # noqa: E402


def parse_ref(s: str) -> tuple[str, int]:
    cat, _, idx = s.partition(":")
    return cat, int(idx or 0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*")
    ap.add_argument("--impulsive", default="rain:0", help="category:index of the impulsive reference")
    ap.add_argument("--smooth", default="wind:0", help="category:index of the smooth reference")
    ap.add_argument("--judges", nargs="*", default=None, help="default: every judge available on the grid")
    ap.add_argument("--steps", type=int, default=None, help="override train.steps")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--n", type=int, default=4, help="generated samples per texture")
    ap.add_argument("--gen-steps", type=int, default=None, help="default: 2 x train.rollout_max")
    ap.add_argument("--n-heldout", type=int, default=5, help="real held-out clips per class")
    ap.add_argument("--real-only", action="store_true", help="only the judge ceiling: no training, no NCA rows")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)
    if a.n_heldout < 1:
        ap.error("--n-heldout must be >= 1")

    over = list(a.overrides) + ([f"train.steps={a.steps}"] if a.steps else [])
    base = load_config(a.config, over)
    refs = {"impulsive": parse_ref(a.impulsive), "smooth": parse_ref(a.smooth)}
    names = {k: f"{c}{i}" for k, (c, i) in refs.items()}
    cfgs = {}
    for k, (cat, idx) in refs.items():
        cfgs[k] = load_config(a.config, over + [f"data.ref_category={cat}", f"data.ref_index={idx}", "data.ref_file=null",
                                                f"log.run_name={base.log.run_name}_{cat}{idx}"])

    # ---- 1. train ------------------------------------------------------------------------
    for k, cfg in cfgs.items():
        run = run_dir_of(cfg)
        if a.real_only:
            break
        if a.skip_train or (run / "export" / "filmstrip.png").exists():
            print(f"[diagnose] {k}: using existing run {run}")
            continue
        print(f"\n[diagnose] training on {names[k]} ({k}) -> {run}", flush=True)
        train(cfg)

    # ---- 2. generate -----------------------------------------------------------------------
    dev = resolve_device(a.device)
    spec = MelSpec.from_config(base.mel)
    t = base.nca.grid_frames
    gen_steps = a.gen_steps or 2 * base.train.rollout_max
    generated = {}
    for k, cfg in cfgs.items():
        if a.real_only:
            break
        ck = latest_checkpoint(run_dir_of(cfg) / "checkpoints")
        if ck is None:
            raise FileNotFoundError(f"no checkpoint for {k} in {run_dir_of(cfg)}")
        model = SoundNCA(cfg.nca, spec.n_mels).to(dev)
        model.load_state_dict(load_checkpoint(ck, with_pool=False)["model"])
        model.eval()
        g = torch.Generator(device=dev).manual_seed(cfg.seed + 777)
        with torch.no_grad():
            x = model(model.seed(a.n, t, dev, generator=g), gen_steps)
        generated[k] = model.to_logmel(x).clamp_min(spec.log_floor)
        print(f"[diagnose] {k}: generated {a.n} samples from {ck.name} ({gen_steps} steps)")

    # ---- 3. real references and held-out clips ---------------------------------------------
    source = build_source(base.data)
    ref_wave, heldout_wave, heldout_files = {}, {}, {}
    for k, (cat, idx) in refs.items():
        files = source.files(cat)
        ref_wave[k] = source.load(files[idx], spec.sample_rate).to(dev)
        n_h = min(a.n_heldout, len(files) - 1)
        if n_h < a.n_heldout:
            print(f"[diagnose] WARNING: {cat} has only {len(files)} clips; using {n_h} held-out clips, not {a.n_heldout}")
        if n_h < 1:
            raise ValueError(f"{cat} has a single clip: nothing to hold out")
        heldout_files[k] = [files[(idx + j) % len(files)] for j in range(1, n_h + 1)]
        heldout_wave[k] = [source.load(f, spec.sample_rate).to(dev) for f in heldout_files[k]]

    vocoder = build_vocoder_for(base, dev)
    judges = a.judges or applicable_judges(base)
    report = {"config": a.config, "references": names, "gen_steps": None if a.real_only else gen_steps,
              "heldout_files": heldout_files, "real_only": a.real_only, "judges": {}}
    keys = list(refs)
    for jname in judges:
        cfg_j = copy.deepcopy(base)
        judge, adapter = build_scoring_judge(cfg_j, jname, dev, vocoder=vocoder)
        cfg_j.judge.name = jname
        cfg_j.loss.kind = "texture"
        objs = {}
        for k in keys:
            obj, _, _, _ = build_objective(cfg_j, judge, adapter, spec, ref_wave[k], say=lambda *x, **y: None)
            objs[k] = obj.to(dev)
        sym = SymmetricDistance(judge, adapter, spec, [objs[k].targets() for k in keys])
        res = {"per_sample": {}, "per_sample_sym": {}, "terms_generated": {}}
        with torch.no_grad():
            # per_sample[row][src][tgt] = list of losses, one per generated sample / held-out clip
            if generated:
                res["per_sample"]["generated"] = {src: {} for src in keys}
                res["per_sample_sym"]["generated"] = {src: {} for src in keys}
                for src in keys:
                    d = sym(generated[src])
                    for ti, tgt in enumerate(keys):
                        res["per_sample"]["generated"][src][tgt] = objs[tgt](generated[src]).float().tolist()
                        res["terms_generated"][f"{src}->{tgt}"] = dict(objs[tgt].last_terms)
                        res["per_sample_sym"]["generated"][src][tgt] = d[ti].tolist()
            res["per_sample"]["real_heldout"] = {src: {tgt: [] for tgt in keys} for src in keys}
            res["per_sample_sym"]["real_heldout"] = {src: {tgt: [] for tgt in keys} for src in keys}
            for src in keys:
                for w in heldout_wave[src]:
                    # each held-out clip prepared in the same geometry as the reference; its
                    # loss is the mean over its crops/loops (as a reference target would be)
                    grids, _, _ = reference_grids(cfg_j, judge, spec, w)
                    d = sym(grids)
                    for ti, tgt in enumerate(keys):
                        res["per_sample"]["real_heldout"][src][tgt].append(float(objs[tgt](grids).mean()))
                        res["per_sample_sym"]["real_heldout"][src][tgt].append(float(d[ti].mean()))
        for row_name in res["per_sample"]:
            per, per_s = res["per_sample"][row_name], res["per_sample_sym"][row_name]
            res[row_name] = {f"{src}->{tgt}": statistics.fmean(per[src][tgt]) for src in keys for tgt in keys}
            res[f"separation_{row_name}"] = {
                src: summarise([w / max(r, 1e-12) for w, r in zip(per[src][other], per[src][src])])
                for src in keys for other in keys if other != src
            }
            res[f"sym_separation_{row_name}"] = {
                src: summarise([w / max(r, 1e-12) for w, r in zip(per_s[src][other], per_s[src][src])])
                for src in keys for other in keys if other != src
            }
        report["judges"][jname] = res
        line = f"[diagnose] {jname:10s}"
        for row_name in ("generated", "real_heldout"):
            for pre in ("", "sym_"):
                if f"{pre}separation_{row_name}" in res:
                    line += f"\n    {pre}{row_name}: " + ", ".join(
                        f"{k} {fmt_sep(v)}" for k, v in res[f"{pre}separation_{row_name}"].items())
        print(line, flush=True)
        del judge, adapter, objs

    out = Path(base.log.out_dir) / f"{base.log.run_name}_diagnose"
    out.mkdir(parents=True, exist_ok=True)
    (out / "diagnose.json").write_text(json.dumps(report, indent=1))
    md = render(report, keys)
    (out / "diagnose.md").write_text(md)
    from soundnca.viz import plot_filmstrip

    frames = []
    for k in keys:
        frames.append((f"real {names[k]}", wave_to_logmel(ref_wave[k], spec)[0][..., :t]))
        frames.append((f"held-out {heldout_files[k][0]}", wave_to_logmel(heldout_wave[k][0], spec)[0][..., :t]))
        if generated:
            frames.append((f"NCA {names[k]}", generated[k][0]))
    plot_filmstrip(frames, spec, out / "filmstrip.png")
    print("\n" + md + f"\n[diagnose] {out}")
    return 0


class SymmetricDistance:
    """Judge-weighted squared distance from a sample's statistics to EACH target, with one
    shared scale per statistic: sum_i w_i ||s_i - t_{k,i}||^2 / ((||t_a,i||^2 + ||t_b,i||^2) / 2)
    / sum_i w_i. Unlike the training loss, the denominator does not depend on which target the
    sample is compared with, so the ratio of two of these is a pure "which is nearer"."""

    def __init__(self, judge, adapter, spec, targets: list[list[torch.Tensor]]):
        self.judge, self.adapter, self.spec, self.targets = judge, adapter, spec, targets
        self.weights = judge.stat_weights()
        self.scales = [statistics.fmean(float(ts[i].float().pow(2).sum()) for ts in targets) + 1e-12
                       for i in range(len(self.weights))]

    @torch.no_grad()
    def __call__(self, logmel: torch.Tensor) -> list[torch.Tensor]:
        stats = self.judge.texture_stats(self.adapter(MelTensor(logmel.float(), self.spec)))
        out = []
        for ts in self.targets:
            tot = sum(w * (s.float().flatten(1) - t.float().reshape(1, -1)).pow(2).sum(dim=1) / sc
                      for w, s, t, sc in zip(self.weights, stats, ts, self.scales))
            out.append((tot / sum(self.weights)).cpu())
        return out


def summarise(ratios: list[float]) -> dict:
    """Mean, spread and sign of per-sample separation ratios."""
    return {
        "n": len(ratios),
        "mean": statistics.fmean(ratios),
        "std": statistics.stdev(ratios) if len(ratios) > 1 else 0.0,
        "median": statistics.median(ratios),
        "min": min(ratios),
        "max": max(ratios),
        "frac_correct": sum(r > 1.0 for r in ratios) / len(ratios),  # placed closer to its own class
        "values": ratios,
    }


def fmt_sep(s: dict) -> str:
    return f"{s['mean']:.2f}x±{s['std']:.2f} [{s['min']:.2f},{s['max']:.2f}] {round(s['frac_correct'] * s['n'])}/{s['n']}>1"


def cell(s: dict) -> str:
    return f"{s['mean']:.2f}x ± {s['std']:.2f} [{s['min']:.2f}–{s['max']:.2f}], {round(s['frac_correct'] * s['n'])}/{s['n']}"


def render(report: dict, keys: list[str]) -> str:
    n = report["references"]
    lines = [f"Temporal diagnostic: {n[keys[0]]} (impulsive) vs {n[keys[1]]} (smooth). Rows = sample set, "
             "columns = target; cells = MEAN training loss of that judge over the set (lower = closer).",
             "Held-out clips: " + "; ".join(f"{n[k]}: {', '.join(report['heldout_files'][k])}" for k in keys), ""]
    rows = [("generated", "NCA"), ("real_heldout", "real held-out")]
    for jname, r in report["judges"].items():
        lines.append(f"### {jname}")
        lines.append("")
        lines.append(f"| | n | loss to {n[keys[0]]} | loss to {n[keys[1]]} | separation (training loss) mean ± std "
                     "[min–max], right side | **sym. separation** mean ± std [min–max], right side |")
        lines.append("|---|---|---|---|---|---|")
        for row_name, label in rows:
            if row_name not in r:
                continue
            m, sep, ssep = r[row_name], r[f"separation_{row_name}"], r[f"sym_separation_{row_name}"]
            for src in keys:
                s, ss = sep[src], ssep[src]
                lines.append(f"| {label} {n[src]} | {s['n']} | {m[f'{src}->{keys[0]}']:.4g} | {m[f'{src}->{keys[1]}']:.4g} | "
                             f"{cell(s)} | **{cell(ss)}** |")
        lines.append("")
    lines.append("separation = loss(wrong target) / loss(right target), per sample, using the judge's RELATIVE training "
                 "loss (each column divided by its own target's norm). sym. separation = the same ratio with one shared "
                 "scale per statistic, i.e. purely which target is nearer: read this one for 'does the judge tell the "
                 "classes apart'. ~1x: it cannot; < 1x: it places the sample in the WRONG class. Compare NCA rows with "
                 "the real rows (the achievable separation). With n = 5, a std comparable to |mean - 1| means the sign is "
                 "not settled.")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())

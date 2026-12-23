"""Week-one ceiling test: transient / long-lag structure (rain vs wind).

    python scripts/diagnose_temporal.py --config configs/diagnose/temporal_growing.yaml
    python scripts/diagnose_temporal.py --config configs/diagnose/temporal_anisotropic.yaml \
        [--impulsive rain:0 --smooth wind:0] [--judges melgram mcdermott panns clap ast_wave] \
        [--steps 4000] [--skip-train] [key=value ...]

1. Trains the SAME config twice: on an impulsive texture (default ESC-50 rain #0) and a
   smooth one (wind #0). Runs are ordinary runs (<run_name>_rain, <run_name>_wind) and
   auto-resume; finished runs are not retrained.
2. Generates `--n` samples from each trained NCA (fresh seed, `--gen-steps` steps).
3. For every judge available on the grid, builds target statistics for BOTH references
   (exactly as training would, incl. loops/crops and the shared vocoder) and scores:
       generated[rain], generated[wind]  x  target[rain], target[wind]      -> 2x2 matrix
       real held-out clip (#1 of each class) x  both targets                  -> 2x2 matrix
   The real-clip matrix is the ceiling: what separation is possible for this judge at all.
   Separation of a row = loss(wrong target) / loss(right target): >> 1 good, ~1 means the
   judge cannot tell the generated texture's class; if the generated rows separate much
   less than the real rows, the NCA did not learn what distinguishes the textures.
4. Also reports the per-term losses of the training judge (e.g. melgram cov_lag16,
   mcdermott modpow/c1), which is where transient structure shows up.

Writes <out_dir>/<run_name>_diagnose/{diagnose.json, diagnose.md, filmstrip.png}.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from soundnca.audio import MelSpec, build_source, wave_to_logmel  # noqa: E402
from soundnca.checkpoint import latest_checkpoint, load_checkpoint  # noqa: E402
from soundnca.config import load_config  # noqa: E402
from soundnca.evaluate import applicable_judges, build_scoring_judge  # noqa: E402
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
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)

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
    ref_wave, heldout_wave = {}, {}
    for k, (cat, idx) in refs.items():
        files = source.files(cat)
        ref_wave[k] = source.load(files[idx], spec.sample_rate).to(dev)
        heldout_wave[k] = source.load(files[(idx + 1) % len(files)], spec.sample_rate).to(dev)

    vocoder = build_vocoder_for(base, dev)
    judges = a.judges or applicable_judges(base)
    report = {"config": a.config, "references": names, "gen_steps": gen_steps, "judges": {}}
    keys = list(refs)
    for jname in judges:
        cfg_j = copy.deepcopy(base)
        judge, adapter = build_scoring_judge(cfg_j, jname, dev, vocoder=vocoder)
        cfg_j.judge.name = jname
        cfg_j.loss.kind = "texture"
        objs, heldout = {}, {}
        for k in keys:
            obj, _, _, _ = build_objective(cfg_j, judge, adapter, spec, ref_wave[k], say=lambda *x, **y: None)
            objs[k] = obj.to(dev)
            # held-out real clip, prepared in the same geometry as the reference
            heldout[k], _, _ = reference_grids(cfg_j, judge, spec, heldout_wave[k])
        res = {"generated": {}, "real_heldout": {}, "terms_generated": {}}
        with torch.no_grad():
            for row_name, rows in (("generated", generated), ("real_heldout", heldout)):
                for src in keys:
                    for tgt in keys:
                        lm = rows[src]
                        res[row_name][f"{src}->{tgt}"] = float(objs[tgt](lm).mean())
                        if row_name == "generated":
                            res["terms_generated"][f"{src}->{tgt}"] = dict(objs[tgt].last_terms)
        for row_name in ("generated", "real_heldout"):
            m = res[row_name]
            res[f"separation_{row_name}"] = {
                src: m[f"{src}->{other}"] / max(m[f"{src}->{src}"], 1e-12)
                for src in keys for other in keys if other != src
            }
        report["judges"][jname] = res
        sg, sr = res["separation_generated"], res["separation_real_heldout"]
        print(f"[diagnose] {jname:10s} separation generated: " + ", ".join(f"{k} {v:.2f}x" for k, v in sg.items())
              + " | real: " + ", ".join(f"{k} {v:.2f}x" for k, v in sr.items()), flush=True)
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
        frames.append((f"NCA {names[k]}", generated[k][0]))
    plot_filmstrip(frames, spec, out / "filmstrip.png")
    print("\n" + md + f"\n[diagnose] {out}")
    return 0


def render(report: dict, keys: list[str]) -> str:
    n = report["references"]
    lines = [f"Temporal diagnostic: {n[keys[0]]} (impulsive) vs {n[keys[1]]} (smooth); rows = sample, "
             "columns = target; cell = that judge's training loss (lower = closer).", ""]
    for jname, r in report["judges"].items():
        lines.append(f"### {jname}")
        lines.append("")
        lines.append(f"| | target {n[keys[0]]} | target {n[keys[1]]} | separation |")
        lines.append("|---|---|---|---|")
        for row_name, label in (("generated", "NCA"), ("real_heldout", "real held-out")):
            m, sep = r[row_name], r[f"separation_{row_name}"]
            for src in keys:
                lines.append(f"| {label} {n[src]} | {m[f'{src}->{keys[0]}']:.4g} | {m[f'{src}->{keys[1]}']:.4g} | "
                             f"{sep[src]:.2f}x |")
        lines.append("")
    lines.append("separation = loss(wrong target) / loss(right target). ~1x: the judge cannot tell the two apart for "
                 "that sample. Compare NCA rows with the real rows (the achievable separation).")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())

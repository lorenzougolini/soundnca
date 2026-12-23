"""Long-horizon stability check: roll a trained NCA far past its training horizon.

    python scripts/stability_check.py --ckpt RUN/checkpoints/ckpt_00008000.pt [--steps 2000]

Records, at every step, statistics of the visible and hidden channels, and every
`--judge-every` steps the training-judge loss. Writes RUN/eval/stability/{stats.png,
stats.json, final.wav}. Prints a verdict:

  STABLE     state finite, |state| within the overflow bound, and the judge loss at the end
             is within `--tolerance` x the loss at the training horizon (rollout_max)
  DRIFTING   finite and bounded, but the texture degrades (loss grows) after the horizon
  DIVERGED   non-finite, |state| > loss.reseed_bound (the training-time divergence
             criterion), or final |state| > 4x the overflow bound
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from soundnca.evaluate import judge_loss, load_experiment  # noqa: E402
from soundnca.viz import export_wav, plot_filmstrip, plot_state_stats  # noqa: E402


@torch.no_grad()
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--judge-every", type=int, default=50)
    ap.add_argument("--tolerance", type=float, default=2.0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    ckpt = Path(a.ckpt)
    exp, _ = load_experiment(ckpt, a.device)
    out = Path(a.out) if a.out else ckpt.resolve().parent.parent / "eval" / "stability"
    out.mkdir(parents=True, exist_ok=True)
    m, cfg = exp.model, exp.cfg
    horizon = cfg.train.rollout_max
    bound = cfg.loss.overflow_bound

    x = m.seed(a.batch, cfg.nca.grid_frames, exp.device)
    rows, snaps = [], []
    snap_at = {0, horizon, a.steps // 4, a.steps // 2, a.steps}
    diverged_at = None
    for s in range(a.steps + 1):
        if s:
            x = m.step(x)
        v, h = x[:, 0], x[:, 1:]
        finite = bool(torch.isfinite(x).all())
        row = {
            "step": s,
            "visible_mean": float(v.mean()), "visible_std": float(v.std()),
            "visible_min": float(v.min()), "visible_max": float(v.max()),
            "hidden_absmax": float(h.abs().max()) if h.numel() else 0.0,
            "hidden_std": float(h.std()) if h.numel() else 0.0,
            "frac_overflow": float((x.abs() > bound).float().mean()),
            "judge_loss": None,
        }
        if not finite or float(x.abs().max()) > cfg.loss.reseed_bound:
            # same criterion training uses to declare a sample diverged; beyond it the judge
            # input is no longer a plausible log-mel and the judge would (rightly) refuse it
            diverged_at = s
            rows.append(row)
            print(f"[stability] diverged at step {s} (non-finite or |state| > loss.reseed_bound={cfg.loss.reseed_bound})")
            break
        if s % a.judge_every == 0 or s == horizon:
            row["judge_loss"] = float(judge_loss(exp, x).mean())
        rows.append(row)
        if s in snap_at:
            snaps.append((f"step {s}", m.to_logmel(x)[0].cpu()))

    plot_state_stats(rows, out / "stats.png")
    if snaps:
        plot_filmstrip(snaps, exp.spec, out / "filmstrip.png", reference=exp.ref_crops[0])
    (out / "stats.json").write_text(json.dumps(rows))

    loss_h = next((r["judge_loss"] for r in rows if r["step"] == horizon), None)
    scored = [r for r in rows if r["judge_loss"] is not None]
    last = scored[-1] if scored else {"judge_loss": None}
    absmax = max(abs(rows[-1]["visible_min"]), abs(rows[-1]["visible_max"]), rows[-1]["hidden_absmax"])
    if diverged_at is not None or not absmax < 4 * bound:
        verdict = "DIVERGED"
    elif loss_h is not None and last["judge_loss"] > a.tolerance * loss_h:
        verdict = "DRIFTING"
    else:
        verdict = "STABLE"
        export_wav(m.to_logmel(x)[0], exp.spec, out / "final.wav", cfg.log.griffin_lim_iters)
    summary = {
        "verdict": verdict, "steps": rows[-1]["step"], "horizon": horizon,
        "loss_at_horizon": loss_h, "loss_at_end": last["judge_loss"], "final_absmax": absmax,
        "frac_overflow_end": rows[-1]["frac_overflow"], "diverged_at": diverged_at,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    print(f"[stability] plots in {out}")
    return 0 if verdict == "STABLE" else 1


if __name__ == "__main__":
    sys.exit(main())

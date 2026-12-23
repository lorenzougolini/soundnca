"""Run a grid of config overrides sequentially and tabulate the results.

    python scripts/sweep.py configs/sweeps/freq_x_perception.yaml [key=value ...] [--steps N]

A sweep file names a base config, a `grid` {dotted.key: [values]} (full cartesian product)
and optional `overrides` applied to every run. Each run is an ordinary training run with
run_name <sweep>/<k1=v1,k2=v2>, so it auto-resumes if the session dies; finished runs are
not retrained. Results: <out_dir>/<sweep>/summary.{json,md} with, per run, the final loss
(mean of the last 10 % of logged steps), every texture term, the overflow, and nonfinite
counts.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from soundnca.config import load_config  # noqa: E402
from soundnca.logger import read_metrics  # noqa: E402
from soundnca.train import run_dir_of, train  # noqa: E402


def expand(sweep: dict) -> list[list[str]]:
    keys = list(sweep["grid"])
    combos = itertools.product(*(sweep["grid"][k] for k in keys))
    return [[f"{k}={v}" for k, v in zip(keys, c)] for c in combos]


def summarise(rows: list[dict], frac: float = 0.1) -> dict:
    rows = [r for r in rows if r.get("loss") is not None]
    if not rows:
        return {}
    tail = rows[-max(1, int(len(rows) * frac)) :]
    keys = sorted({k for r in tail for k in r if k == "loss" or k == "overflow" or k.startswith("term/")})
    out = {k: sum(r[k] for r in tail if r.get(k) is not None) / len(tail) for k in keys}
    out["nonfinite_total"] = sum(r.get("nonfinite", 0) or 0 for r in rows)
    out["final_step"] = rows[-1]["step"]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep")
    ap.add_argument("overrides", nargs="*", help="extra key=value overrides for every run")
    ap.add_argument("--steps", type=int, default=None, help="shortcut for train.steps=N")
    ap.add_argument("--dry-list", action="store_true", help="print the runs and exit")
    a = ap.parse_args(argv)

    path = Path(a.sweep)
    sweep = yaml.safe_load(path.read_text())
    base = (path.parent / sweep["base"]).resolve()
    common = list(sweep.get("overrides") or []) + list(a.overrides)
    if a.steps:
        common.append(f"train.steps={a.steps}")
    runs = expand(sweep)
    results = {}
    out_dir = None
    for i, combo in enumerate(runs):
        tag = ",".join(o.split(".")[-1] for o in combo)
        cfg = load_config(base, common + combo + [f"log.run_name={sweep['name']}/{tag}"])
        out_dir = Path(cfg.log.out_dir) / sweep["name"]
        print(f"\n=== [{i + 1}/{len(runs)}] {tag} ===", flush=True)
        if a.dry_list:
            continue
        run = run_dir_of(cfg)
        if not (run / "export" / "filmstrip.png").exists():
            train(cfg)
        results[tag] = {"overrides": combo, **summarise(read_metrics(run / "metrics.jsonl"))}
    if a.dry_list:
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(results, indent=1))
    terms = sorted({k for r in results.values() for k in r if k.startswith("term/")})
    head = ["run", "loss", *[t.split("/", 1)[1] for t in terms], "overflow", "nonfinite"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for tag, r in results.items():
        vals = [r.get("loss"), *[r.get(t) for t in terms], r.get("overflow")]
        lines.append("| " + " | ".join([tag, *[f"{v:.4g}" if v is not None else "-" for v in vals],
                                         str(r.get("nonfinite_total", "-"))]) + " |")
    md = "\n".join(lines)
    (out_dir / "summary.md").write_text(md + "\n")
    print("\n" + md + f"\n\n[sweep] {out_dir / 'summary.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

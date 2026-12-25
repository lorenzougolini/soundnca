"""scripts/diagnose_temporal.py: per-clip separation statistics over several held-out clips."""

import csv
import json
import math
import sys
from pathlib import Path

import pytest
import soundfile as sf
import torch

from soundnca.audio import SyntheticTexture

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import diagnose_temporal as dt  # noqa: E402


def test_summarise_reports_spread_and_sign():
    s = dt.summarise([0.5, 2.0, 3.0, 1.5])
    assert s["n"] == 4 and math.isclose(s["mean"], 1.75) and s["min"] == 0.5 and s["max"] == 3.0
    assert math.isclose(s["frac_correct"], 0.75) and s["std"] > 0
    assert dt.summarise([2.0])["std"] == 0.0


def fake_esc50(root: Path) -> Path:
    """ESC-50 layout with complete metadata but audio only for rain and wind: rain = clicky
    synthetic texture, wind = smooth band-limited noise, each clip with its own seed."""
    base = root / "ESC-50-master"
    (base / "meta").mkdir(parents=True)
    (base / "audio").mkdir()
    rows, sr = [], 16000
    for i in range(2000):
        cat = {0: "rain", 1: "wind"}.get(i % 50, f"class{i % 50}")
        rows.append({"filename": f"{i}-{cat}.wav", "fold": 1, "target": i % 50, "category": cat,
                     "esc10": False, "src_file": i, "take": "A"})
    with open(base / "meta" / "esc50.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for cat in ("rain", "wind"):
        for r in [r for r in rows if r["category"] == cat]:  # 40 per class, as in ESC-50
            seed = int(r["src_file"])
            if cat == "rain":
                x = SyntheticTexture(seconds=3.0, seed=seed).load("synthetic-0", sr)
            else:
                g = torch.Generator().manual_seed(seed)
                x = torch.randn(3 * sr, generator=g)
                x = torch.nn.functional.avg_pool1d(x[None, None], 9, 1, 4)[0, 0] * 0.3
            sf.write(base / "audio" / r["filename"], x.numpy(), sr)
    return root


def test_real_only_reports_per_clip_statistics(tmp_path, capsys):
    root = fake_esc50(tmp_path / "esc")
    over = ["data.dataset=esc50", f"data.root={root}", "data.download=false", "data.texture_classes=[rain,wind]",
            f"log.out_dir={tmp_path / 'runs'}", "nca.grid_frames=256", "data.n_ref_crops=2",
            "data.loop_crossfade_s=0.05", "log.run_name=diag"]
    rc = dt.main(["--config", str(ROOT / "configs" / "smoke.yaml"), *over, "--real-only", "--n-heldout", "3",
                  "--judges", "melgram", "mcdermott", "--device", "cpu"])
    assert rc == 0
    out = tmp_path / "runs" / "diag_diagnose"
    rep = json.loads((out / "diagnose.json").read_text())
    assert rep["real_only"] and not (tmp_path / "runs" / "diag_rain0").exists()  # nothing trained
    assert len(rep["heldout_files"]["impulsive"]) == 3 and "0-rain.wav" not in rep["heldout_files"]["impulsive"]
    for j in ("melgram", "mcdermott"):
        r = rep["judges"][j]
        assert "generated" not in r
        for k in ("impulsive", "smooth"):
            s = r["separation_real_heldout"][k]
            assert s["n"] == 3 and len(s["values"]) == 3 and s["min"] <= s["mean"] <= s["max"]
            assert len(r["per_sample"]["real_heldout"][k]["impulsive"]) == 3
        for k in ("impulsive", "smooth"):
            assert rep["judges"][j]["sym_separation_real_heldout"][k]["n"] == 3
    # the two synthetic classes are very different: under the symmetric distance every
    # texture judge must place every held-out clip on its own side
    for j in ("melgram", "mcdermott"):
        for k in ("impulsive", "smooth"):
            assert rep["judges"][j]["sym_separation_real_heldout"][k]["frac_correct"] == 1.0, (j, k)
    md = (out / "diagnose.md").read_text()
    assert "sym. separation" in md and ", 3/3" in md


def test_symmetric_distance_is_not_fooled_by_target_norm():
    """A sample EXACTLY halfway between a small-norm and a large-norm target: the relative
    loss calls it much closer to the large one; the symmetric distance calls it a tie."""

    class Stub:
        def stat_weights(self):
            return [1.0]

        def texture_stats(self, x):
            return [x.data.reshape(x.data.shape[0], -1)]

    small, large = torch.full((1, 4), 1.0), torch.full((1, 4), 9.0)
    from soundnca.audio import MelSpec

    spec = MelSpec(n_mels=1)
    sample = torch.full((1, 1, 4), 5.0)
    sym = dt.SymmetricDistance(Stub(), lambda m: m, spec, [[small[0]], [large[0]]])
    d = sym(sample)
    assert torch.allclose(d[0], d[1])
    from soundnca.losses import stat_distance

    rel_small, rel_large = stat_distance(sample.reshape(1, -1), small), stat_distance(sample.reshape(1, -1), large)
    assert rel_small / rel_large > 50  # 16/1 vs 16/81


def test_too_few_clips_is_a_warning_not_a_crash(tmp_path, capsys):
    root = fake_esc50(tmp_path / "esc")
    over = ["data.dataset=esc50", f"data.root={root}", "data.download=false", "data.texture_classes=[rain,wind]",
            f"log.out_dir={tmp_path / 'runs'}", "nca.grid_frames=256", "data.n_ref_crops=2",
            "data.loop_crossfade_s=0.05", "log.run_name=diag"]
    dt.main(["--config", str(ROOT / "configs" / "smoke.yaml"), *over, "--real-only", "--n-heldout", "45",
             "--judges", "melgram", "--device", "cpu"])
    assert "using 39 held-out clips" in capsys.readouterr().out


def test_n_heldout_must_be_positive():
    with pytest.raises(SystemExit):
        dt.main(["--config", "x.yaml", "--n-heldout", "0"])

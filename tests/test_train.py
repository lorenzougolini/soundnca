from pathlib import Path

import pytest
import torch

from soundnca.checkpoint import list_checkpoints, load_checkpoint
from soundnca.config import ConfigError, load_config
from soundnca.train import dry_run, train

SMOKE = Path(__file__).resolve().parents[1] / "configs" / "smoke.yaml"


def cfg_for(tmp_path, *over):
    return load_config(SMOKE, [f"log.out_dir={tmp_path}", *over])


def test_config_rejects_unknown_keys(tmp_path):
    with pytest.raises(ConfigError, match="unknown key"):
        load_config(SMOKE, ["nca.hiden_channels=3"])
    with pytest.raises(ConfigError):
        load_config(SMOKE, ["train.rollout_min=100"])  # > rollout_max


FRAGMENTS = {"grid", "judges", "data", "sweeps"}  # partial configs, merged via _base_


def test_all_shipped_configs_load():
    paths = [p for p in SMOKE.parent.rglob("*.yaml") if p.parent.name not in FRAGMENTS]
    assert len(paths) >= 15
    for p in paths:
        load_config(p)
    load_config(SMOKE.parent / "sweeps" / "_small.yaml")


def test_stage1_configs_pin_stage1_semantics():
    c = load_config(SMOKE.parent / "stage1" / "ast_rain.yaml")
    assert (c.nca.freq_mode, c.pool.damage_fill, c.data.reference_mode, c.judge.params["time_mode"]) == \
        ("fixed", "zeros", "crops", "tile")
    n = load_config(SMOKE.parent / "ast_rain.yaml")
    assert (n.nca.freq_mode, n.pool.damage_fill, n.judge.params["time_mode"]) == ("seed", "seed", "crop_posemb")


def test_stage1_checkpoint_config_upgrade_keeps_its_meaning():
    from soundnca.config import config_from_dict, config_to_dict

    d = config_to_dict(load_config(SMOKE))
    for k in ("freq_mode",):
        d["nca"].pop(k)
    d["pool"].pop("damage_fill")
    d["log"].pop("pool_every")
    d["log"]["save_pool"] = True
    d["mel"].pop("power")
    d["data"].pop("reference_mode")
    d.pop("config_version")
    c = config_from_dict(d)
    assert (c.nca.freq_mode, c.pool.damage_fill, c.data.reference_mode, c.mel.power) == ("fixed", "zeros", "crops", 2.0)
    assert c.log.pool_every == c.log.ckpt_every


def test_smoke_train_exports_demo_artifacts(tmp_path):
    run = train(cfg_for(tmp_path), verbose=False)
    for f in ("export/filmstrip.png", "export/texture.wav", "export/reference_griffinlim.wav",
              "export/loss_curve.png", "metrics.jsonl", "config.yaml", "env.json"):
        assert (run / f).exists(), f
    assert len(list_checkpoints(run / "checkpoints")) >= 1


def test_exact_resume(tmp_path):
    """A run interrupted at step 10 and resumed must end bit-identical to an uninterrupted
    run: weights, optimizer, pool states and pool losses."""
    full = train(cfg_for(tmp_path / "a", "log.run_name=r"), verbose=False)
    part = cfg_for(tmp_path / "b", "log.run_name=r")
    train(part, max_steps=10, verbose=False)
    resumed = train(part, verbose=False)
    a = load_checkpoint(list_checkpoints(full / "checkpoints")[-1])
    b = load_checkpoint(list_checkpoints(resumed / "checkpoints")[-1])
    assert a["step"] == b["step"] == 20
    for k in a["model"]:
        torch.testing.assert_close(a["model"][k], b["model"][k], rtol=0, atol=0)
    torch.testing.assert_close(a["pool"]["states"], b["pool"]["states"], rtol=0, atol=0)
    torch.testing.assert_close(a["pool"]["losses"], b["pool"]["losses"], rtol=0, atol=0)
    rows_a = (full / "metrics.jsonl").read_text()
    rows_b = (resumed / "metrics.jsonl").read_text()
    assert rows_a.count("\n") == rows_b.count("\n")


def test_resume_refuses_changed_config(tmp_path):
    c = cfg_for(tmp_path, "log.run_name=r")
    train(c, max_steps=10, verbose=False)
    with pytest.raises(RuntimeError, match="config changed"):
        train(cfg_for(tmp_path, "log.run_name=r", "train.lr=0.1"), verbose=False)


def test_dry_run_reports(tmp_path):
    rep = dry_run(cfg_for(tmp_path), n_steps=2, judges=["melgram", "mcdermott"])
    assert rep["oom"] is False and rep["sec_per_step_worst"] > 0
    assert "melgram" in rep["per_judge"] and "error" in rep["per_judge"]["mcdermott"]  # 64 frames < 200
    assert not (tmp_path / "smoke").exists(), "dry run must not write a run directory"


@pytest.mark.parametrize("freq_mode", ["seed", "fixed"])
def test_regenerate_reports_all_four_fills(tmp_path, freq_mode):
    from soundnca.evaluate import load_experiment, regenerate

    run = train(cfg_for(tmp_path, "log.run_name=r", f"nca.freq_mode={freq_mode}",
                        "pool.damage_fill=floor_keep_ramp", "pool.damage_start_step=0"), verbose=False)
    exp, _ = load_experiment(list_checkpoints(run / "checkpoints")[-1], "cpu")
    fills = ["seed", "floor", "floor_keep_ramp", "zeros"]
    r = regenerate(exp, tmp_path / "regen", grow=8, recover=16, n=2, fills=fills)
    assert set(r["curves"]) == {f"{k}/{f}" for k in ("time", "freq") for f in fills}
    assert (tmp_path / "regen" / "regenerate_freq_floor_keep_ramp.png").exists()
    from soundnca.evaluate import length_generalisation

    lg = length_generalisation(exp, tmp_path / "length", [1, 2], steps=4)
    assert set(lg) == {1, 2} and (tmp_path / "length" / "length.png").exists()
    for k in ("time", "freq"):
        same = r["curves"][f"{k}/floor"] == r["curves"][f"{k}/floor_keep_ramp"]
        assert same == (freq_mode == "fixed"), (k, r["curves"][f"{k}/floor"], r["curves"][f"{k}/floor_keep_ramp"])


def test_checkpoints_store_targets_not_judge_weights(tmp_path):
    run = train(cfg_for(tmp_path, "log.run_name=r"), max_steps=10, verbose=False)
    st = load_checkpoint(list_checkpoints(run / "checkpoints")[-1])
    assert set(st["objective"]) == {f"target_{i}" for i in range(len(st["objective"]))}


def test_pool_cadence_and_non_exact_resume_is_loud(tmp_path, capsys):
    from soundnca.checkpoint import list_pools

    c = cfg_for(tmp_path, "log.run_name=r", "log.ckpt_every=5", "log.pool_every=10", "log.keep_ckpts=1")
    run = train(c, max_steps=15, verbose=False)
    ck = run / "checkpoints"
    assert [p.name for p in list_pools(ck)] == ["pool_00000015.pt"]  # end of invocation always has a pool
    train(c, max_steps=17, verbose=False)  # exact resume from 15 (has a pool)
    assert "NOT EXACT" not in capsys.readouterr().out
    # a checkpoint without a pool: resume works but says so loudly
    (ck / "pool_00000017.pt").unlink()
    train(c, max_steps=20, verbose=False)
    assert "NOT EXACT" in capsys.readouterr().out


def test_prune_keeps_the_newest_pool_and_its_checkpoint(tmp_path):
    from soundnca.checkpoint import list_pools, save_checkpoint

    for step in (10, 20, 30, 40):
        save_checkpoint(tmp_path, step, {"step": step}, keep=1, pool={"x": step} if step == 20 else None, keep_pools=1)
    assert [p.name for p in list_checkpoints(tmp_path)] == ["ckpt_00000020.pt", "ckpt_00000040.pt"]
    assert [p.name for p in list_pools(tmp_path)] == ["pool_00000020.pt"]
    assert load_checkpoint(tmp_path / "ckpt_00000020.pt")["pool"] == {"x": 20}


def test_same_seed_same_initial_nca_under_any_judge(tmp_path):
    """The cross-judge audit needs identical initial weights and pool for a given seed."""
    from soundnca.train import build_experiment

    a = build_experiment(cfg_for(tmp_path), verbose=False)
    # a randomly initialised AST consumes the global RNG while it is built; melgram does not
    b = build_experiment(cfg_for(tmp_path, "judge.name=ast", "judge.params={checkpoint: null, layers: [0, 1], "
                                 "time_mode: pad, config_overrides: {hidden_size: 32, num_hidden_layers: 2, "
                                 "num_attention_heads: 2, intermediate_size: 64}}"), verbose=False)
    for k in a.model.state_dict():
        assert torch.equal(a.model.state_dict()[k], b.model.state_dict()[k])
    assert torch.equal(a.pool.states, b.pool.states)


def test_sweep_expansion():
    import sys

    sys.path.insert(0, str(SMOKE.parents[1] / "scripts"))
    import yaml
    from sweep import expand

    sw = yaml.safe_load((SMOKE.parent / "sweeps" / "freq_x_perception.yaml").read_text())
    runs = expand(sw)
    assert len(runs) == 6 and ["nca.freq_mode=seed", "nca.perception=anisotropic"] in runs


@pytest.mark.skipif(not __import__("os").environ.get("SOUNDNCA_SLOW"), reason="downloads Vocos (54 MB)")
def test_smoke_vocos_grid_trains_and_exports_vocoded_audio(tmp_path):
    run = train(load_config(SMOKE.parent / "smoke_vocos.yaml", [f"log.out_dir={tmp_path}"]), verbose=False)
    assert (run / "export" / "texture_vocos.wav").exists() and (run / "export" / "reference_vocos.wav").exists()

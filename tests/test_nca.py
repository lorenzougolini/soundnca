import pytest
import torch

from soundnca.config import Config, NCAConfig
from soundnca.nca import SamplePool, SoundNCA, apply_damage, damage_mask, train_step


def make(**kw) -> SoundNCA:
    cfg = NCAConfig(**{"hidden_channels": 7, "update_hidden": 32, **kw})
    return SoundNCA(cfg, n_mels=24)


def randomise(m: SoundNCA, std: float = 1e-3) -> SoundNCA:
    torch.nn.init.normal_(m.fc2.weight, std=std)
    return m


@pytest.mark.parametrize("bank", ["growing", "anisotropic"])
@pytest.mark.parametrize("mode,pos", [("none", 1), ("seed", 1), ("seed", 3), ("fixed", 1), ("fixed", 3)])
def test_shape_preserving(bank, mode, pos):
    m = randomise(make(perception=bank, freq_mode=mode, freq_pos_channels=pos))
    x = m.seed(3, 40, "cpu")
    y = m(x, 5)
    assert y.shape == x.shape == (3, m.channels, 24, 40)
    assert m.to_logmel(y).shape == (3, 24, 40)


def test_zero_init_is_noop_for_500_steps():
    m = make()
    x = m.seed(2, 32, "cpu")
    with torch.no_grad():
        y = m(x, 500)
    assert torch.equal(x, y)


@pytest.mark.parametrize("bank", ["growing", "anisotropic"])
def test_stable_500_steps_no_nan(bank):
    """Untrained NCA with small random update weights: finite and bounded over 500 steps.
    (An untrained NCA with LARGE weights legitimately diverges; long-horizon stability of a
    TRAINED model is what the pool provides and scripts/stability_check.py measures.)"""
    m = randomise(make(perception=bank), std=1e-3)
    x = m.seed(2, 48, "cpu")
    with torch.no_grad():
        for _ in range(500):
            x = m.step(x)
            assert torch.isfinite(x).all()
    assert x.abs().max() < 5.0


def test_state_clip_bounds_state():
    m = randomise(make(state_clip=3.0), std=0.1)
    with torch.no_grad():
        y = m(m.seed(2, 32, "cpu"), 200)
    assert torch.isfinite(y).all() and y.abs().max() <= 3.0


@pytest.mark.parametrize("bank", ["growing", "anisotropic"])
@pytest.mark.parametrize("shift", [1, 7, 31])
def test_circular_time_padding_gives_time_shift_equivariance(bank, shift):
    """rollout(roll_t(x)) == roll_t(rollout(x)) with circular time boundary. Deterministic
    updates (fire_rate=1) so both rollouts see the same 'mask'. The frequency-position
    channel must not break this (it depends on frequency only)."""
    m = randomise(make(perception=bank, fire_rate=1.0, freq_mode="fixed"), std=0.05)
    x = m.seed(2, 40, "cpu")
    with torch.no_grad():
        a = m(torch.roll(x, shift, dims=-1), 20)
        b = torch.roll(m(x, 20), shift, dims=-1)
    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


def test_time_shift_equivariance_breaks_without_circular_padding():
    m = randomise(make(fire_rate=1.0, pad_time="zeros"), std=0.05)
    x = m.seed(1, 40, "cpu")
    with torch.no_grad():
        a = m(torch.roll(x, 5, dims=-1), 20)
        b = torch.roll(m(x, 20), 5, dims=-1)
    assert (a - b).abs().max() > 1e-4  # sanity: the test above is not vacuous


def _freq_equivariance_error(m: SoundNCA) -> float:
    """max |update(roll_f x) - roll_f update(x)| with a circular frequency boundary, i.e. does
    the RULE depend on which band a cell is in? (One step, deterministic.)"""
    x = torch.randn(1, m.channels, 24, 16)
    with torch.no_grad():
        a = m.update(torch.roll(x, 4, dims=-2))
        b = torch.roll(m.update(x), 4, dims=-2)
    return float((a - b).abs().max())


@pytest.mark.parametrize("mode,equivariant", [("none", True), ("seed", True), ("fixed", False)])
def test_freq_mode_and_frequency_equivariance_of_the_rule(mode, equivariant):
    """`seed` gives the system frequency information through the STATE only: the update rule
    itself stays frequency-equivariant (position-blind), exactly like `none`. `fixed` injects
    the coordinate at every step, so the rule is not."""
    m = randomise(make(fire_rate=1.0, freq_mode=mode, pad_freq="circular"), std=0.05)
    torch.nn.init.normal_(m.fc1.weight, std=0.5)
    err = _freq_equivariance_error(m)
    assert (err < 1e-5) if equivariant else (err > 1e-3), err


def test_seed_mode_writes_the_ramp_into_a_mutable_hidden_channel():
    m = make(freq_mode="seed", freq_pos_channels=1, seed_noise_std=0.0, seed_mode="noise")
    x = m.seed(2, 5, "cpu")
    ramp = torch.linspace(-1, 1, 24).view(24, 1).expand(24, 5)
    torch.testing.assert_close(x[:, 1], ramp.expand(2, -1, -1))
    assert torch.all(x[:, 2:] == 0) and torch.all(x[:, 0] == 0)
    assert m.fc1.in_channels == m.perception.out_channels  # nothing concatenated to perception
    fixed = make(freq_mode="fixed")
    assert fixed.fc1.in_channels == fixed.perception.out_channels + 1


def test_damage_fills():
    m = make(visible_offset=-4.0, visible_scale=8.0)
    floor = m.damage_fill("floor", 1, 3, "cpu", log_floor=-16.0)
    assert torch.all(floor[:, 0] == (-16.0 + 4.0) / 8.0) and torch.all(floor[:, 1:] == 0)
    assert torch.all(m.damage_fill("zeros", 1, 3, "cpu") == 0)
    s = m.damage_fill("seed", 1, 3, "cpu")
    assert s.shape == floor.shape and s.std() > 0


@pytest.mark.parametrize("pos", [1, 3])
def test_floor_keep_ramp_erases_texture_but_keeps_the_positional_scaffold(pos):
    m = make(freq_mode="seed", freq_pos_channels=pos, visible_offset=-4.0, visible_scale=8.0)
    state = torch.randn(2, m.channels, 24, 5)
    floor = m.damage_fill("floor", 2, 5, "cpu", log_floor=-16.0)
    keep = m.damage_fill("floor_keep_ramp", 2, 5, "cpu", log_floor=-16.0, state=state)
    r = m.ramp_channels
    assert (r.start, r.stop) == (1, 1 + pos)
    torch.testing.assert_close(keep[:, r], state[:, r])  # the state's CURRENT ramp, not the seed's
    torch.testing.assert_close(keep[:, :1], floor[:, :1])  # visible: floor
    assert torch.all(keep[:, r.stop :] == 0) and torch.all(floor[:, r] == 0)
    with pytest.raises(ValueError, match="current state"):
        m.damage_fill("floor_keep_ramp", 2, 5, "cpu", log_floor=-16.0)


@pytest.mark.parametrize("mode", ["fixed", "none"])
def test_floor_keep_ramp_equals_floor_without_ramp_channels(mode):
    """Under fixed (ramp injected every step, not in the state) and none there is nothing to
    keep: the two fills, and hence the whole recovery rollout, must coincide exactly."""
    m = randomise(make(freq_mode=mode, fire_rate=0.5), std=0.05)
    assert m.ramp_channels.stop == m.ramp_channels.start
    x = m(m.seed(2, 16, "cpu"), 8)
    mask = torch.zeros(1, 1, 24, 16, dtype=torch.bool)
    mask[..., 4:9] = True
    outs = []
    for kind in ("floor", "floor_keep_ramp"):
        fill = m.damage_fill(kind, 2, 16, "cpu", log_floor=-16.0, state=x)
        torch.manual_seed(0)
        outs.append(m(apply_damage(x, mask.expand(2, -1, -1, -1), fill), 12))
    assert torch.equal(outs[0], outs[1])


def test_gradient_checkpointing_gives_identical_gradients():
    """Checkpointed BPTT must equal plain BPTT, including stochastic fire masks (RNG state is
    restored on recompute)."""
    grads = []
    for ck in (0, 3):
        torch.manual_seed(0)
        m = randomise(make(fire_rate=0.5), std=0.05)
        x = m.seed(2, 20, "cpu")
        torch.manual_seed(123)
        y = m(x, 10, ckpt_every=ck)
        y.pow(2).mean().backward()
        grads.append([p.grad.clone() for p in m.parameters()])
    for g0, g1 in zip(*grads):
        torch.testing.assert_close(g0, g1)


def test_pool_commit_mutates_exactly_the_given_indices():
    m = make()
    pool = SamplePool(m.seed(16, 8, "cpu"), "float16")
    before = pool.states.clone()
    idx = torch.tensor([3, 11, 0])
    new = torch.full((3, m.channels, 24, 8), 0.5)
    pool.commit(idx, new, torch.tensor([1.0, 2.0, 3.0]))
    changed = (pool.states != before).flatten(1).any(dim=1).nonzero().flatten().tolist()
    assert sorted(changed) == [0, 3, 11]
    assert torch.all(pool.states[idx] == 0.5) and pool.states.dtype == torch.float16
    assert pool.losses[idx].tolist() == [1.0, 2.0, 3.0]
    assert torch.isinf(pool.losses[[1, 2, 4]]).all()
    with pytest.raises(ValueError):
        pool.commit(torch.tensor([1, 1]), new[:2], torch.zeros(2))


class _MeanObjective(torch.nn.Module):
    """Toy objective: per-sample mean of the log-mel (keeps the pool test judge-free)."""

    last_terms: dict = {}

    def forward(self, logmel):
        return (logmel.mean(dim=(1, 2)) + 4.0).pow(2)


def test_train_step_writes_back_to_sampled_indices_after_sorting():
    """train_step sorts the batch by stored loss; the write-back must still go to the pool
    slots each state came from (a classic bug: sorting x but not idx)."""
    cfg = Config()
    cfg.nca = NCAConfig(hidden_channels=3, update_hidden=8, fire_rate=1.0)
    cfg.pool.batch_size, cfg.pool.replace_worst, cfg.pool.damage_n = 4, 0, 0
    cfg.train.rollout_min = cfg.train.rollout_max = 1
    cfg.train.amp = False
    m = SoundNCA(cfg.nca, 8)
    # tag each pool entry with a unique constant so we can see where it went
    states = torch.arange(10, dtype=torch.float32).view(10, 1, 1, 1).expand(10, m.channels, 8, 6).clone() / 10
    pool = SamplePool(states, "float32")
    pool.losses = torch.tensor([5.0, 1.0, 9.0, 3.0, 7.0, 2.0, 8.0, 4.0, 6.0, 0.5])
    chosen = torch.tensor([1, 6, 3, 9])
    pool.sample = lambda b, g: chosen  # deterministic sample
    opt = torch.optim.SGD(m.parameters(), lr=0.0)  # zero-init fc2 + lr 0: rollout is identity
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    before = pool.states.clone()
    train_step(m, pool, _MeanObjective(), opt, scaler, cfg, 0, torch.Generator().manual_seed(0))
    torch.testing.assert_close(pool.states, before)  # identity dynamics: same values, same slots
    untouched = [i for i in range(10) if i not in chosen.tolist()]
    assert torch.isfinite(pool.losses[chosen]).all()
    assert pool.losses[untouched].tolist() == [5.0, 9.0, 7.0, 2.0, 4.0, 6.0]
    # each chosen slot's new loss is the loss of ITS OWN state (value i/10 in every cell)
    for i in chosen.tolist():
        lm = (i / 10) * cfg.nca.visible_scale + cfg.nca.visible_offset
        assert abs(pool.losses[i].item() - (lm + 4.0) ** 2) < 1e-4


def test_train_step_replaces_worst_and_damages_best():
    cfg = Config()
    cfg.nca = NCAConfig(hidden_channels=3, update_hidden=8, fire_rate=1.0, seed_mode="zeros", seed_visible_value=-0.5)
    cfg.pool.batch_size, cfg.pool.replace_worst, cfg.pool.damage_n, cfg.pool.damage_start_step = 4, 1, 1, 0
    cfg.pool.damage_fill = "zeros"
    cfg.train.rollout_min = cfg.train.rollout_max = 1
    cfg.train.amp = False
    m = SoundNCA(cfg.nca, 8)
    pool = SamplePool(torch.ones(6, m.channels, 8, 10), "float32")
    pool.losses = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    pool.sample = lambda b, g: torch.tensor([0, 2, 4, 5])
    opt = torch.optim.SGD(m.parameters(), lr=0.0)
    train_step(m, pool, _MeanObjective(), opt, torch.amp.GradScaler("cpu", enabled=False), cfg, 0, torch.Generator().manual_seed(0))
    assert torch.all(pool.states[5, 0] == -0.5)  # worst (loss 6) re-seeded
    assert (pool.states[0] == 0).any() and (pool.states[0] == 1).any()  # best (loss 1) partly damaged
    assert torch.all(pool.states[[2, 4]] == 1)  # others untouched by seed/damage
    assert torch.all(pool.states[[1, 3]] == 1)  # not sampled


def test_damage_mask_extent():
    cfg = Config().pool
    g = torch.Generator().manual_seed(0)
    m = damage_mask(64, 32, 100, cfg, g, "cpu")
    assert m.shape == (64, 1, 32, 100)
    frac = m.float().mean(dim=(1, 2, 3))
    assert (frac > 0).all() and (frac <= max(cfg.damage_time_max_frac, cfg.damage_freq_max_frac) + 1e-6).all()

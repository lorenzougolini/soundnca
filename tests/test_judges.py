import pytest
import torch

from soundnca.audio import MelSpec, SyntheticTexture, wave_to_logmel
from soundnca.judges import JudgeAdapter, MelConventionError, MelTensor, build_judge
from soundnca.judges.ast_judge import AST_MEL_SPEC, ASTJudge, _layers
from soundnca.losses import TextureObjective, compute_target_stats

from .conftest import TINY_AST, slow

GRID = MelSpec()
T = 256


@pytest.fixture(scope="module")
def logmel():
    w = SyntheticTexture(seconds=3.0).load("synthetic-0", 16000)
    return wave_to_logmel(w, GRID)[..., :T].repeat(2, 1, 1)  # [2, 128, 256]


def tiny_ast(mode="crop_posemb"):
    return ASTJudge(checkpoint=None, config_overrides=TINY_AST, layers=(0, 1, 2), time_mode=mode, n_frames=T).freeze()


def judges():
    return {
        "melgram": build_judge("melgram", {}, GRID),
        "mcdermott": build_judge("mcdermott", {}, GRID),
        "ast_tile": tiny_ast("tile"),
        "ast_pad": tiny_ast("pad"),
        "ast_crop_posemb": tiny_ast("crop_posemb"),
    }


@pytest.mark.parametrize("name", list(judges().keys()))
def test_adapter_produces_documented_model_input_shape(name, logmel):
    judge = judges()[name]
    adapter = JudgeAdapter(GRID, judge)
    x = adapter(MelTensor(logmel, GRID))
    assert x.spec == judge.mel_spec
    inp = judge.model_input(x)
    assert tuple(inp.shape) == judge.model_input_shape(2, T)
    if name.startswith("ast"):
        # AST documents [B, time, freq]; tile/pad -> 1024 frames, crop_posemb -> grid length
        assert inp.shape[-1] == 128
        assert inp.shape[1] == (T if name == "ast_crop_posemb" else 1024)


@pytest.mark.parametrize("name", list(judges().keys()))
def test_stats_and_embed_are_differentiable(name, logmel):
    judge = judges()[name]
    adapter = JudgeAdapter(GRID, judge)
    x = logmel.clone().requires_grad_(True)
    stats = judge.texture_stats(adapter(MelTensor(x, GRID)))
    assert all(s.shape[0] == 2 and torch.isfinite(s).all() for s in stats)
    assert len(stats) == len(judge.stat_weights()) == len(judge.stat_names())
    sum(s.float().pow(2).mean() for s in stats).backward()
    assert x.grad is not None and x.grad.abs().sum() > 0
    e = judge.embed(adapter(MelTensor(logmel, GRID)))
    assert e.dim() == 2 and e.shape[0] == 2


def test_ast_spec_is_the_grid_default():
    assert AST_MEL_SPEC == GRID, "base config must match AST's front end so no remap is needed"


def test_ast_manual_layer_loop_matches_hf_forward(logmel):
    """We run AST block-by-block to collect hidden states; guard against transformers API
    drift by checking it reproduces the library's own forward."""
    j = tiny_ast("tile")
    inp = j.model_input(JudgeAdapter(GRID, j)(MelTensor(logmel, GRID)))
    hs = j._hidden_states(inp, len(_layers(j.model)) - 1)
    ours = j.model.layernorm(hs[-1])
    theirs = j.model(input_values=inp).last_hidden_state
    torch.testing.assert_close(ours, theirs, atol=1e-5, rtol=1e-4)


def test_ast_normalisation_matches_hf_feature_extractor():
    transformers = pytest.importorskip("transformers")
    w = SyntheticTexture(seconds=10.24).load("synthetic-0", 16000)
    fe = transformers.ASTFeatureExtractor()
    ref = fe(w.numpy(), sampling_rate=16000, return_tensors="pt")["input_values"]  # [1, 1024, 128]
    lm = wave_to_logmel(w, GRID)  # 1022 frames
    j = tiny_ast("pad")
    inp = j.model_input(JudgeAdapter(GRID, j)(MelTensor(lm, GRID)))
    torch.testing.assert_close(inp, ref, atol=2e-3, rtol=0)


def test_mismatched_grid_convention_raises():
    grid80 = MelSpec(n_mels=80)
    with pytest.raises(MelConventionError, match="n_mels"):
        JudgeAdapter(grid80, tiny_ast())


def test_mel_remap_when_explicitly_allowed():
    grid80 = MelSpec(n_mels=80)
    w = SyntheticTexture(seconds=3.0).load("synthetic-0", 16000)
    lm80 = wave_to_logmel(w, grid80)[..., :T]
    j = tiny_ast()
    out = JudgeAdapter(grid80, j, allow_mel_remap=True)(MelTensor(lm80, grid80))
    assert out.spec == j.mel_spec and out.data.shape == (1, 128, T)
    # remapped 80->128 should be close to the true 128-band analysis in non-empty, loud bands
    true = wave_to_logmel(w, GRID)[..., :T]
    loud = true > true.max() - 6.0
    assert (out.data - true)[loud].abs().median() < 1.0  # ln units (~4 dB)


def test_frame_rate_mismatch_is_refused_even_with_remap():
    with pytest.raises(MelConventionError, match="frame rate"):
        JudgeAdapter(MelSpec(hop_length=320), tiny_ast(), allow_mel_remap=True)


def test_judge_refuses_bare_tensor_and_wrong_spec(logmel):
    j = build_judge("melgram", {}, GRID)
    with pytest.raises(MelConventionError):
        j.texture_stats(logmel)
    with pytest.raises(MelConventionError):
        j.texture_stats(MelTensor(logmel, MelSpec(floor=1e-10)))


def test_db_values_labelled_as_ln_are_caught(logmel):
    """The classic silent bug: dB-valued features passed where ln-power is expected."""
    j = build_judge("melgram", {}, GRID)
    db_values = logmel * (10.0 / 2.302585) - 30.0  # dB, with a typical reference offset
    with pytest.raises(MelConventionError, match="implausible"):
        j.texture_stats(MelTensor(db_values, GRID))


def test_unfloored_input_refused_but_adapter_floors_with_straight_through(logmel):
    j = build_judge("melgram", {}, GRID)
    low = logmel.clone()
    low[..., :5] = GRID.log_floor - 3.0
    with pytest.raises(MelConventionError, match="floor"):
        j.texture_stats(MelTensor(low, GRID))
    x = low.clone().requires_grad_(True)
    out = JudgeAdapter(GRID, j)(MelTensor(x, GRID))
    assert out.data.min() >= GRID.log_floor - 1e-6
    out.data.sum().backward()
    assert torch.all(x.grad == 1.0)  # identity gradient through the floor


def test_texture_objective_is_zero_at_the_target(logmel):
    j = build_judge("melgram", {}, GRID)
    a = JudgeAdapter(GRID, j)
    tgt = compute_target_stats(j, a, logmel[:1], GRID)
    obj = TextureObjective(j, a, tgt, GRID)
    assert obj(logmel[:1]).item() < 1e-10
    assert obj(logmel[:1] + 0.5).item() > 1e-4


def test_ast_default_time_mode_is_crop_posemb_and_tile_wants_loops():
    import inspect

    assert inspect.signature(ASTJudge).parameters["time_mode"].default == "crop_posemb"
    assert not tiny_ast("crop_posemb").wants_loop_reference
    assert tiny_ast("tile").wants_loop_reference
    assert build_judge("melgram", {}, GRID).wants_loop_reference  # circular lags


# ---- waveform judges through the shared vocoder ----------------------------------------

from soundnca.audio import VOCOS24K  # noqa: E402
from soundnca.judges import grid_samples  # noqa: E402
from soundnca.vocoder import Vocos  # noqa: E402

from .conftest import TINY_PANNS, TINY_VOCOS  # noqa: E402

VT = 240  # vocos24k grid frames


@pytest.fixture(scope="module")
def vocos():
    torch.manual_seed(0)
    return Vocos(**TINY_VOCOS)


def test_wave_judge_without_vocoder_is_refused():
    j = build_judge("panns", TINY_PANNS, VOCOS24K, n_frames=VT)
    with pytest.raises(MelConventionError, match="vocoder"):
        JudgeAdapter(VOCOS24K, j)


def test_wave_judge_on_a_grid_that_is_not_the_vocoder_convention_is_refused(vocos):
    j = build_judge("panns", TINY_PANNS, GRID, n_frames=T)
    with pytest.raises(MelConventionError, match="no mel conversion"):
        JudgeAdapter(GRID, j, vocoder=vocos)


def test_adapter_vocoder_path_delivers_one_period_at_the_judge_rate(vocos):
    j = build_judge("panns", TINY_PANNS, VOCOS24K, n_frames=VT)
    a = JudgeAdapter(VOCOS24K, j, vocoder=vocos)
    lm = (torch.randn(2, 100, VT) - 2.0).requires_grad_(True)
    w = a(MelTensor(lm, VOCOS24K))
    assert w.sample_rate == 32000 and w.periodic and w.data.shape == (2, grid_samples(VOCOS24K, VT, 32000)) == (2, 81920)
    assert tuple(j.model_input(w).shape) == j.model_input_shape(2, 81920) == (2, 1, 256, 64)
    sum(s.sum() for s in j.texture_stats(w)).backward()
    assert lm.grad is not None and lm.grad.abs().sum() > 0


def test_ast_wave_path_sees_the_stage1_token_geometry(vocos):
    """vocos24k at 240 frames = 40960 samples at 16 kHz = exactly 256 circular Kaldi frames."""
    j = build_judge("ast_wave", {"checkpoint": None, "config_overrides": TINY_AST, "layers": (0, 1, 2)}, VOCOS24K, n_frames=VT)
    a = JudgeAdapter(VOCOS24K, j, vocoder=vocos)
    w = a(MelTensor(torch.randn(1, 100, VT) - 2.0, VOCOS24K))
    assert w.data.shape == (1, 40960)
    assert tuple(j.model_input(w).shape) == j.model_input_shape(1) == (1, 256, 128)
    with pytest.raises(ValueError, match="periodic"):
        j.model_input(type(w)(w.data, 16000, periodic=False))


def test_grid_length_must_exist_at_every_judge_rate():
    with pytest.raises(ValueError, match="multiple of 15"):
        grid_samples(VOCOS24K, 256, 16000)  # 65536 * 2/3 samples
    assert grid_samples(VOCOS24K, 240, 48000) == 122880


def test_mel_judges_work_on_the_vocos_grid():
    lm = torch.randn(2, 100, VT) - 1.0
    for name in ("melgram", "mcdermott"):
        j = build_judge(name, {}, VOCOS24K, n_frames=VT, norm=(-0.0132, 3.981))
        stats = j.texture_stats(JudgeAdapter(VOCOS24K, j)(MelTensor(lm, VOCOS24K)))
        assert all(torch.isfinite(s).all() for s in stats)


def test_mel_remap_across_power_and_magnitude_is_refused():
    with pytest.raises(MelConventionError):
        JudgeAdapter(MelSpec(power=1.0), tiny_ast(), allow_mel_remap=True)


@slow
def test_pretrained_ast_loads_and_matches_shapes(logmel):
    j = build_judge("ast", {"time_mode": "tile"}, GRID, n_frames=T)
    x = JudgeAdapter(GRID, j)(MelTensor(logmel, GRID))
    assert tuple(j.model_input(x).shape) == (2, 1024, 128)
    stats = j.texture_stats(x)
    assert [tuple(s.shape) for s in stats] == [(2, 768, 768)] * 6

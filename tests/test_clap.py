"""CLAP: the torch front end must reproduce the HF ClapFeatureExtractor (which is numpy and
therefore not differentiable), exactly as tests/test_audio.py pins the Kaldi front end.
Measured on 10 s of ESC-50 rain: max 3.6e-3 dB, mean 5.9e-5 dB (dB range -95 .. +12)."""

import numpy as np
import pytest
import torch

from soundnca.audio import MelTransform, SyntheticTexture
from soundnca.judges.base import WaveTensor
from soundnca.judges.clap_judge import CLAP_MEL_SPEC, CLAPJudge

from .conftest import TINY_CLAP, slow


@pytest.fixture(scope="module")
def tiny():
    return CLAPJudge(checkpoint=None, config_overrides=TINY_CLAP)


@pytest.fixture(scope="module")
def clip10():
    return SyntheticTexture(seconds=10.0).load("x", 48000)


def hf_extractor():
    transformers = pytest.importorskip("transformers")
    # = laion/clap-htsat-unfused preprocessor_config.json
    return transformers.ClapFeatureExtractor(feature_size=64, sampling_rate=48000, hop_length=480, max_length_s=10,
                                             fft_window_size=1024, frequency_min=50, frequency_max=14000,
                                             truncation="rand_trunc", padding="repeatpad")


def test_hf_clap_extractor_is_not_differentiable(clip10):
    """The reason the front end is re-implemented: HF returns numpy-computed features."""
    out = hf_extractor()(clip10.numpy(), sampling_rate=48000, return_tensors="pt")["input_features"]
    assert not out.requires_grad and out.grad_fn is None


def test_torch_frontend_matches_hf_clap_feature_extractor(clip10):
    ref = hf_extractor()(clip10.numpy(), sampling_rate=48000, return_tensors="pt")["input_features"][0, 0]  # [1001, 64]
    ours = MelTransform(CLAP_MEL_SPEC)(clip10[None])[0].T
    assert ours.shape == ref.shape == (1001, 64)
    d = (ours - ref).abs()
    assert d.max() < 0.02 and d.mean() < 1e-3, (d.max(), d.mean())  # dB


def test_model_input_shape_and_differentiability(tiny):
    x = (0.1 * torch.randn(2, 122880)).requires_grad_(True)
    w = WaveTensor(x, 48000, periodic=True)
    assert tuple(tiny.model_input(w).shape) == tiny.model_input_shape(2) == (2, 1, 1001, 64)
    stats = tiny.texture_stats(w)
    assert len(stats) == len(tiny.stat_weights()) == 4
    sum(s.sum() for s in stats).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    e = tiny.embed(WaveTensor(x.detach(), 48000, periodic=True))
    torch.testing.assert_close(e.norm(dim=-1), torch.ones(2))


def test_loop_mode_tiles_seamlessly_and_refuses_ordinary_crops(tiny):
    x = torch.randn(1, 122880) * 0.1
    with pytest.raises(ValueError, match="periodic"):
        tiny.model_input(WaveTensor(x, 48000, periodic=False))
    filled = tiny.fill_to_length(WaveTensor(x, 48000, periodic=True))
    assert filled.shape[-1] == 480000
    torch.testing.assert_close(filled[:, 122880:245760], x)  # exact repetition, no gap


def test_pad_mode_accepts_crops_and_zero_pads(tiny):
    j = CLAPJudge(checkpoint=None, config_overrides=TINY_CLAP, time_mode="pad")
    x = torch.randn(1, 122880) * 0.1
    filled = j.fill_to_length(WaveTensor(x, 48000))
    assert filled.shape[-1] == 480000 and filled[:, 122880:].abs().max() == 0


def test_wrong_rate_refused(tiny):
    from soundnca.judges.base import MelConventionError

    with pytest.raises(MelConventionError, match="48000"):
        tiny.embed(WaveTensor(torch.randn(1, 81920), 32000, periodic=True))


@slow
def test_pretrained_clap_matches_hf_pipeline_and_has_text(clip10):
    j = CLAPJudge()
    with torch.no_grad():
        feats = hf_extractor()(clip10.numpy(), sampling_rate=48000, return_tensors="pt")["input_features"]
        e_hf = j.model.get_audio_features(input_features=feats).pooler_output
        e = j.embed(WaveTensor(clip10[None], 48000, periodic=True))
        assert torch.nn.functional.cosine_similarity(e, e_hf).item() > 0.9999
        t = j.text_embed(["rain", "wind"])
    assert t.shape == (2, 512) and np.allclose(t.norm(dim=-1).numpy(), 1.0, atol=1e-5)

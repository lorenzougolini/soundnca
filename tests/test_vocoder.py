import pytest
import torch

from soundnca.audio import KALDI16K, VOCOS24K, SyntheticTexture, mel_filterbank, wave_to_logmel
from soundnca.config import load_config
from soundnca.judges.base import MelConventionError, MelTensor
from soundnca.vocoder import Vocos
from pathlib import Path

from .conftest import TINY_VOCOS, slow

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    v = Vocos(**TINY_VOCOS)
    for p in v.parameters():  # random but non-degenerate weights
        torch.nn.init.normal_(p, std=0.05)
    return v


def test_vocos_grid_config_is_exactly_the_vocoder_convention():
    from soundnca.audio import MelSpec

    cfg = load_config(CONFIGS / "vocos" / "clap_rain.yaml")
    assert MelSpec.from_config(cfg.mel) == VOCOS24K


def test_vocos_filterbank_matches_torchaudio_htk_convention():
    """torchaudio's MelScale default (htk, no norm) == transformers mel_filter_bank(htk, None)."""
    from transformers.audio_utils import mel_filter_bank

    ref = mel_filter_bank(num_frequency_bins=513, num_mel_filters=100, min_frequency=0.0, max_frequency=12000.0,
                          sampling_rate=24000, norm=None, mel_scale="htk")
    torch.testing.assert_close(mel_filterbank(VOCOS24K), torch.from_numpy(ref).float().T, atol=1e-5, rtol=0)


def test_circular_synthesis_is_a_seamless_loop(tiny):
    """Vocoding the circular grid must give exactly one period of the vocoded tiled grid."""
    lm = torch.randn(2, 100, 30) - 2.0
    one = tiny(lm, circular=True)
    assert one.shape == (2, 30 * 256)
    big = tiny(lm.repeat(1, 1, 3), circular=False)
    torch.testing.assert_close(one, big[:, 30 * 256 : 60 * 256], atol=1e-5, rtol=1e-4)


def test_vocos_is_differentiable_and_fp32_at_the_istft(tiny):
    lm = (torch.randn(1, 100, 20) - 2.0).requires_grad_(True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        w = tiny(lm)
    assert w.dtype == torch.float32  # head runs with autocast disabled
    w.pow(2).mean().backward()
    assert torch.isfinite(lm.grad).all() and lm.grad.abs().sum() > 0


def test_vocos_refuses_any_other_convention(tiny):
    with pytest.raises(MelConventionError):
        tiny.mel_to_wave(MelTensor(torch.randn(1, 128, 20), KALDI16K))
    out = tiny.mel_to_wave(MelTensor(torch.randn(1, 100, 20) - 2, VOCOS24K))
    assert out.periodic and out.sample_rate == 24000


def test_receptive_field_guard():
    with pytest.raises(ValueError, match="receptive"):
        Vocos(**{**TINY_VOCOS, "circular_pad": 4})


@slow
def test_pretrained_vocos_resynthesis_quality():
    """Loads the pinned checkpoint (its stored filterbank/window are checked against VOCOS24K
    at load time) and resynthesises a loop: mel error of the re-analysed output < 3 dB
    (measured 1.7 dB mean on the synthetic texture)."""
    v = Vocos()
    w = SyntheticTexture(seconds=3.0).load("x", 24000)[: 240 * 256]
    lm = wave_to_logmel(w[None], VOCOS24K, circular=True)
    with torch.no_grad():
        y = v.mel_to_wave(MelTensor(lm, VOCOS24K))
    lm2 = wave_to_logmel(y.data, VOCOS24K, circular=True)
    loud = lm > lm.max() - 10
    err_db = (lm2 - lm)[loud].abs().mean() * 20 / 2.302585  # ln-magnitude -> dB
    assert err_db < 3.0, err_db

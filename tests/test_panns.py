import pytest
import torch

from soundnca.audio import MelTransform, SyntheticTexture, mel_filterbank
from soundnca.judges.base import WaveTensor
from soundnca.judges.panns_judge import PANNS_MEL_SPEC, PANNsJudge

from .conftest import TINY_PANNS, slow


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    return PANNsJudge(**TINY_PANNS)


def test_frontend_matches_librosa_convention_via_transformers():
    """CNN14's torchlibrosa front end = librosa slaney mels + 10log10(max(x,1e-10)), centred
    reflect STFT, periodic Hann. transformers.audio_utils implements the same conventions in
    numpy; we match it (and, in the slow test, the kernels stored in the checkpoint)."""
    from transformers.audio_utils import mel_filter_bank, spectrogram, window_function

    fb = mel_filter_bank(num_frequency_bins=513, num_mel_filters=64, min_frequency=50.0, max_frequency=14000.0,
                         sampling_rate=32000, norm="slaney", mel_scale="slaney")
    torch.testing.assert_close(mel_filterbank(PANNS_MEL_SPEC), torch.from_numpy(fb).float().T, atol=1e-6, rtol=0)
    w = SyntheticTexture(seconds=2.0).load("x", 32000)
    ref = spectrogram(w.numpy(), window_function(1024, "hann"), frame_length=1024, hop_length=320, power=2.0,
                      mel_filters=fb, log_mel="dB", mel_floor=1e-10)
    ours = MelTransform(PANNS_MEL_SPEC)(w[None])[0]
    assert ours.shape == ref.shape
    assert (ours - torch.from_numpy(ref)).abs().max() < 0.02


def test_stats_shapes_and_gradients(tiny):
    x = (0.1 * torch.randn(2, 81920)).requires_grad_(True)
    w = WaveTensor(x, 32000, periodic=True)
    assert tuple(tiny.model_input(w).shape) == tiny.model_input_shape(2, 81920) == (2, 1, 256, 64)
    stats = tiny.texture_stats(w)
    assert [s.shape[-1] for s in stats] == [4, 8, 8, 16, 16]
    sum(s.sum() for s in stats).backward()
    assert x.grad.abs().sum() > 0
    assert tiny.embed(WaveTensor(x.detach(), 32000, periodic=True)).shape == (2, 32)


def test_periodic_input_is_analysed_as_a_torus_in_time(tiny):
    """With periodic input (circular STFT + circular time padding in every conv), rotating
    the loop by a multiple of the total downsampling (32 frames = 10240 samples) leaves every
    Gram unchanged. Non-periodic analysis does not have this property."""
    x = 0.1 * torch.randn(1, 81920)
    rolled = torch.roll(x, 10240, dims=-1)
    with torch.no_grad():
        a = tiny.texture_stats(WaveTensor(x, 32000, periodic=True))
        b = tiny.texture_stats(WaveTensor(rolled, 32000, periodic=True))
        for s, t in zip(a, b):
            torch.testing.assert_close(s, t, atol=1e-5, rtol=1e-4)
        c = tiny.texture_stats(WaveTensor(x, 32000))
        d = tiny.texture_stats(WaveTensor(rolled, 32000))
    assert max((s - t).abs().max() for s, t in zip(c, d)) > 1e-5


@slow
def test_pretrained_cnn14_loads_with_matching_frontend():
    j = PANNsJudge()  # downloads 327 MB once, verifies md5 and the stored STFT/mel kernels
    w = SyntheticTexture(seconds=2.56).load("x", 32000)[:81920]
    with torch.no_grad():
        p = j.clipwise(WaveTensor(w[None], 32000, periodic=True))
    assert p.shape == (1, 527) and torch.isfinite(p).all()

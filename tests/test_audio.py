import math

import numpy as np
import pytest
import torch

from soundnca.audio import (
    KALDI16K,
    VOCOS24K,
    MelSpec,
    make_loop,
    reference_loops,
    SyntheticTexture,
    empty_mel_bins,
    log_to_power,
    logmel_to_wave,
    mel_filterbank,
    mel_to_linear_power,
    power_to_log,
    reference_crops,
    wave_to_logmel,
)

DB = 10.0 / math.log(10.0)  # ln-power -> dB


@pytest.fixture(scope="module")
def clip():
    return SyntheticTexture(seconds=2.0).load("synthetic-0", 16000)


def test_kaldi_frontend_matches_hf_ast_feature_extractor(clip):
    """Our MelTransform with the default spec must reproduce exactly what the HF AST
    checkpoint was trained on. This is the core 'no silent mel mismatch' guarantee."""
    transformers = pytest.importorskip("transformers")
    fe = transformers.ASTFeatureExtractor(do_normalize=False)
    ref = fe(clip.numpy(), sampling_rate=16000, return_tensors="pt")["input_values"][0]  # [1024, 128]
    ours = wave_to_logmel(clip, MelSpec())[0]  # [128, T]
    t = ours.shape[-1]
    assert ref.shape[-1] == ours.shape[0] == 128
    np.testing.assert_allclose(ours.T.numpy(), ref[:t].numpy(), atol=5e-3)


def test_kaldi_empty_bins_are_reproduced():
    """128 kaldi-mels at n_fft=512 leave an empty low band; AST's inputs have it too."""
    spec = MelSpec()
    assert empty_mel_bins(spec) != []
    with pytest.raises(ValueError):
        mel_filterbank(MelSpec(mel_scale="htk", n_mels=256))


@pytest.mark.parametrize("scale", ["kaldi", "htk", "slaney"])
def test_mel_inverse_roundtrip_in_mel_domain(clip, scale):
    """NNLS un-mel followed by the filterbank reproduces the log-mel.

    Accurate (< 1 dB per band at 100 NNLS iterations) everywhere except possibly a few of the LOWEST bands: at
    n_fft=512 several low slaney filters share the same 2-3 FFT bins (more filters than bins),
    so no non-negative inverse exists there (measured: one band at ~6.8 dB, not improved by
    10x more iterations). Irrelevant for listening; documented rather than hidden in a mean."""
    spec = MelSpec(mel_scale=scale, n_mels=80 if scale != "kaldi" else 128)
    lm = wave_to_logmel(clip, spec)
    lin = mel_to_linear_power(log_to_power(lm, spec), spec)
    lm2 = power_to_log(mel_filterbank(spec) @ lin, spec)
    band_err_db = ((lm2 - lm).abs() * DB)[0].mean(dim=1)
    bad = (band_err_db > 1.0).nonzero().flatten().tolist()
    assert len(bad) <= 2 and all(b < spec.n_mels // 10 for b in bad), (bad, band_err_db[bad])


def test_waveform_roundtrip_error(clip):
    """wave -> log-mel -> Griffin-Lim -> log-mel. Phase is lost, so this is a bound on the
    listening path, not an identity. Measured at 32 iters: ~1.5 dB mean / ~0.7 dB median on
    bins within 60 dB of the peak. Thresholds leave margin."""
    spec = MelSpec()
    lm = wave_to_logmel(clip, spec)
    w2 = logmel_to_wave(lm, spec, n_iter=32)
    lm2 = wave_to_logmel(w2, spec)
    assert lm2.shape[-1] == lm.shape[-1], "inverse must preserve the frame count"
    mask = lm > lm.max() - 60 / DB
    err_db = ((lm2 - lm).abs() * DB)[mask]
    assert err_db.mean() < 2.5, err_db.mean()
    assert err_db.median() < 1.5, err_db.median()


def test_db_and_ln_conventions_agree(clip):
    ln = wave_to_logmel(clip, MelSpec(log="ln"))
    db = wave_to_logmel(clip, MelSpec(log="db"))
    np.testing.assert_allclose((ln * DB).numpy(), db.numpy(), rtol=1e-4, atol=1e-3)


def test_melspec_equality_is_exact():
    a, b = MelSpec(), MelSpec(n_mels=80)
    assert a == MelSpec()
    assert a != b and a.diff(b) == {"n_mels": (128, 80)}


def test_reference_crops_drop_silence(clip):
    spec = MelSpec()
    wave = torch.cat([clip, torch.zeros_like(clip)])  # second half digital silence (ESC-50 padding)
    lm = wave_to_logmel(wave, spec)[0]
    crops = reference_crops(lm, 64, 16, spec, silence_db=30.0)
    all_crops = reference_crops(lm, 64, 16, spec, silence_db=1e9)  # nothing dropped
    silent = [bool((c <= spec.log_floor + 1e-3).all()) for c in all_crops]
    assert any(silent), "test clip should contain fully silent crops"
    assert len(crops) == len(all_crops) - sum(silent)
    assert not any(bool((c <= spec.log_floor + 1e-3).all()) for c in crops)


@pytest.mark.parametrize("spec,t", [(KALDI16K, 64), (VOCOS24K, 60)])
def test_circular_framing_equals_the_middle_of_a_tiling(spec, t):
    """A loop analysed circularly gives exactly the frames a long tiling of it would."""
    w = torch.randn(t * spec.hop_length)
    c = wave_to_logmel(w, spec, circular=True)
    assert c.shape[-1] == t
    big = wave_to_logmel(w.repeat(3), spec)
    torch.testing.assert_close(c, big[..., t : 2 * t], atol=1e-4, rtol=1e-4)


def test_make_loop_is_seamless_and_level_preserving():
    """Equal-power crossfade: the wrap-around step of a loop is as small as an ordinary step,
    while naively tiling the same crop jumps; level of noise is preserved."""
    sr, period, xf = 16000, 16000, 2000
    t = torch.arange(3 * sr) / sr
    x = torch.sin(2 * math.pi * 3.3 * t)  # 3.3 Hz: a crop of 1 s does not loop by itself
    loop = make_loop(x, period, xf, start=1234)
    seam = (loop[0] - loop[-1]).abs()
    typical = (loop[1:] - loop[:-1]).abs().max()
    naive_seam = (x[1234] - x[1234 + period - 1]).abs()
    assert seam <= 1.5 * typical and naive_seam > 20 * typical
    noise = torch.randn(5 * sr)
    nl = make_loop(noise, period, xf)
    assert abs(nl[:xf].pow(2).mean() / noise[:period].pow(2).mean() - 1) < 0.15


def test_reference_loops_are_circular_logmels_of_the_loops(clip):
    spec = KALDI16K
    loops, lm = reference_loops(clip, spec, 64, 4, 0.1, 30.0)
    assert loops.shape[-1] == 64 * 160 and lm.shape[1:] == (128, 64)
    torch.testing.assert_close(lm, wave_to_logmel(loops, spec, circular=True))


def test_power_domain_helpers():
    x = torch.tensor([1.0, -2.0])
    torch.testing.assert_close(VOCOS24K.to_log_power(x), 2 * x)  # ln magnitude -> ln power
    torch.testing.assert_close(KALDI16K.to_log_power(x), x)
    db = MelSpec(log="db")
    torch.testing.assert_close(db.to_log_power(torch.tensor([10.0])), torch.tensor([math.log(10.0)]))

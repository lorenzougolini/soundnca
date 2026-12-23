"""The differentiable resampler must equal scipy.signal.resample_poly (the reference
implementation it re-derives) and carry gradients. Tolerance: 1e-5 absolute on unit-variance
noise, i.e. float32 rounding (measured max 8.7e-7 for 24k -> 16/32/48k)."""

import numpy as np
import pytest
import torch
from scipy.signal import resample_poly

from soundnca.resample import Resampler

RATES = [16000, 32000, 48000]


@pytest.mark.parametrize("sr_out", RATES)
@pytest.mark.parametrize("n", [61440, 1001, 37])
def test_matches_scipy_resample_poly(sr_out, n):
    r = Resampler(24000, sr_out)
    x = np.random.default_rng(0).standard_normal((2, n))
    ref = resample_poly(x, r.up, r.down, axis=-1)
    ours = r(torch.from_numpy(x).float()).double().numpy()
    assert ours.shape == ref.shape
    np.testing.assert_allclose(ours, ref, atol=1e-5, rtol=0)


@pytest.mark.parametrize("sr_out", RATES)
def test_circular_mode_is_one_period_of_the_resampled_loop(sr_out):
    """pad='circular' on one period == the middle period of scipy on a 5x tiled signal."""
    r = Resampler(24000, sr_out)
    n = 61440
    x = np.random.default_rng(1).standard_normal(n)
    big = resample_poly(np.tile(x, 5), r.up, r.down)
    no = r.out_len(n, "circular")
    ours = r(torch.from_numpy(x).float()[None], pad="circular")[0].double().numpy()
    np.testing.assert_allclose(ours, big[2 * no : 3 * no], atol=1e-5, rtol=0)


def test_circular_refuses_a_period_that_does_not_exist_at_the_output_rate():
    with pytest.raises(ValueError, match="integral"):
        Resampler(24000, 16000)(torch.randn(1, 65536), pad="circular")  # 65536 * 2/3 is not an integer


@pytest.mark.parametrize("pad", ["constant", "circular"])
def test_gradients_flow_and_are_the_adjoint(pad):
    """The resampler is linear, so <grad, d> must equal f(x + d) - f(x) for any direction d."""
    r = Resampler(24000, 16000)
    x = torch.randn(1, 3072, requires_grad=True)
    w = torch.randn(1, r.out_len(3072, pad))
    loss = (r(x, pad=pad) * w).sum()
    loss.backward()
    assert x.grad is not None and x.grad.abs().sum() > 0
    d = torch.randn_like(x)
    with torch.no_grad():
        delta = (r(x + d, pad=pad) * w).sum() - loss
    torch.testing.assert_close((x.grad * d).sum(), delta, rtol=1e-3, atol=1e-3)


def test_identity_rate_is_a_no_op():
    x = torch.randn(2, 100)
    assert torch.equal(Resampler(24000, 24000)(x), x)

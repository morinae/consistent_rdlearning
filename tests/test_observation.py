"""
Tests for the observation operators K^m and their right inverses.

Properties checked:
  - each lift is a right inverse: K(lift(y)) == y to machine precision, which
    is what makes the warm-up initialisation data-consistent.
  - the lift maps into the reference grid (shape (L, T, N, nx)).
  - the Fourier lift is idempotent (it is an orthogonal projection).
  - the subsample lift refuses configurations that would need extrapolation.
  - subsample_lift is not the piecewise-linear interpolant (that variant is
    rejected in observation.py for its pathological fine-grid Laplacian).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.observation import (  # noqa: E402
    identity_K, subsample_K, fourier_truncate_K,
    identity_lift, subsample_lift, fourier_lift,
)

NX = 129
STRIDE = 2
MODES = 16
SHAPE = (2, 5, 3, NX)  # (L, T, N, X), as in the experiments


def _rand(shape=SHAPE):
    g = torch.Generator().manual_seed(0)
    return torch.rand(shape, generator=g, dtype=torch.float64)


def _cases():
    """(name, K, lift, observation y in the range of K)."""
    u = _rand()
    return [
        ("identity", identity_K, identity_lift, u),
        ("subsample", subsample_K(STRIDE), subsample_lift(STRIDE, NX),
         subsample_K(STRIDE)(u)),
        ("fourier", fourier_truncate_K(MODES), fourier_lift(MODES),
         fourier_truncate_K(MODES)(u)),
    ]


@pytest.mark.parametrize("name,K,lift,y", _cases(), ids=lambda c: str(c))
def test_lift_is_right_inverse(name, K, lift, y):
    """K (lift(y)) == y: the initialisation reproduces the measurements."""
    assert torch.allclose(K(lift(y)), y, atol=1e-12, rtol=0.0), name


@pytest.mark.parametrize("name,K,lift,y", _cases(), ids=lambda c: str(c))
def test_lift_maps_to_reference_grid(name, K, lift, y):
    assert lift(y).shape == SHAPE, name


def test_fourier_lift_is_idempotent():
    u = _rand()
    P = fourier_lift(MODES)
    assert torch.allclose(P(P(u)), P(u), atol=1e-12, rtol=0.0)


def test_subsample_lift_rejects_extrapolation():
    # nx=128 with stride 2 samples up to index 126, leaving 127 outside the
    # node range; the lift must refuse rather than extrapolate.
    with pytest.raises(ValueError):
        subsample_lift(2, 128)


def test_subsample_lift_is_not_piecewise_linear():
    """Guard against a regression to the linear interpolant.

    A linear lift reproduces the nodes too, so test_lift_is_right_inverse
    would still pass; it is rejected for the fine-grid Laplacian it induces.
    On a curved profile the cubic spline must differ from the midpoint average
    at the interpolated points.
    """
    x = torch.linspace(0.0, 1.0, NX, dtype=torch.float64)
    u = (x ** 2).reshape(1, 1, 1, NX).expand(SHAPE).contiguous()
    y = subsample_K(STRIDE)(u)
    lifted = subsample_lift(STRIDE, NX)(y)
    linear_mid = 0.5 * (lifted[..., 0:-2:2] + lifted[..., 2::2])
    assert not torch.allclose(lifted[..., 1::2], linear_mid, atol=1e-9)
    # and it should be much closer to the truth than the linear interpolant
    assert torch.allclose(lifted, u, atol=1e-6)

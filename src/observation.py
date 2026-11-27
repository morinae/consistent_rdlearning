"""
Observation operators K^m and their right inverses.

The operators K1 = identity, K2 = stride subsampling and K3 = Fourier
truncation map a state on the reference grid to the observation space.

Each operator is paired with a *lift*, a right inverse (K^m)^dagger mapping an
observation back to the reference grid such that

    K^m (lift(y)) = y

holds exactly (to machine precision). The lifts are used only to build the
data-consistent warm-up initialisation in the experiment drivers, so that no
information beyond the measurements enters the initial state. They are
init-time only: no autograd, numpy/scipy is fine.

Since K^m is not injective for the two non-trivial operators, the
data-consistent states form an affine family lift(y) + ker K^m; the lifts below
select the smooth (spline) respectively lowest-frequency (projection)
representative.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.interpolate import CubicSpline


def identity_K(u: torch.Tensor) -> torch.Tensor:
    return u


def subsample_K(stride: int):
    def K(u: torch.Tensor) -> torch.Tensor:
        return u[..., ::stride]
    return K


def fourier_truncate_K(num_modes: int):
    def K(u: torch.Tensor) -> torch.Tensor:
        # rfft along last axis, keep first num_modes, irfft
        n = u.shape[-1]
        U = torch.fft.rfft(u, dim=-1)
        mask = torch.zeros_like(U)
        cut = min(num_modes, U.shape[-1])
        mask[..., :cut] = 1.0
        return torch.fft.irfft(U * mask, n=n, dim=-1)
    return K


# ---------------------------------------------------------------- lifts ----


def identity_lift(y: torch.Tensor) -> torch.Tensor:
    """Right inverse of identity_K. A no-op."""
    return y


def subsample_lift(stride: int, nx: int):
    """Right inverse of subsample_K via cubic spline interpolation.

    The spline interpolates its nodes exactly, hence
    subsample_K(stride)(subsample_lift(stride, nx)(y)) == y.

    A piecewise-linear lift would also be a right inverse but is a poor choice
    here: it produces a fine-grid discrete Laplacian that alternates between
    twice the coarse Laplacian at the sampled nodes and exactly zero at the
    interpolated midpoints, which would degrade the recovery for a reason
    unrelated to the information lost by K.
    """
    idx = np.arange(0, nx, stride)
    if idx[-1] != nx - 1:
        raise ValueError(
            f"subsample_lift requires the last grid point to be sampled: "
            f"nx={nx}, stride={stride} samples up to index {idx[-1]}, "
            f"which would require extrapolation."
        )

    def lift(y: torch.Tensor) -> torch.Tensor:
        arr = y.detach().cpu().numpy()
        spline = CubicSpline(idx.astype(float), arr, axis=-1)
        out = spline(np.arange(nx, dtype=float))
        return torch.as_tensor(out, dtype=y.dtype)

    return lift


def fourier_lift(num_modes: int):
    """Right inverse of fourier_truncate_K.

    fourier_truncate_K is the orthogonal projection P onto the span of the
    first num_modes rfft modes. An orthogonal projection is idempotent, so P
    is its own right inverse on its range: P(P y) = P y = y for y in ran(P).
    """
    return fourier_truncate_K(num_modes)

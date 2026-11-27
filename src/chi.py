"""
Transition functions chi used in the modification map.

A transition function chi(x) is (close to) 1 for x <= eps - delta and (close
to) 0 for x >= eps + delta, monotonically decreasing in between. The
modification map (src/modification.py) uses chi(u_n) to blend the positive
part of f with f itself near u_n = 0.

Four variants are provided. The transition-function study of the paper uses X1-X3:

  X1  mollified Heaviside (the paper's construction)
  X2  tanh-based smoothstep
  X3  quintic (C^2) smoothstep with compact transition support
  X4  hard step (ablation; non-differentiable -- used to show training fails)

All are implemented as torch modules so they can be plugged into an
autograd graph. X1 also exposes an analytic derivative for diagnostics.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
from torch import nn


def _bump_kernel(s: torch.Tensor) -> torch.Tensor:
    """Smooth bump kernel eta on (-1, 1):
        eta(s) = c * exp(1 / (s^2 - 1))   for |s| < 1, else 0.
    c is chosen so that int_{-1}^{1} eta(s) ds = 1.

    Computed in float64 internally for stability.  The integral is approximated
    by Simpson at module-import time and embedded as a constant.
    """
    # Pre-computed normalising constant
    c = _BUMP_C
    out = torch.zeros_like(s)
    mask = s.abs() < 1.0
    sm = s[mask]
    out[mask] = c * torch.exp(1.0 / (sm**2 - 1.0))
    return out


def _compute_bump_constant() -> float:
    # Simpson on [-1+1e-6, 1-1e-6]
    n = 20001
    xs = torch.linspace(-1.0 + 1e-6, 1.0 - 1e-6, n, dtype=torch.float64)
    vals = torch.exp(1.0 / (xs**2 - 1.0))
    h = (xs[-1] - xs[0]) / (n - 1)
    # Simpson
    s = vals[0] + vals[-1] + 4 * vals[1:-1:2].sum() + 2 * vals[2:-1:2].sum()
    integral = (h / 3.0) * s
    return float(1.0 / integral)


_BUMP_C = _compute_bump_constant()


class MollifiedHeaviside(nn.Module):
    """X1 -- the paper's construction:  chi_eps = (1 - h_eps) * eta_eps

    Equivalently:  chi(x) = int_{x}^{infty} eta_eps(s - eps) ds.
    Concretely with the bump kernel eta we precomputed, this is a smooth,
    monotone function with support of (chi') equal to [eps - delta, eps + delta]
    where delta = eps / 2.

    We implement chi via the cumulative integral of -eta_eps(s - eps):
        chi(x) = 1 - F((x - eps_lo) / (eps_hi - eps_lo))
    where F is the cumulative of a normalised bump on [0, 1]. Implementation:
    use a precomputed lookup table for F on [-1, 1] (uniformly sampled).
    """

    def __init__(self, eps: float = 0.1, table_size: int = 4001):
        super().__init__()
        self.eps = float(eps)
        self.delta = 0.5 * self.eps
        self.lo = self.eps - self.delta
        self.hi = self.eps + self.delta

        # Precompute the cumulative of the bump kernel on [-1, 1] in [0, 1].
        # F(s) = int_{-1}^{s} eta(t) dt.
        s = torch.linspace(-1.0, 1.0, table_size, dtype=torch.float64)
        eta = torch.zeros_like(s)
        mask = s.abs() < 1.0
        eta[mask] = _BUMP_C * torch.exp(1.0 / (s[mask] ** 2 - 1.0))
        # Trapezoidal cumulative
        F = torch.zeros_like(s)
        F[1:] = torch.cumulative_trapezoid(eta, s)
        F = F / F[-1]  # normalize to exactly [0, 1]
        self.register_buffer("F_table", F.to(torch.float32))
        self.register_buffer("s_table", s.to(torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Map x from [lo, hi] -> [-1, 1]
        s = (2.0 * (x - self.lo) / (self.hi - self.lo)) - 1.0
        s_clamped = s.clamp(-1.0, 1.0)
        # Linear interpolation into the table
        idx_f = (s_clamped + 1.0) * 0.5 * (self.F_table.numel() - 1)
        i0 = idx_f.floor().long().clamp(max=self.F_table.numel() - 2)
        w = idx_f - i0.to(idx_f.dtype)
        F0 = self.F_table[i0]
        F1 = self.F_table[i0 + 1]
        F = F0 + w * (F1 - F0)
        chi = 1.0 - F
        # Outside [lo, hi] force exact 0 or 1
        chi = torch.where(x <= self.lo, torch.ones_like(chi), chi)
        chi = torch.where(x >= self.hi, torch.zeros_like(chi), chi)
        return chi

    def derivative_max(self) -> float:
        """Analytic bound on |chi'|_inf -- the paper's 4c/eps estimate."""
        return 2.0 * _BUMP_C / self.delta


class TanhStep(nn.Module):
    """X2 -- chi(x) = 0.5 * (1 - tanh((x - eps)/(delta/3)))

    Globally smooth (C^infty), not compactly supported.
    """

    def __init__(self, eps: float = 0.1):
        super().__init__()
        self.eps = float(eps)
        self.delta = 0.5 * self.eps
        self.scale = self.delta / 3.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 * (1.0 - torch.tanh((x - self.eps) / self.scale))


class QuinticSmoothstep(nn.Module):
    """X3 -- C^2 polynomial smoothstep, compactly supported transition.

    chi(x) = 1                  for x <= eps - delta
           = 1 - S5(t)          for eps - delta <  x  < eps + delta
                                with t = (x - (eps - delta)) / (2*delta),
                                S5(t) = 6 t^5 - 15 t^4 + 10 t^3
           = 0                  for x >= eps + delta
    """

    def __init__(self, eps: float = 0.1):
        super().__init__()
        self.eps = float(eps)
        self.delta = 0.5 * self.eps
        self.lo = self.eps - self.delta
        self.hi = self.eps + self.delta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = (x - self.lo) / (self.hi - self.lo)
        t = t.clamp(0.0, 1.0)
        s5 = 6 * t**5 - 15 * t**4 + 10 * t**3
        return 1.0 - s5


class HardStep(nn.Module):
    """X4 -- the non-differentiable indicator 1_{x <= eps}.

    Provided as an ablation only, not used in the paper. Gradients through this
    layer are zero almost everywhere.
    """

    def __init__(self, eps: float = 0.1):
        super().__init__()
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x <= self.eps).to(x.dtype)


def make_chi(
    kind: Literal["mollified", "tanh", "quintic", "hard"],
    eps: float = 0.1,
) -> nn.Module:
    if kind == "mollified":
        return MollifiedHeaviside(eps=eps)
    if kind == "tanh":
        return TanhStep(eps=eps)
    if kind == "quintic":
        return QuinticSmoothstep(eps=eps)
    if kind == "hard":
        return HardStep(eps=eps)
    raise ValueError(f"unknown chi kind: {kind}")

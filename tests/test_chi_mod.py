"""
Tests for the transition functions and the modification map.

Properties checked:
  - chi(x) is in [0, 1].
  - chi is exactly 1 on (-inf, eps - delta] and exactly 0 on [eps + delta, inf)
    for the compactly supported variants (mollified, quintic).
  - bar_f equals P_+(f) at u_n = 0 (quasipositivity enforced at the boundary).
  - bar_f equals f far from u_n = 0 (no spurious modification away from
    the boundary).
  - Autograd through bar_f produces non-trivial gradients for the smooth chi.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.chi import make_chi, MollifiedHeaviside, HardStep  # noqa: E402
from src.modification import ModifiedReaction, modify  # noqa: E402
from src.param_class import ReactionMLP  # noqa: E402


KINDS = ["mollified", "tanh", "quintic", "hard"]


@pytest.mark.parametrize("kind", KINDS)
def test_chi_range(kind):
    chi = make_chi(kind, eps=0.1)
    x = torch.linspace(-2.0, 2.0, 1001)
    y = chi(x)
    assert y.min() >= -1e-6 and y.max() <= 1.0 + 1e-6, (
        f"{kind}: chi out of [0,1]: min {y.min().item():.3e}, max {y.max().item():.3e}"
    )


@pytest.mark.parametrize("kind", ["mollified", "quintic"])
def test_chi_compact_support(kind):
    chi = make_chi(kind, eps=0.1)
    lo = chi.eps - chi.delta
    hi = chi.eps + chi.delta
    x_left = torch.tensor([lo - 0.01, lo - 0.1])
    x_right = torch.tensor([hi + 0.01, hi + 0.1])
    assert torch.allclose(chi(x_left), torch.ones_like(x_left), atol=1e-6)
    assert torch.allclose(chi(x_right), torch.zeros_like(x_right), atol=1e-6)


@pytest.mark.parametrize("kind", ["mollified", "tanh", "quintic"])
def test_chi_monotone(kind):
    chi = make_chi(kind, eps=0.1)
    x = torch.linspace(-0.5, 0.5, 1001)
    y = chi(x)
    dy = y[1:] - y[:-1]
    assert dy.max().item() <= 1e-6, f"{kind}: chi is not non-increasing"


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("N", [2, 3])
def test_modification_enforces_quasipositivity(kind, N):
    """Paper condition (Q): f_n(u_1,...,u_{n-1}, 0, u_{n+1},...,u_N) >= 0
    for all u_i >= 0. We verify bar_f_n satisfies this for every n by
    randomly sampling non-negative other components and fixing u_n = 0.
    """
    torch.manual_seed(0)
    f = ReactionMLP(N=N, width=16, depth=2, activation="tanh")
    chi = make_chi(kind, eps=0.1)
    mod = ModifiedReaction(f, chi)

    n_samples = 256
    for n in range(N):
        # u_m >= 0 for m != n; u_n = 0 exactly
        u = torch.rand(n_samples, N) * 2.0  # non-negative in [0, 2]
        u[:, n] = 0.0
        bar = mod(u)
        min_val = bar[:, n].min().item()
        assert min_val >= -1e-6, (
            f"{kind}, N={N}, n={n}: (Q) violated -- "
            f"min bar_f_{n}(u with u_{n}=0, u_m>=0) = {min_val:.3e}"
        )


@pytest.mark.parametrize("kind", ["mollified", "quintic", "hard"])
def test_modification_equals_positive_part_at_zero(kind):
    """Sharper statement: at u_n = 0, chi(0) = 1 (because 0 <= eps - delta
    for these compact-support choices), hence bar_f_n(u)|_{u_n=0} =
    P_+(f_n(u))|_{u_n=0} exactly.  This is the mechanism by which the
    modification enforces (Q).
    """
    torch.manual_seed(0)
    N = 2
    f = ReactionMLP(N=N, width=16, depth=2, activation="tanh")
    chi = make_chi(kind, eps=0.1)
    mod = ModifiedReaction(f, chi)

    u = torch.rand(64, N) * 2.0
    u[:, 0] = 0.0
    with torch.no_grad():
        bar = mod(u)
        f_at = f(u)
    expected = torch.relu(f_at[:, 0])
    assert torch.allclose(bar[:, 0], expected, atol=1e-5)


@pytest.mark.parametrize("kind", ["mollified", "tanh", "quintic"])
def test_modification_unchanged_far_from_zero(kind):
    torch.manual_seed(0)
    f = ReactionMLP(N=2, width=16, depth=2, activation="tanh")
    chi = make_chi(kind, eps=0.05)
    mod = ModifiedReaction(f, chi)

    # All components large (u_n >> eps + delta), chi should be ~0, so bar_f == f
    u = torch.full((10, 2), 5.0)
    fval = f(u)
    bar = mod(u)
    assert torch.allclose(bar, fval, atol=1e-5)


def test_autograd_through_modification():
    torch.manual_seed(0)
    f = ReactionMLP(N=2, width=16, depth=2, activation="tanh")
    chi = make_chi("mollified", eps=0.1)
    mod = ModifiedReaction(f, chi)

    u = torch.linspace(-0.5, 0.5, 32).unsqueeze(-1).expand(-1, 2).contiguous()
    bar = mod(u)
    loss = (bar**2).sum()
    loss.backward()
    grad_norm = sum((p.grad**2).sum().item() for p in f.parameters() if p.grad is not None)
    assert grad_norm > 0.0


def test_hard_step_kills_gradients():
    """X4 should produce a piecewise-constant chi -> grad wrt chi(u_n) is 0
    almost everywhere; the modification map's gradient w.r.t. f's parameters
    still flows through the +f term, so it is non-zero overall. This test
    just asserts the hard-step itself does not break the graph (no NaNs).
    """
    f = ReactionMLP(N=2, width=8, depth=2, activation="relu")
    chi = HardStep(eps=0.1)
    mod = ModifiedReaction(f, chi)
    u = torch.randn(16, 2, requires_grad=False)
    bar = mod(u)
    loss = (bar**2).sum()
    loss.backward()
    for p in f.parameters():
        assert p.grad is not None and not torch.isnan(p.grad).any()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

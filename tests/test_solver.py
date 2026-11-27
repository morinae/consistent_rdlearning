"""
Sanity tests for the reference forward solver.

These tests must pass before any learning experiment is taken seriously --
they ensure that the *ground-truth* data we generate is actually correct.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

# Make src/ importable for these tests
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import benchmarks as B  # noqa: E402
from src.rd_solver import SolverGrid1D, solve_rd_1d  # noqa: E402


# ----------------------------------------------------------------------- helpers
def _solve(bench: B.Benchmark, nx: int, nt: int, T: float | None = None):
    grid = SolverGrid1D(L=bench.L, nx=nx)
    rng = np.random.default_rng(0)
    u0 = bench.default_u0(grid.x, rng)
    Tfin = bench.T if T is None else T
    t_eval = np.linspace(0.0, Tfin, nt)
    u = solve_rd_1d(bench.f, bench.d, u0, grid, t_eval)
    return grid, t_eval, u


# ----------------------------------------------------------------------- Fisher-KPP
def test_fisher_kpp_wave_speed():
    """The Fisher-KPP front travels at the asymptotic speed 2*sqrt(r*d).

    We solve on a long domain, locate the half-level x*(t) = inf{x : u<0.5}
    at two late times, and require the slope is within ~10% of the predicted
    value (the wave converges only asymptotically and 10% is a comfortable
    margin for this discretisation).
    """
    r, d = 1.0, 0.01
    bench = B.fisher_kpp(r=r, d=d, L=80.0, T=40.0)
    grid, t, u = _solve(bench, nx=2001, nt=81)

    # locate the 0.5-level on the right-moving front (front starts near x=16)
    front = np.full(len(t), np.nan)
    for k in range(len(t)):
        prof = u[k, 0]
        idx = np.where(prof[:-1] >= 0.5)[0]
        if idx.size == 0 or idx[-1] + 1 >= len(prof):
            continue
        i = idx[-1]
        # linear interpolation between samples
        a, b = prof[i], prof[i + 1]
        if a == b:
            xstar = grid.x[i]
        else:
            xstar = grid.x[i] + (0.5 - a) / (b - a) * (grid.x[i + 1] - grid.x[i])
        front[k] = xstar

    # use only late times where the wave has had time to form
    mask = (t >= 15.0) & ~np.isnan(front)
    assert mask.sum() >= 10, "not enough samples to fit a slope"
    tt, ff = t[mask], front[mask]
    slope, _ = np.polyfit(tt, ff, 1)

    c_pred = 2.0 * np.sqrt(r * d)
    assert abs(slope - c_pred) / c_pred < 0.1, (
        f"observed wave speed {slope:.4f} vs predicted {c_pred:.4f}"
    )


# ----------------------------------------------------------------------- SIR mass conservation
def test_sir_integral_mass_conservation():
    """SIR reaction conserves S+I+R *integrated* over the domain for any
    diffusion coefficients, since each species' diffusion term integrates to
    zero under Neumann BC. (Pointwise S+I+R = const only when all d_n are
    equal -- see test_sir_pointwise_mass_conservation_equal_d.)
    """
    bench = B.sir(beta=2.0, gamma=0.5)
    grid, t, u = _solve(bench, nx=257, nt=21)
    dx = grid.dx

    total = u.sum(axis=1)  # (nt, nx)
    mass = np.trapezoid(total, dx=dx, axis=-1)
    assert np.allclose(mass, mass[0], rtol=1e-6, atol=1e-8), (
        f"integral mass drift: max |M(t)-M(0)| = {np.max(np.abs(mass - mass[0])):.3e}"
    )


def test_sir_pointwise_mass_conservation_equal_d():
    """With equal diffusion coefficients across all species the pointwise
    sum S+I+R is conserved exactly (mod integrator tolerance).
    """
    bench = B.sir(beta=2.0, gamma=0.5, d=(0.01, 0.01, 0.01))
    _, _, u = _solve(bench, nx=129, nt=11)
    total = u.sum(axis=1)
    assert np.allclose(total, 1.0, atol=1e-5), (
        f"max pointwise mass deviation = {np.max(np.abs(total - 1.0)):.3e}"
    )


# ----------------------------------------------------------------------- SIR positivity
def test_sir_nonnegative():
    bench = B.sir()
    _, _, u = _solve(bench, nx=129, nt=11)
    # Allow a small negative slop from BDF; require essentially non-negative
    assert u.min() > -1e-6, f"SIR went negative: min = {u.min():.3e}"


# ----------------------------------------------------------------------- LV positivity
def test_lv_nonnegative():
    bench = B.lotka_volterra()
    _, _, u = _solve(bench, nx=129, nt=11, T=5.0)
    assert u.min() > -1e-6, f"LV went negative: min = {u.min():.3e}"


def test_schnakenberg_nonnegative():
    """Schnakenberg should preserve u >= 0 (quasipositive f) under the
    reference solver, starting from a positive IC."""
    bench = B.schnakenberg()
    _, _, u = _solve(bench, nx=129, nt=21)
    assert u.min() > -1e-6, f"schnakenberg went negative: min = {u.min():.3e}"


def test_mass_action_integral_conservation():
    """The integral of A + B + 2C over space is conserved by the mass-action
    reaction (the equality case of (M)).  Pointwise conservation also holds
    when (i) all d_n are equal and (ii) the weighted sum is spatially uniform
    at t=0; the default IC of this benchmark does not satisfy (ii), so we
    test only the integral here, plus the equal-d uniform-IC variant below.
    """
    bench = B.mass_action()
    grid, t, u = _solve(bench, nx=129, nt=21)
    c = bench.mass_weights
    weighted = (u * c[None, :, None]).sum(axis=1)
    mass = np.trapezoid(weighted, dx=grid.dx, axis=-1)
    assert np.allclose(mass, mass[0], rtol=1e-6, atol=1e-8), (
        f"integral A+B+2C drift = {np.max(np.abs(mass-mass[0])):.3e}"
    )


def test_mass_action_pointwise_conservation_uniform_total():
    """When the initial weighted total A + B + 2C is spatially uniform and
    all d_n are equal, that total is conserved pointwise.
    """
    bench = B.mass_action(d=(0.01, 0.01, 0.01))
    grid = __import__("src.rd_solver", fromlist=["SolverGrid1D"]).SolverGrid1D(L=bench.L, nx=129)
    x = grid.x
    # IC with A + B + 2C = 0.8 uniformly: A = 0.4 + 0.2 sin, B = 0.4 - 0.2 sin, C = 0.
    A = 0.4 + 0.2 * np.sin(2 * np.pi * x / bench.L)
    Bsp = 0.4 - 0.2 * np.sin(2 * np.pi * x / bench.L)
    C = np.zeros_like(x)
    u0 = np.stack([A, Bsp, C], axis=0)
    from src.rd_solver import solve_rd_1d as _solve_rd
    t_eval = np.linspace(0.0, bench.T, 11)
    u = _solve_rd(bench.f, bench.d, u0, grid, t_eval)
    c = bench.mass_weights
    weighted = (u * c[None, :, None]).sum(axis=1)
    drift = np.max(np.abs(weighted - weighted[0]))
    assert drift < 1e-4, f"pointwise A+B+2C drift = {drift:.3e}"


def test_mass_action_nonnegative():
    bench = B.mass_action()
    _, _, u = _solve(bench, nx=129, nt=21)
    assert u.min() > -1e-6, f"mass_action went negative: min = {u.min():.3e}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

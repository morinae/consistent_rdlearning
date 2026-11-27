"""
Reference forward solver for reaction-diffusion systems

    u_n_t = d_n * Laplace(u_n) + f_n(u),   n = 1, ..., N

on a 1D interval [0, L] with homogeneous Neumann boundary conditions, using
method-of-lines (2nd-order central differences for the Laplacian) and a stiff
ODE integrator (BDF / Radau).

The solver is intentionally simple and dependency-light (numpy + scipy). It
is used only for generating ground-truth data; the in-loop "solver" in the
learning loss is a separate residual evaluation in src/loss.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.integrate import solve_ivp


@dataclass
class SolverGrid1D:
    L: float
    nx: int

    @property
    def dx(self) -> float:
        return self.L / (self.nx - 1)

    @property
    def x(self) -> np.ndarray:
        return np.linspace(0.0, self.L, self.nx)


def laplacian_1d_neumann(u: np.ndarray, dx: float) -> np.ndarray:
    """2nd-order central differences with Neumann BC via ghost-cell reflection.

    u shape: (..., nx). Returns array of the same shape.
    Ghost cells are set to u[1] on the left and u[-2] on the right (equivalent
    to du/dx = 0 at the boundary to 2nd order).
    """
    lap = np.empty_like(u)
    lap[..., 1:-1] = (u[..., 2:] - 2.0 * u[..., 1:-1] + u[..., :-2]) / dx**2
    lap[..., 0] = (2.0 * u[..., 1] - 2.0 * u[..., 0]) / dx**2
    lap[..., -1] = (2.0 * u[..., -2] - 2.0 * u[..., -1]) / dx**2
    return lap


def solve_rd_1d(
    f: Callable[[np.ndarray], np.ndarray],
    d: np.ndarray,
    u0: np.ndarray,
    grid: SolverGrid1D,
    t_eval: np.ndarray,
    method: str = "BDF",
    rtol: float = 1e-8,
    atol: float = 1e-10,
) -> np.ndarray:
    """Integrate the 1D RD system on a uniform grid with Neumann BC.

    Parameters
    ----------
    f : callable
        Reaction term. Takes u of shape (N, nx) and returns f(u) of the same
        shape. Should be vectorised over the spatial axis.
    d : array of shape (N,)
        Diffusion coefficients, strictly positive.
    u0 : array of shape (N, nx)
        Initial condition.
    grid : SolverGrid1D
    t_eval : 1D array
        Times at which the solution is reported (must be monotone, t_eval[0]
        is the initial time).
    method, rtol, atol : passed to scipy.integrate.solve_ivp.

    Returns
    -------
    u : array of shape (len(t_eval), N, nx)
    """
    N, nx = u0.shape
    assert d.shape == (N,)
    assert nx == grid.nx

    dx = grid.dx

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        u = y.reshape(N, nx)
        lap = laplacian_1d_neumann(u, dx)
        du = d[:, None] * lap + f(u)
        return du.reshape(-1)

    sol = solve_ivp(
        rhs,
        (t_eval[0], t_eval[-1]),
        u0.reshape(-1),
        t_eval=t_eval,
        method=method,
        rtol=rtol,
        atol=atol,
        vectorized=False,
    )
    if not sol.success:
        raise RuntimeError(f"solve_ivp failed: {sol.message}")
    return sol.y.T.reshape(len(t_eval), N, nx)

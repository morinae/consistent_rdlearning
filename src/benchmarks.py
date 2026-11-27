"""
Benchmark reaction-diffusion systems for the experiments.

Each benchmark is a small dataclass that bundles
  - N: number of species
  - f(u): the reaction term as a numpy function (vectorised over spatial axis)
  - d: default diffusion coefficients
  - L, T: default spatial domain length and final time
  - default_u0(grid, rng): generator for initial conditions
  - mass_weights c_n: weights for the mass-control invariant (None if not
    applicable)
  - quasipositive: bool flag
  - name: short identifier

The reaction terms are plain numpy functions. They define the ground truth
used to generate the data and are independent of the torch code on the model
side. The labels B1-B5 follow the paper (Table 1).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np


@dataclass
class Benchmark:
    name: str
    N: int
    f: Callable[[np.ndarray], np.ndarray]
    d: np.ndarray
    L: float
    T: float
    default_u0: Callable[[np.ndarray, np.random.Generator], np.ndarray]
    mass_weights: Optional[np.ndarray] = None
    quasipositive: bool = True


# -------------------------------------------------------------------- B1: Fisher-KPP
def _fisher_kpp(r: float = 1.0):
    def f(u: np.ndarray) -> np.ndarray:
        # u shape: (1, nx)
        return r * u * (1.0 - u)

    return f


def _fisher_kpp_u0(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    # Smooth, *compactly supported* initial profile that decays faster than
    # the critical exponential exp(-x*sqrt(r/d)).  We use a smoothed step:
    # u0 = 1 for x <= x_left, 0 for x >= x_right, half-cosine in between.
    # This is what the classical "pulled-front" speed selection assumes.
    L = x[-1] - x[0]
    x_left = x[0] + 0.10 * L
    x_right = x[0] + 0.12 * L
    u0 = np.where(
        x <= x_left,
        1.0,
        np.where(
            x >= x_right,
            0.0,
            0.5 * (1.0 + np.cos(np.pi * (x - x_left) / (x_right - x_left))),
        ),
    )
    return u0[None, :]


def fisher_kpp(r: float = 1.0, d: float = 0.01, L: float = 50.0, T: float = 20.0) -> Benchmark:
    return Benchmark(
        name="fisher_kpp",
        N=1,
        f=_fisher_kpp(r),
        d=np.array([d]),
        L=L,
        T=T,
        default_u0=lambda x, rng: _fisher_kpp_u0(x, rng),
        mass_weights=None,
        quasipositive=True,
    )


# -------------------------------------------------------------------- B2: Lotka-Volterra RD
def _lotka_volterra(a: float, b: float, c: float, e: float):
    def f(u: np.ndarray) -> np.ndarray:
        u1, u2 = u[0], u[1]
        return np.stack(
            [a * u1 - b * u1 * u2, -c * u2 + e * u1 * u2],
            axis=0,
        )

    return f


def _lv_u0(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    L = x[-1] - x[0]
    u1 = 1.0 + 0.3 * np.exp(-((x - 0.3 * L - x[0]) ** 2) / (0.05 * L) ** 2)
    u2 = 0.5 + 0.3 * np.exp(-((x - 0.6 * L - x[0]) ** 2) / (0.05 * L) ** 2)
    return np.stack([u1, u2], axis=0)


def lotka_volterra(
    a: float = 1.0, b: float = 1.0, c: float = 1.0, e: float = 1.0,
    d: Sequence[float] = (0.01, 0.01), L: float = 20.0, T: float = 10.0,
) -> Benchmark:
    return Benchmark(
        name="lotka_volterra",
        N=2,
        f=_lotka_volterra(a, b, c, e),
        d=np.array(d, dtype=float),
        L=L,
        T=T,
        default_u0=lambda x, rng: _lv_u0(x, rng),
        # Lyapunov-type weights e*log(u1)-..-style: not a linear invariant in u,
        # but (M) holds with K_1 = max(a, -c). We track total mass as a
        # diagnostic only.
        mass_weights=None,
        quasipositive=True,
    )


# -------------------------------------------------------------------- B4: SIR
def _sir(beta: float, gamma: float):
    def f(u: np.ndarray) -> np.ndarray:
        S, I, R = u[0], u[1], u[2]
        return np.stack(
            [-beta * S * I, beta * S * I - gamma * I, gamma * I],
            axis=0,
        )

    return f


def _sir_u0(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    L = x[-1] - x[0]
    # Localized infection in the middle of an otherwise susceptible domain.
    I = 0.1 * np.exp(-((x - 0.5 * L - x[0]) ** 2) / (0.05 * L) ** 2)
    S = 1.0 - I
    R = np.zeros_like(x)
    return np.stack([S, I, R], axis=0)


def sir(
    beta: float = 2.0, gamma: float = 0.5,
    d: Sequence[float] = (0.005, 0.01, 0.005), L: float = 20.0, T: float = 10.0,
) -> Benchmark:
    return Benchmark(
        name="sir",
        N=3,
        f=_sir(beta, gamma),
        d=np.array(d, dtype=float),
        L=L,
        T=T,
        default_u0=lambda x, rng: _sir_u0(x, rng),
        mass_weights=np.array([1.0, 1.0, 1.0]),  # S+I+R conserved
        quasipositive=True,
    )


# -------------------------------------------------------------------- B3: Schnakenberg
def _schnakenberg(a: float, b: float):
    def f(u: np.ndarray) -> np.ndarray:
        u1, u2 = u[0], u[1]
        return np.stack(
            [a - u1 + (u1**2) * u2,  b - (u1**2) * u2],
            axis=0,
        )

    return f


def _schnak_u0(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    # Small perturbations around the homogeneous steady state
    # u1* = a+b = 1.0, u2* = b/(a+b)^2 = 0.9 (for a=0.1, b=0.9 below).
    L = x[-1] - x[0]
    u1 = 1.0 + 0.20 * np.cos(2 * np.pi * x / L) \
              + 0.10 * np.sin(4 * np.pi * x / L)
    u2 = 0.9 + 0.10 * np.sin(2 * np.pi * x / L) \
              + 0.05 * np.cos(6 * np.pi * x / L)
    u1 = np.clip(u1, 1e-3, None)
    u2 = np.clip(u2, 1e-3, None)
    return np.stack([u1, u2], axis=0)


def schnakenberg(
    a: float = 0.1, b: float = 0.9,
    d: Sequence[float] = (0.005, 0.10), L: float = 20.0, T: float = 30.0,
) -> Benchmark:
    """Schnakenberg activator-substrate model (Turing-pattern benchmark).

    Reaction: f_1 = a - u_1 + u_1^2 u_2,   f_2 = b - u_1^2 u_2.
    Conditions: (L) yes (Lipschitz on bounded sets), (Q) yes
    (f_1(0,u_2) = a > 0, f_2(u_1,0) = b > 0), (M) yes with c=(1,1):
    f_1 + f_2 = a + b - u_1 <= a + b, so K_0 = a+b, K_1 = 0 -- the *control*
    regime, not dissipation: dissipation would require K_0 = K_1 = 0, but
    f_1 + f_2 = a + b > 0 at u_1 = 0.
    """
    return Benchmark(
        name="schnakenberg",
        N=2,
        f=_schnakenberg(a, b),
        d=np.array(d, dtype=float),
        L=L,
        T=T,
        default_u0=lambda x, rng: _schnak_u0(x, rng),
        mass_weights=np.array([1.0, 1.0]),  # control regime, K_0 = a+b, K_1 = 0
        quasipositive=True,
    )


# -------------------------------------------------------------------- B5: Mass-action A+B<->C
def _mass_action(k1: float, k2: float):
    def f(u: np.ndarray) -> np.ndarray:
        A, B, C = u[0], u[1], u[2]
        r = k1 * A * B - k2 * C
        return np.stack([-r, -r, r], axis=0)

    return f


def _mass_action_u0(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    L = x[-1] - x[0]
    # Two reactants present on opposite halves of the domain, no product
    # initially -- a clean diffusion-then-react scenario.
    A = 0.8 * np.exp(-((x - 0.30 * L - x[0]) ** 2) / (0.08 * L) ** 2)
    B = 0.8 * np.exp(-((x - 0.70 * L - x[0]) ** 2) / (0.08 * L) ** 2)
    C = np.zeros_like(x)
    return np.stack([A, B, C], axis=0)


def _mass_action_u0_C_present(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    r"""B5 initial condition with $C(0) > 0$ (not used in the paper), to make
    $d_C$ identifiable, which it is not for the default initial condition. A and B remain on opposite halves
    so the forward reaction still drives the dynamics; C is added as a
    moderate uniform-ish band that lets the reverse reaction excite
    $d_C \Delta C$ on the data.
    """
    L = x[-1] - x[0]
    A = 0.8 * np.exp(-((x - 0.30 * L - x[0]) ** 2) / (0.08 * L) ** 2)
    B = 0.8 * np.exp(-((x - 0.70 * L - x[0]) ** 2) / (0.08 * L) ** 2)
    C = 0.4 * np.exp(-((x - 0.50 * L - x[0]) ** 2) / (0.20 * L) ** 2)
    return np.stack([A, B, C], axis=0)


def mass_action(
    k1: float = 1.0, k2: float = 0.5,
    d: Sequence[float] = (0.01, 0.01, 0.01),
    L: float = 20.0, T: float = 15.0,
) -> Benchmark:
    """Mass-action reaction A + B <-> C (N=3, mass-conservation example).

    Reaction:
        f_A = -k1*A*B + k2*C,
        f_B = -k1*A*B + k2*C,
        f_C =  k1*A*B - k2*C.

    Conditions: (L) yes, (Q) yes (f_A at A=0 reduces to k2*C >= 0 etc.),
    (M) with equality and stoichiometric weights c=(1,1,2): the linear
    combination c_A f_A + c_B f_B + c_C f_C = -r - r + 2r = 0, hence
    A + B + 2C is conserved exactly (the equality case of (M)).
    """
    return Benchmark(
        name="mass_action",
        N=3,
        f=_mass_action(k1, k2),
        d=np.array(d, dtype=float),
        L=L,
        T=T,
        default_u0=lambda x, rng: _mass_action_u0(x, rng),
        mass_weights=np.array([1.0, 1.0, 2.0]),  # A + B + 2C conserved
        quasipositive=True,
    )


def _mass_action_u0_overlap(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    r"""B5 variant with the reactants actually overlapping.

    The default IC places A and B as narrow Gaussians (width $0.08L$) at
    $0.30L$ and $0.70L$, a separation of $0.4L = 8$ against a diffusion
    length $\sqrt{2dT} \approx 0.55$: the reactants never meet on $[0,T]$,
    so $A B \approx 0$ and $\|f^\dagger\|_{L^\infty(\mathrm{data})}
    \approx 5\cdot10^{-6}$. The relative reaction-term error then divides by
    a nearly vanishing normalization and measures the smallness of
    $f^\dagger$ rather than the accuracy of its recovery. Lengthening $T$
    does not help: the rate saturates at $1.3\cdot10^{-4}$ for $T \ge 200$,
    because once the reactants mix they also dilute.

    Here A and B are widened to $0.15L$ and moved to $0.40L$ and $0.60L$, so
    that both are $\approx 0.51$ at the midpoint and $k_1 A B \approx 0.26$
    from $t = 0$ on, while the profiles remain spatially structured (this is
    still a reaction-diffusion problem, not a well-mixed one). $C(0) = 0$ is
    kept, so this variant changes the reactant overlap and nothing else.
    """
    L = x[-1] - x[0]
    A = 0.8 * np.exp(-((x - 0.40 * L - x[0]) ** 2) / (0.15 * L) ** 2)
    B = 0.8 * np.exp(-((x - 0.60 * L - x[0]) ** 2) / (0.15 * L) ** 2)
    C = np.zeros_like(x)
    return np.stack([A, B, C], axis=0)


def _mass_action_u0_overlap_C(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    r"""Overlapping reactants as in `_mass_action_u0_overlap`, additionally
    with $C(0) > 0$ so that $d_C \Delta C$ carries signal on the data. Since
    $C(0) = 0$ in the default IC makes $d_C$ essentially unidentifiable, this
    variant combines both remedies; compare against
    `_mass_action_u0_overlap` to attribute the effect of each.
    """
    L = x[-1] - x[0]
    A = 0.8 * np.exp(-((x - 0.40 * L - x[0]) ** 2) / (0.15 * L) ** 2)
    B = 0.8 * np.exp(-((x - 0.60 * L - x[0]) ** 2) / (0.15 * L) ** 2)
    C = 0.2 * np.exp(-((x - 0.50 * L - x[0]) ** 2) / (0.25 * L) ** 2)
    return np.stack([A, B, C], axis=0)


def mass_action_overlap(
    k1: float = 1.0, k2: float = 0.5,
    d: Sequence[float] = (0.01, 0.01, 0.01),
    L: float = 20.0, T: float = 15.0,
) -> Benchmark:
    """B5 variant with overlapping reactants, $C(0) = 0$."""
    return Benchmark(
        name="mass_action_overlap",
        N=3,
        f=_mass_action(k1, k2),
        d=np.array(d, dtype=float),
        L=L,
        T=T,
        default_u0=lambda x, rng: _mass_action_u0_overlap(x, rng),
        mass_weights=np.array([1.0, 1.0, 2.0]),
        quasipositive=True,
    )


def mass_action_overlap_C(
    k1: float = 1.0, k2: float = 0.5,
    d: Sequence[float] = (0.01, 0.01, 0.01),
    L: float = 20.0, T: float = 15.0,
) -> Benchmark:
    """B5 variant with overlapping reactants and $C(0) > 0$."""
    return Benchmark(
        name="mass_action_overlap_C",
        N=3,
        f=_mass_action(k1, k2),
        d=np.array(d, dtype=float),
        L=L,
        T=T,
        default_u0=lambda x, rng: _mass_action_u0_overlap_C(x, rng),
        mass_weights=np.array([1.0, 1.0, 2.0]),
        quasipositive=True,
    )


def mass_action_diverse_ICs(x: np.ndarray, L: float, n_ICs: int) -> np.ndarray:
    r"""Hand-designed diverse initial conditions for B5 (not used in the paper).

    Generates `n_ICs` qualitatively distinct $(A, B, C)$ initial profiles
    so the optimizer sees the benchmark in several independent operating
    regimes, rather than the default scheme of small perturbations around
    one base IC. Each IC keeps non-negativity and reasonable amplitudes.

    Returns array of shape (n_ICs, 3, len(x)).
    """
    Ld = float(x[-1] - x[0])
    x0 = float(x[0])
    pool = []
    # IC 0: default A/B opposite halves, C=0 (the canonical setup).
    A = 0.8 * np.exp(-((x - 0.30 * Ld - x0) ** 2) / (0.08 * Ld) ** 2)
    B = 0.8 * np.exp(-((x - 0.70 * Ld - x0) ** 2) / (0.08 * Ld) ** 2)
    C = np.zeros_like(x)
    pool.append(np.stack([A, B, C], axis=0))
    # IC 1: A and B overlap at center, C=0 (forces immediate reaction).
    A = 0.6 * np.exp(-((x - 0.50 * Ld - x0) ** 2) / (0.10 * Ld) ** 2)
    B = 0.6 * np.exp(-((x - 0.50 * Ld - x0) ** 2) / (0.10 * Ld) ** 2)
    C = np.zeros_like(x)
    pool.append(np.stack([A, B, C], axis=0))
    # IC 2: C(0) has spatial structure (cosine wave), A,B at default positions.
    # Provides non-trivial Delta C at t=0, the missing signal for d_C.
    A = 0.8 * np.exp(-((x - 0.30 * Ld - x0) ** 2) / (0.08 * Ld) ** 2)
    B = 0.8 * np.exp(-((x - 0.70 * Ld - x0) ** 2) / (0.08 * Ld) ** 2)
    C = 0.3 * (1.0 + 0.5 * np.cos(4.0 * np.pi * (x - x0) / Ld))
    pool.append(np.stack([A, B, C], axis=0))
    # IC 3: A uniform, B Gaussian, C uniform (different transport pattern).
    A = 0.5 * np.ones_like(x)
    B = 0.8 * np.exp(-((x - 0.50 * Ld - x0) ** 2) / (0.05 * Ld) ** 2)
    C = 0.2 * np.ones_like(x)
    pool.append(np.stack([A, B, C], axis=0))
    return np.stack(pool[:n_ICs], axis=0)


def mass_action_C_present(
    k1: float = 1.0, k2: float = 0.5,
    d: Sequence[float] = (0.01, 0.01, 0.01),
    L: float = 20.0, T: float = 15.0,
) -> Benchmark:
    """B5 variant with C(0) > 0 (not used in the paper)."""
    return Benchmark(
        name="mass_action_C_present",
        N=3,
        f=_mass_action(k1, k2),
        d=np.array(d, dtype=float),
        L=L,
        T=T,
        default_u0=lambda x, rng: _mass_action_u0_C_present(x, rng),
        mass_weights=np.array([1.0, 1.0, 2.0]),
        quasipositive=True,
    )


REGISTRY = {
    "fisher_kpp": fisher_kpp,
    "lotka_volterra": lotka_volterra,
    "sir": sir,
    "schnakenberg": schnakenberg,
    "mass_action": mass_action,
    "mass_action_C_present": mass_action_C_present,
    "mass_action_overlap": mass_action_overlap,
    "mass_action_overlap_C": mass_action_overlap_C,
}

"""
Validation metrics:
  - reaction-term errors ||f_true - f_hat|| in L^inf(U) and L^2(U),
  - relative state error ||u_hat - u_true||_L2 over (t, x),
  - negativity of a state (largest negative excursion),
  - empirical quasipositivity violation of a reaction term.
"""

from __future__ import annotations

import numpy as np
import torch


def sample_U(N: int, n_points: int = 4000, lo: float = -0.1, hi: float = 1.5,
             seed: int = 0) -> torch.Tensor:
    """Latin-hypercube-ish sample of U = [lo, hi]^N (just uniform random,
    sufficient for L^infty estimates at this stage).
    """
    g = torch.Generator().manual_seed(seed)
    return torch.rand(n_points, N, generator=g) * (hi - lo) + lo


def reaction_term_errors(f_true_np, f_hat_torch_module, U: torch.Tensor) -> dict:
    """Compute Linf and L2 errors between f_true (numpy callable expecting
    shape (N, P)) and f_hat (torch module expecting (P, N)).
    """
    with torch.no_grad():
        f_hat = f_hat_torch_module(U).cpu().numpy()  # (P, N)
    U_np = U.cpu().numpy()  # (P, N)
    f_true = f_true_np(U_np.T).T  # (P, N)
    diff = f_hat - f_true
    return {
        "Linf_per_n": np.max(np.abs(diff), axis=0).tolist(),
        "Linf": float(np.max(np.abs(diff))),
        "L2": float(np.sqrt(np.mean(diff**2))),
    }


def state_negativity(u: np.ndarray) -> float:
    """Largest negative excursion of the state, returned as a non-negative
    number: max over (l, t, x, n) of max(0, -u_n(l, t, x)).

    This is a *consequence* of (Q)
    holding for the reaction term combined with the maximum principle. It
    is NOT the quasipositivity property itself, which is a property of the
    reaction term f, not of the state. See quasipositivity_violation_of_f
    for the f-side check.
    """
    return float(max(0.0, -u.min()))


def quasipositivity_violation_of_f(
    f_module, N: int, n_samples: int = 4096, hi: float = 1.5, seed: int = 0,
) -> dict:
    """Empirical check of the paper's condition (Q) on a torch reaction module.

    (Q): f_n(u_1, ..., u_{n-1}, 0, u_{n+1}, ..., u_N) >= 0 for all u_i >= 0.

    For each n we sample u with non-negative coordinates and pin u_n = 0,
    then evaluate f_n. The reported violation is max(0, -f_n) aggregated.

    Returns
    -------
    dict with keys "per_n" (list of N floats) and "max" (float).
    """
    import torch
    g = torch.Generator().manual_seed(seed)
    per_n = []
    for n in range(N):
        u = torch.rand(n_samples, N, generator=g) * hi  # u_m in [0, hi]
        u[:, n] = 0.0
        with torch.no_grad():
            fn = f_module(u)[:, n]
        viol = float(max(0.0, float((-fn).max().item())))
        per_n.append(viol)
    return {"per_n": per_n, "max": float(max(per_n))}


def relative_state_error(u_hat: np.ndarray, u_true: np.ndarray) -> float:
    num = np.sqrt(np.mean((u_hat - u_true) ** 2))
    den = np.sqrt(np.mean(u_true**2)) + 1e-12
    return float(num / den)

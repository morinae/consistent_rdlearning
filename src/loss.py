"""
Loss assembly for the problem (P_bar^m) of the paper.

Variables to optimise:
  - theta       : parameters of f_theta (network).
  - u           : state of shape (L, T, N, X) -- the all-at-once state.
  - u0          : initial-condition handles of shape (L, N, X).
  - D           : diffusion coefficients of shape (L, N), constrained >= 0.

Inputs (data):
  - y           : observations of shape (L, T, N_obs, X_obs).
  - K           : an instance of src.observation.Observation that maps u -> Ku.
  - grid_t, dx  : time grid and spatial step (1D).
  - bench_d_init: optional initial guess for D (positive scalar per species).

Loss components:
  R0    = ||D||^2 + ||u||_V^p + ||u_0||_H^2          (regulariser)
  R_th  = nu * ||theta||                              (Euclidean parameter norm)
  R_f   = ||bar_f(u)||_L2(U)^2 + ||grad_u bar_f||_Linf(U)
  L_pde = sum_l ||du/dt - D Lap(u) - bar_f(u)||_W^q + ||u_l(0) - u0_l||^2
  L_dat = sum_l ||K u_l - y_l||^r

Final loss = R0 + R_th + R_f + lam * L_pde + mu * L_dat.

We use p = q = r = 2 throughout (the theorem allows other choices, but L^2 is
the standard and the simplest to optimise). The L^infty norm of grad bar_f is
approximated by the maximum L2 norm over a sampled set of u-points.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


def laplacian_1d_neumann_torch(u: torch.Tensor, dx: float) -> torch.Tensor:
    """Same finite-difference Laplacian as the numpy version, in torch.

    u shape: (..., nx). Returns same shape.
    """
    lap = torch.empty_like(u)
    lap[..., 1:-1] = (u[..., 2:] - 2.0 * u[..., 1:-1] + u[..., :-2]) / dx**2
    lap[..., 0] = (2.0 * u[..., 1] - 2.0 * u[..., 0]) / dx**2
    lap[..., -1] = (2.0 * u[..., -2] - 2.0 * u[..., -1]) / dx**2
    return lap


def time_derivative(u: torch.Tensor, dt: float) -> torch.Tensor:
    """Second-order centered differences in time, with one-sided at boundaries.

    u shape: (..., T, ...).  The differentiated axis is the first explicit one
    (here we expect u of shape (L, T, N, X), so we differentiate along T = axis=1).
    """
    du = torch.empty_like(u)
    du[:, 1:-1] = (u[:, 2:] - u[:, :-2]) / (2.0 * dt)
    du[:, 0] = (-3.0 * u[:, 0] + 4.0 * u[:, 1] - u[:, 2]) / (2.0 * dt)
    du[:, -1] = (3.0 * u[:, -1] - 4.0 * u[:, -2] + u[:, -3]) / (2.0 * dt)
    return du


@dataclass
class LossWeights:
    lam: float = 1.0   # PDE residual
    mu: float = 1.0    # data fidelity
    nu: float = 1e-6   # theta regularisation (now linear: nu * ||theta||)
    eta_R0: float = 1e-6
    eta_fL2: float = 1e-6
    eta_gradf: float = 1e-3  # weight for ||grad_u bar_f||_{L^infty(U)}
    # Weight of the soft quasipositivity penalty. Zero by default. It is used
    # only by the penalty-method baseline (E2, arm "soft"), which *discourages*
    # violations of (Q) instead of making them impossible. See
    # qpos_soft_penalty.
    eta_qpos: float = 0.0


def theta_norm(f_bar) -> torch.Tensor:
    """Euclidean norm of the flattened parameter vector of f_bar.

    Matches the ||theta|| factor in (P_bar^m). An epsilon stabiliser keeps
    the subgradient finite at theta = 0.
    """
    sq = sum((p**2).sum() for p in f_bar.parameters() if p.requires_grad)
    if not isinstance(sq, torch.Tensor):
        sq = torch.tensor(float(sq))
    return torch.sqrt(sq + 1e-12)


def grad_inf_penalty(f_bar, u_samples: torch.Tensor) -> torch.Tensor:
    """Estimate ||grad_u bar_f||_{L^infty(U)} = max_{u in U} ||J bar_f(u)||_F.

    Implementation: for each output coordinate n, compute
        grad_u (sum_k bar_f(u_k)_n)
    which yields a tensor of shape (P, N_in) carrying [d bar_f_n / d u_k]
    across the batch.  Squaring and summing over (n, j) gives ||J||_F^2 per
    sample point; taking the maximum and its square root yields the L^infty
    Frobenius-norm estimate.

    The estimate is differentiable w.r.t. theta via create_graph=True.

    u_samples : (P, N) tensor, requires_grad=False on entry.
    Returns   : scalar tensor.
    """
    u = u_samples.detach().clone().requires_grad_(True)
    f = f_bar(u)               # (P, N)
    N_out = f.shape[-1]
    P = u.shape[0]
    jac_sq = torch.zeros(P, device=u.device, dtype=u.dtype)
    for n in range(N_out):
        gn = torch.autograd.grad(
            f[:, n].sum(), u, create_graph=True, retain_graph=True
        )[0]                    # (P, N_in)
        jac_sq = jac_sq + (gn ** 2).sum(dim=-1)
    return torch.sqrt(jac_sq.max() + 1e-12)


def qpos_soft_penalty(f_bar, u_hi: torch.Tensor, n_samples: int = 256,
                      device=None) -> torch.Tensor:
    """Penalty method for the quasipositivity condition (Q).

    (Q) asks that f_n(u_1, ..., u_{n-1}, 0, u_{n+1}, ..., u_N) >= 0 for every
    u >= 0. For each n we sample the face {u_n = 0} of the positive orthant and
    charge the squared negative part of f_n there, averaged over species:

        P(theta) = (1/N) sum_n mean_{u in face_n} max(0, -f_n(u))^2 .

    This is the *soft* counterpart of the modification map: it discourages
    violations of (Q) instead of making them impossible, which is the
    penalty-method baseline E2's third arm compares against.

    Note the deliberate asymmetry with the reported metric. The metric
    `quasipositivity_violation_of_f` is an L^infty (a max over the face),
    whereas this penalty is a mean of squares. An L^infty penalty would hand
    gradient to a single sample point per epoch, which is both a poor training
    signal and a strawman; the mean-square hinge is what the penalty method
    actually prescribes. The consequence -- that driving the mean violation
    down still leaves a nonzero maximum -- is the point of the comparison, not
    an artefact of it.

    u_hi : (N,) upper corner of the sampling box. Clamped to be positive, since
           (Q) only concerns the non-negative orthant.
    """
    N = u_hi.numel()
    hi = u_hi.clamp(min=1e-6)
    acc = torch.zeros((), device=device, dtype=hi.dtype)
    for n in range(N):
        u = torch.rand(n_samples, N, device=device, dtype=hi.dtype) * hi
        u[:, n] = 0.0
        f_n = f_bar(u)[:, n]
        acc = acc + (torch.relu(-f_n) ** 2).mean()
    return acc / N


def sample_U(u_lo: torch.Tensor, u_hi: torch.Tensor, n: int, device=None) -> torch.Tensor:
    """Uniform sample of n points in the box [u_lo, u_hi]. Used for both
    the ||bar_f||_L2(U) estimate and the gradient-L^infty estimate.
    """
    N = u_lo.numel()
    base = torch.rand(n, N, device=device)
    return u_lo + base * (u_hi - u_lo)


def assemble_loss(
    state_u: torch.Tensor,      # (L, T, N, X)
    state_u0: torch.Tensor,     # (L, N, X)
    state_D: torch.Tensor,      # (L, N) -- positive after softplus
    f_bar: nn.Module,           # bar_f, the modified reaction
    y: torch.Tensor,            # observations, shape compatible with K
    K_apply,                    # callable: u (L,T,N,X) -> Ku
    dt: float,
    dx: float,
    weights: LossWeights,
    U_box: tuple[torch.Tensor, torch.Tensor] | None = None,
    n_U_samples: int = 256,
    front_weight: torch.Tensor | None = None,  # (L,T,N,X) or broadcastable
    tls_rescale: bool = False,
) -> tuple[torch.Tensor, dict]:
    """Assemble the discrete (P_bar^m) loss.

    The default values of `weights.nu` and `weights.eta_gradf` are non-zero --
    they correspond to the linear nu^m ||theta|| and ||grad_u bar_f||_Linf(U)
    terms of (P_bar^m).

    U_box : (u_lo, u_hi) one-dimensional tensors of shape (N,) giving the
            box used to estimate ||bar_f||_L2(U) and ||grad_u bar_f||_Linf(U).
            If None we use the per-species min/max of state_u.detach().
    """
    L_, T_, N_, X_ = state_u.shape

    # PDE residual
    du_dt = time_derivative(state_u, dt)
    lap = laplacian_1d_neumann_torch(state_u, dx)  # (L, T, N, X)
    Dpos = torch.nn.functional.softplus(state_D)   # ensure >= 0
    # state_D may be (L, N) — per-IC diffusion (paper's nominal formulation)
    # or (N,) — a single global D shared across all L initial conditions.
    # The shared formulation is a hard-tying constraint that exploits the
    # prior that all ICs see the same physical RD system; it removes an
    # EIV degree of freedom and gives L-fold larger effective sample size
    # for D-identification, which matters on benchmarks where the per-IC
    # signal about a given d_n is weak (e.g. species C of B5). Not used in the
    # paper.
    if Dpos.dim() == 1:
        diffusion = Dpos[None, None, :, None] * lap  # broadcast (N,)
    else:
        diffusion = Dpos[:, None, :, None] * lap

    # bar_f applied pointwise over (L, T, X); inputs to f are (..., N)
    u_perm = state_u.permute(0, 1, 3, 2).contiguous()  # (L, T, X, N)
    f_vals = f_bar(u_perm)                              # (L, T, X, N)
    f_vals = f_vals.permute(0, 1, 3, 2).contiguous()    # (L, T, N, X)

    pde_res = du_dt - diffusion - f_vals
    if tls_rescale:
        # Per-species Mahalanobis rescaling: divide each species' residual
        # by the per-species RMS of du/dt. This is a TLS-flavor errors-in-
        # variables reweighting that equalizes each species' contribution
        # to the loss regardless of dynamic range. Conformally fine: the
        # resulting weighted L^2 norm is equivalent to L^2 as Banach norms
        # because sigma_n is bounded above and bounded below by a positive
        # constant (the +1e-3 floor), so the (P_bar^m) framework's space
        # setup is preserved.
        with torch.no_grad():
            sigma_n = torch.sqrt((du_dt ** 2).mean(dim=(0, 1, 3))) + 1e-3
        pde_res = pde_res / sigma_n[None, None, :, None]
    if front_weight is not None:
        # Weighted-mean PDE residual: emphasizes regions where the data
        # is informative about diffusion (e.g.\\ fronts). Conformally
        # equivalent to a re-parameterized $\\|\\cdot\\|_W$ norm; the
        # framework of (P_bar^m) is unchanged because the LHS minus the
        # RHS of the PDE is still being driven to zero, just with a
        # spatially nonuniform measure.
        w_sq = front_weight ** 2
        w_norm = w_sq.mean().clamp(min=1e-12)
        L_pde_residual = (w_sq * pde_res**2).mean() / w_norm
    else:
        L_pde_residual = (pde_res**2).mean()
    L_pde_ic = ((state_u[:, 0] - state_u0) ** 2).mean()
    L_pde = L_pde_residual + L_pde_ic

    # Data fidelity
    Ku = K_apply(state_u)
    L_dat = ((Ku - y) ** 2).mean()

    # R0 + linear theta norm
    R0 = (Dpos**2).mean() + (state_u**2).mean() + (state_u0**2).mean()
    R_th = theta_norm(f_bar)  # linear || theta ||  (matches the paper)

    # Penalties evaluated on a U-sample, in the spirit of (P_bar^m)'s
    # ||bar_f||_L2(U)^2 and ||grad_u bar_f||_Linf(U).
    if U_box is None:
        with torch.no_grad():
            u_flat = state_u.detach().reshape(-1, N_, X_).permute(0, 2, 1).reshape(-1, N_)
            u_lo = u_flat.min(dim=0).values
            u_hi = u_flat.max(dim=0).values
            pad = 0.05 * (u_hi - u_lo + 1e-6)
            U_box = (u_lo - pad, u_hi + pad)
    u_samp = sample_U(U_box[0], U_box[1], n_U_samples, device=state_u.device)

    # ||bar_f||_L2(U)^2  estimated by Monte Carlo
    with torch.enable_grad():
        f_at_U = f_bar(u_samp)                  # (P, N)
    f_L2_U_sq = (f_at_U ** 2).mean()

    # ||grad_u bar_f||_Linf(U) estimated by maximum Frobenius over the sample
    if weights.eta_gradf > 0.0:
        grad_inf = grad_inf_penalty(f_bar, u_samp)
    else:
        grad_inf = torch.tensor(0.0, device=state_u.device)

    # Soft quasipositivity penalty (off unless eta_qpos > 0). Drawn *after*
    # u_samp so that the draws feeding the other U-penalties are unchanged:
    # with eta_qpos = 0 the whole assembly is bit-identical to before.
    if weights.eta_qpos > 0.0:
        qpos_pen = qpos_soft_penalty(f_bar, U_box[1], device=state_u.device)
    else:
        qpos_pen = torch.tensor(0.0, device=state_u.device)

    total = (
        weights.eta_R0 * R0
        + weights.nu * R_th
        + weights.eta_fL2 * f_L2_U_sq
        + weights.eta_gradf * grad_inf
        + weights.eta_qpos * qpos_pen
        + weights.lam * L_pde
        + weights.mu * L_dat
    )

    diag = {
        "L_pde_residual": float(L_pde_residual.detach()),
        "L_pde_ic": float(L_pde_ic.detach()),
        "L_dat": float(L_dat.detach()),
        "R0": float(R0.detach()),
        "R_theta_linear": float(R_th.detach()),
        "f_L2_U_sq": float(f_L2_U_sq.detach()),
        "grad_inf_U": float(grad_inf.detach()),
        "qpos_penalty": float(qpos_pen.detach()),
        "total": float(total.detach()),
    }
    return total, diag

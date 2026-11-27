"""
Training loop for problem (P_bar^m).

Joint optimisation over (theta, u, u0, D) with Adam. An optional warm-up stage
fits (theta, D) with the state frozen. In the all-at-once stage lambda^m, mu^m
and nu^m follow logarithmic ramps from their start to their end values.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch
from torch import nn

from . import loss as loss_mod


@dataclass
class TrainConfig:
    epochs: int = 3000
    lr: float = 5e-3
    log_every: int = 100
    # logarithmic schedules over the epochs: epoch 0 -> *_start, last epoch -> *_end
    lam_start: float = 50.0
    lam_end: float = 1000.0
    mu_start: float = 50.0
    mu_end: float = 1000.0
    nu_start: float = 1e-4
    nu_end: float = 1e-7
    eta_R0: float = 1e-6
    eta_fL2: float = 1e-6
    eta_gradf: float = 1e-3   # weight of ||grad_u bar_f||_Linf(U), as in (P_bar^m)
    # Soft quasipositivity penalty for the penalty-method baseline. 0 disables
    # it, which is the default everywhere except the "soft" arm of E2.
    eta_qpos: float = 0.0
    grad_clip: float = 10.0
    # warm-up: epochs spent only fitting (D, theta) with state_u frozen.
    # 0 disables it.
    warm_pdefit_epochs: int = 0
    warm_pdefit_lr: float = 1e-2
    # Per-species rescaling of the PDE residual. Off by default, not used in the
    # paper.
    tls_rescale: bool = False


def _interp(start: float, end: float, frac: float, log: bool = False) -> float:
    if log:
        return float(math.exp((1 - frac) * math.log(start) + frac * math.log(end)))
    return float((1 - frac) * start + frac * end)


def train(
    f_bar: nn.Module,                # ModifiedReaction or plain ReactionMLP
    state_u: torch.Tensor,           # learnable (L, T, N, X)
    state_u0: torch.Tensor,          # learnable (L, N, X)
    state_D: torch.Tensor,           # learnable (L, N) -- softplus to >=0
    y: torch.Tensor,                 # data
    K_apply,
    dt: float,
    dx: float,
    cfg: TrainConfig,
    callbacks: list | None = None,
    front_weight: torch.Tensor | None = None,
) -> dict:
    callbacks = callbacks or []

    params = (
        list(f_bar.parameters())
        + [state_u, state_u0, state_D]
    )
    # learnable tensors should have requires_grad already; assert
    for t in (state_u, state_u0, state_D):
        assert t.requires_grad

    t0 = time.time()
    history = []
    # Per-epoch gradient norms of the all-at-once phase. `history` is
    # subsampled at cfg.log_every, which is too coarse to form a tail
    # statistic; the norm is computed every epoch anyway, so keep it.
    grad_norms = []

    # ---- warm-up: hold state_u and state_u0 fixed; fit (D, theta) against
    # the PDE residual evaluated at the current u. This is the standard
    # remedy for the "f -> 0" local minimum when (P_bar^m) is initialised
    # with u = noisy data.
    if cfg.warm_pdefit_epochs > 0:
        warm_params = list(f_bar.parameters()) + [state_D]
        state_u.requires_grad_(False)
        state_u0.requires_grad_(False)
        warm_optim = torch.optim.Adam(warm_params, lr=cfg.warm_pdefit_lr)
        for ep in range(cfg.warm_pdefit_epochs):
            warm_optim.zero_grad()
            weights = loss_mod.LossWeights(
                lam=cfg.lam_end, mu=0.0, nu=cfg.nu_start,
                eta_R0=cfg.eta_R0, eta_fL2=cfg.eta_fL2, eta_gradf=cfg.eta_gradf,
                eta_qpos=cfg.eta_qpos,
            )
            loss, diag = loss_mod.assemble_loss(
                state_u, state_u0, state_D, f_bar, y, K_apply, dt, dx, weights,
                front_weight=front_weight,
                tls_rescale=cfg.tls_rescale,
            )
            loss.backward()
            if cfg.grad_clip and cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(warm_params, cfg.grad_clip)
            warm_optim.step()
            if ep % max(cfg.warm_pdefit_epochs // 10, 1) == 0:
                print(
                    f"[warm] ep={ep:5d}/{cfg.warm_pdefit_epochs}  "
                    f"L_pde={diag['L_pde_residual']:.3e}",
                    flush=True,
                )
        state_u.requires_grad_(True)
        state_u0.requires_grad_(True)

    optim = torch.optim.Adam(params, lr=cfg.lr)
    for epoch in range(cfg.epochs):
        frac = epoch / max(cfg.epochs - 1, 1)
        weights = loss_mod.LossWeights(
            lam=_interp(cfg.lam_start, cfg.lam_end, frac, log=True),
            mu=_interp(cfg.mu_start, cfg.mu_end, frac, log=True),
            nu=_interp(cfg.nu_start, cfg.nu_end, frac, log=True),
            eta_R0=cfg.eta_R0,
            eta_fL2=cfg.eta_fL2,
            eta_gradf=cfg.eta_gradf,
            eta_qpos=cfg.eta_qpos,
        )
        optim.zero_grad()
        loss, diag = loss_mod.assemble_loss(
            state_u, state_u0, state_D, f_bar, y, K_apply, dt, dx, weights,
            front_weight=front_weight,
            tls_rescale=cfg.tls_rescale,
        )
        loss.backward()
        # grad norm for diagnostics
        gn = math.sqrt(sum(
            (p.grad.detach() ** 2).sum().item()
            for p in params if p.grad is not None
        ))
        grad_norms.append(gn)
        if cfg.grad_clip is not None and cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        optim.step()

        if epoch % cfg.log_every == 0 or epoch == cfg.epochs - 1:
            entry = {
                "epoch": epoch,
                "lam": weights.lam, "mu": weights.mu, "nu": weights.nu,
                "grad_norm": gn,
                "elapsed": time.time() - t0,
                **diag,
            }
            history.append(entry)
            print(
                f"[train] ep={epoch:5d}/{cfg.epochs}  "
                f"elapsed={entry['elapsed']:6.1f}s  "
                f"L_pde={diag['L_pde_residual']:.3e}  "
                f"L_dat={diag['L_dat']:.3e}  "
                f"|grad|={gn:.2e}",
                flush=True,
            )
            for cb in callbacks:
                cb(epoch, f_bar, state_u, state_u0, state_D, entry)

    elapsed = time.time() - t0
    return {"history": history, "grad_norms": grad_norms, "elapsed": elapsed}

"""
E1: generic end-to-end recovery experiment.

Usage:
    python -m src.experiments.E1 <benchmark> [--epochs N --warm-epochs N ...]

where <benchmark> is one of the keys of src.benchmarks.REGISTRY.

For each benchmark we:
  1. generate synthetic data with multiple initial conditions,
  2. optionally add small Gaussian noise,
  3. train (theta, u, u0, D) via problem (P_bar^m) with the modified
     reaction term bar_f and the warm pre-fit stage,
  4. report the reaction-term errors (Linf/L2), the state error, the
     diffusion errors, the f-side quasipositivity violation, the state-negativity diagnostic, and -- for
     mass-conserving systems -- a mass-conservation diagnostic over time.
  5. save plots and a summary.json.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src import benchmarks as B  # noqa: E402
from src.chi import make_chi  # noqa: E402
from src.metrics import (  # noqa: E402
    reaction_term_errors,
    relative_state_error,
    state_negativity,
    quasipositivity_violation_of_f,
)
from src.modification import ModifiedReaction  # noqa: E402
from src.observation import (  # noqa: E402
    identity_K, subsample_K, fourier_truncate_K,
    identity_lift, subsample_lift, fourier_lift,
)
from src.param_class import ReactionMLP  # noqa: E402
from src.rd_solver import SolverGrid1D, solve_rd_1d  # noqa: E402
from src.training import TrainConfig, train  # noqa: E402
from src.utils.io import save_json  # noqa: E402


def make_data_generic(bench, n_ICs, nx, nt, noise_std, seed, diverse_ICs=False,
                      K_apply=None):
    """Use the benchmark's default_u0 generator with seed-shifted perturbations.

    The L ICs are obtained by calling default_u0 then applying small,
    deterministic spatial shifts / amplitude perturbations to ensure they are
    distinct enough to inform the optimisation.

    If `diverse_ICs=True` and the benchmark has a hand-designed diverse-IC
    generator (currently only mass_action), use that instead of perturbations.
    Provides structurally distinct ICs that probe d_n in independent regimes.

    The returned observations follow the measurement model of the paper,

        y^{m,l} = K^m u^{dagger,l} + xi^l,

    i.e. the noise is drawn in the *observation* space, after K^m has been
    applied. `K_apply=None` means the identity, for which this coincides with
    adding the noise on the reference grid. The arithmetic is kept in float64
    throughout and cast once by the caller.
    """
    grid = SolverGrid1D(L=bench.L, nx=nx)
    rng = np.random.default_rng(seed)
    t_eval = np.linspace(0.0, bench.T, nt)
    u_list, u0_list = [], []
    if diverse_ICs and bench.name == "mass_action":
        ic_pool = B.mass_action_diverse_ICs(grid.x, bench.L, n_ICs)  # (n_ICs, N, X)
        for l_ in range(n_ICs):
            u0 = ic_pool[l_]
            u0_list.append(u0)
            u = solve_rd_1d(bench.f, bench.d, u0, grid, t_eval)
            u_list.append(u)
    else:
        base_u0 = bench.default_u0(grid.x, rng)  # (N, nx)
        for l_ in range(n_ICs):
            sub_rng = np.random.default_rng(seed * 100 + l_)
            amp = 1.0 + 0.10 * sub_rng.normal(size=(bench.N, 1))
            shift = int(((l_ - n_ICs / 2) * grid.nx) // (4 * n_ICs))
            u0 = amp * np.roll(base_u0, shift, axis=-1)
            u0 = np.clip(u0, 0.0, None)
            u0_list.append(u0)
            u = solve_rd_1d(bench.f, bench.d, u0, grid, t_eval)
            u_list.append(u)
    u_data = np.stack(u_list, axis=0)
    u0_data = np.stack(u0_list, axis=0)
    # Observation-space noise: y = K u^dagger + xi. In float64, so that for
    # K = Id the arithmetic is bit-identical to adding the noise on the grid.
    if K_apply is None:
        Ku = u_data
    else:
        Ku = K_apply(torch.from_numpy(u_data)).numpy()
    noise = rng.normal(0.0, noise_std, size=Ku.shape)
    y = Ku + noise
    return grid, t_eval, u_data, u0_data, y


def plot_f_slices(bench, f_bar, U_grid_np, save_path):
    """Plot the recovered reaction along axis-aligned slices.

    For N=1 a single curve.  For N>=2: for each n, vary u_n on a 1D grid
    while keeping the other coords fixed at a representative point (the mean
    of the data range).
    """
    N = bench.N
    fig, axes = plt.subplots(1, N, figsize=(4.2 * N, 3.5), squeeze=False)
    axes = axes[0]
    u_mean = U_grid_np.mean(axis=0)  # (N,)
    u_range = (U_grid_np.min(axis=0), U_grid_np.max(axis=0))  # tuple of (N,)
    for n in range(N):
        u_axis = np.linspace(u_range[0][n], u_range[1][n], 401)
        U = np.tile(u_mean, (len(u_axis), 1))
        U[:, n] = u_axis
        with torch.no_grad():
            f_hat = f_bar(torch.tensor(U, dtype=torch.float32)).cpu().numpy()
        f_true = bench.f(U.T).T  # (P, N)
        ax = axes[n]
        ax.plot(u_axis, f_true[:, n], "k-", label=f"true $f_{n}$")
        ax.plot(u_axis, f_hat[:, n], "r--", label=fr"learned $\bar f_{{{n},\theta}}$")
        ax.axhline(0.0, color="gray", lw=0.5)
        ax.axvline(0.0, color="gray", lw=0.5)
        ax.set_xlabel(fr"$u_{{{n}}}$")
        ax.set_ylabel(fr"$f_{{{n}}}$")
        ax.legend(fontsize=8)
    fig.suptitle(f"{bench.name}: recovered reaction term (slices)")
    fig.tight_layout()
    fig.savefig(save_path, dpi=140)
    plt.close(fig)


def plot_mass(bench, u_true, u_hat, dx, save_path):
    """Mass diagnostic: int sum_n c_n u_n(t, x) dx vs t, for both u_true and u_hat.

    If bench.mass_weights is None, plot raw int sum_n u_n dx.
    """
    c = bench.mass_weights if bench.mass_weights is not None else np.ones(bench.N)
    L, T, N, X = u_true.shape
    mass_true = (u_true * c[None, None, :, None]).sum(axis=2).sum(axis=-1) * dx  # (L, T)
    mass_hat = (u_hat * c[None, None, :, None]).sum(axis=2).sum(axis=-1) * dx
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for l_ in range(L):
        ax.plot(mass_true[l_], "k-", lw=1, label="true" if l_ == 0 else None)
        ax.plot(mass_hat[l_], "r--", lw=1, label="recovered" if l_ == 0 else None)
    ax.set_xlabel("time index"); ax.set_ylabel(r"$\int \sum_n c_n u_n\, dx$")
    ax.set_title(f"{bench.name}: mass diagnostic")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("bench_name", choices=list(B.REGISTRY.keys()))
    parser.add_argument("--epochs", type=int, default=1500)
    parser.add_argument("--warm-epochs", type=int, default=250)
    parser.add_argument("--n-ICs", type=int, default=4)
    parser.add_argument("--nx", type=int, default=129)
    parser.add_argument("--nt", type=int, default=81)
    parser.add_argument("--T", type=float, default=None,
                        help="override bench.T")
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--activation", default="relu")
    parser.add_argument("--chi-kind", default="quintic")
    parser.add_argument("--eps", type=float, default=0.05)
    parser.add_argument("--noise-std", type=float, default=1e-3)
    parser.add_argument("--lam-end", type=float, default=1000.0)
    parser.add_argument("--mu-end", type=float, default=1000.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--enabled", type=int, default=1)
    parser.add_argument("--tls-rescale", action="store_true",
                        help="Enable per-species TLS-flavor Mahalanobis "
                             "rescaling of the PDE residual. Equivalent to "
                             "an L^2-equivalent reweighting; the (P_bar^m) "
                             "framework is unchanged.")
    parser.add_argument("--share-D", action="store_true",
                        help="Share a single diffusion estimate D in R^N "
                             "across all L initial conditions. Exploits the "
                             "prior that all ICs come from the same physical "
                             "RD system; reduces D's parameter count from "
                             "L*N to N and removes an EIV degree of freedom.")
    parser.add_argument("--D-init-value", type=float, default=None,
                        help="Override the default cold-start init of D = "
                             "bench.d / 5 with a uniform scalar value across "
                             "all species. Use to test whether D is "
                             "convergent-to-truth from a warm prior. "
                             "Recommended values: 0.01 (typical RD diffusion), "
                             "or a known order-of-magnitude prior.")
    parser.add_argument("--d-override", type=str, default=None,
                        help="Comma-separated d-values to override bench.d. "
                             "Example: '0.01,0.01,0.05' for B5 with d_C boosted. "
                             "Length must match bench.N.")
    parser.add_argument("--diverse-ICs", action="store_true",
                        help="Use hand-designed diverse initial conditions "
                             "for the benchmark instead of the default scheme "
                             "of small perturbations around one base IC. "
                             "Currently only B5 (mass_action) has a custom set.")
    parser.add_argument("--eta-gradf", type=float, default=None,
                        help="Override the gradient-penalty weight "
                             "eta_gradf (default 1e-3). Larger values "
                             "force a smoother f_bar (less EIV absorption).")
    parser.add_argument("--eta-R0", type=float, default=None,
                        help="Override the R0 weight (default 1e-6).")
    parser.add_argument("--D-refine-ls", action="store_true",
                        help="After Adam training completes, run one "
                             "closed-form least-squares D update at the "
                             "current (theta, state_u). Block coordinate "
                             "descent finisher; gives exact arg-min in D "
                             "of (P_bar^m) at the converged (theta, u).")
    parser.add_argument("--K-kind", choices=["identity", "subsample", "fourier"],
                        default="identity",
                        help="observation operator K^m used in the data-fidelity term")
    parser.add_argument("--K-stride", type=int, default=2,
                        help="stride for K=subsample")
    parser.add_argument("--K-modes", type=int, default=16,
                        help="number of retained low-frequency modes for K=fourier")
    parser.add_argument(
        "--front-weight", choices=["none", "grad", "lap"], default="none",
        help="Spatial weight applied to the PDE residual: 'none' (default), "
             "'grad' (epsilon_w + |grad_x u_true|), or 'lap' (epsilon_w + |Lap u_true|). "
             "The weight has a strictly positive floor epsilon_w so the weighted "
             "L^2 norm is equivalent to the unweighted L^2 norm and the (P_bar^m) "
             "framework's space setup is preserved.",
    )
    parser.add_argument("--front-weight-eps", type=float, default=1.0,
                        help="positive floor epsilon_w for the front weight")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    n_thr = int(os.environ.get("TORCH_NUM_THREADS", "4"))
    torch.set_num_threads(n_thr)

    bench_kwargs = {}
    if args.T is not None:
        bench_kwargs["T"] = args.T
    if args.d_override is not None:
        d_vals = tuple(float(x) for x in args.d_override.split(","))
        bench_kwargs["d"] = d_vals
    bench = B.REGISTRY[args.bench_name](**bench_kwargs)  # type: ignore
    out_dir = args.out or f"runs/E1_{args.bench_name}"
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    # Observation operator K^m and its right inverse (K^m)^dagger. Constructed
    # before the data so that the measurement noise can be drawn in the
    # observation space (y = K u^dagger + xi, as in the paper). No RNG is
    # consumed here, so the stream seen by make_data_generic is unchanged.
    if args.K_kind == "identity":
        K_apply = identity_K
        K_lift = identity_lift
    elif args.K_kind == "subsample":
        K_apply = subsample_K(args.K_stride)
        K_lift = subsample_lift(args.K_stride, args.nx)
    elif args.K_kind == "fourier":
        K_apply = fourier_truncate_K(args.K_modes)
        K_lift = fourier_lift(args.K_modes)
    else:
        raise ValueError(args.K_kind)

    grid, t_eval, u_true, u0_true, y_np_K = make_data_generic(
        bench, args.n_ICs, args.nx, args.nt, args.noise_std, args.seed,
        diverse_ICs=bool(args.diverse_ICs), K_apply=K_apply,
    )
    dt = float(t_eval[1] - t_eval[0])
    dx = float(grid.dx)

    # Data-consistent initialisation: u_init on the reference grid with
    # K^m u_init = y^m, so that no information beyond the measurements enters
    # the warm-up state. For K^m = Id this is the data itself.
    y = torch.tensor(y_np_K, dtype=torch.float32)
    u_init = K_lift(y)
    state_u = u_init.clone().detach().requires_grad_(True)
    state_u0 = u_init[:, 0].clone().detach().requires_grad_(True)
    if args.D_init_value is not None:
        init_d = np.full(bench.N, float(args.D_init_value), dtype=np.float64)
    else:
        init_d = np.maximum(1e-3, bench.d / 5.0)
    pre = np.log(np.expm1(init_d)).astype(np.float32)  # (N,)
    if args.share_D:
        # Single global D in R^N, shared across all L initial conditions.
        state_D = torch.tensor(pre.copy(), requires_grad=True)
    else:
        # Per-IC D in R^{L x N}; paper's nominal formulation.
        state_D = torch.tensor(
            np.broadcast_to(pre, (args.n_ICs, bench.N)).copy(),
            requires_grad=True,
        )

    f_theta = ReactionMLP(N=bench.N, width=args.width, depth=args.depth,
                          activation=args.activation)
    chi = make_chi(args.chi_kind, eps=args.eps)
    f_bar = ModifiedReaction(f_theta, chi, enabled=bool(args.enabled))

    cfg_kwargs = dict(
        epochs=args.epochs,
        log_every=max(args.epochs // 20, 1),
        warm_pdefit_epochs=args.warm_epochs,
        lam_end=args.lam_end,
        mu_end=args.mu_end,
        tls_rescale=bool(args.tls_rescale),
    )
    if args.eta_gradf is not None:
        cfg_kwargs["eta_gradf"] = float(args.eta_gradf)
    if args.eta_R0 is not None:
        cfg_kwargs["eta_R0"] = float(args.eta_R0)
    cfg = TrainConfig(**cfg_kwargs)
    print(f"[E1-{args.bench_name}] L={args.n_ICs} T={args.nt} X={args.nx} "
          f"dt={dt:.3f} dx={dx:.3f} N={bench.N}")
    print(f"[E1-{args.bench_name}] f_theta params: {f_theta.num_params}  enabled={bool(args.enabled)}")

    front_weight = None
    if args.front_weight != "none":
        # Compute the spatial weight from the noiseless reference u_true so it
        # is a fixed property of the experimental design (not co-trained).
        # The weight has a strictly positive floor epsilon_w so that the
        # weighted L^2 norm is equivalent to the unweighted L^2 norm: the
        # underlying Banach space W is unchanged and the convergence theorem
        # applies for this choice of norm.
        u_ref = torch.tensor(u_true, dtype=torch.float32)  # (L, T, N, X)
        if args.front_weight == "grad":
            # |grad_x u| via second-order centered differences, axis -1.
            grad_x = torch.zeros_like(u_ref)
            grad_x[..., 1:-1] = (u_ref[..., 2:] - u_ref[..., :-2]) / (2 * dx)
            grad_x[..., 0]    = (u_ref[..., 1] - u_ref[..., 0]) / dx
            grad_x[..., -1]   = (u_ref[..., -1] - u_ref[..., -2]) / dx
            magnitude = torch.abs(grad_x)
        else:  # "lap"
            lap = torch.zeros_like(u_ref)
            lap[..., 1:-1] = (u_ref[..., 2:] - 2*u_ref[..., 1:-1] + u_ref[..., :-2]) / dx**2
            lap[..., 0]    = (2*u_ref[..., 1] - 2*u_ref[..., 0]) / dx**2
            lap[..., -1]   = (2*u_ref[..., -2] - 2*u_ref[..., -1]) / dx**2
            magnitude = torch.abs(lap)
        front_weight = args.front_weight_eps + magnitude
        # Normalize so the *average* weight equals 1 (preserves overall scale
        # of L_pde_residual; only the spatial reweighting changes).
        front_weight = front_weight / front_weight.mean()
        print(f"[E1-{args.bench_name}] front_weight={args.front_weight} "
              f"eps={args.front_weight_eps} "
              f"range=[{float(front_weight.min()):.3f}, {float(front_weight.max()):.3f}]")
    out = train(f_bar, state_u, state_u0, state_D, y, K_apply, dt, dx, cfg,
                front_weight=front_weight)

    if args.D_refine_ls:
        # Block-coordinate-descent finisher on D: at converged (theta, u),
        # the PDE residual is linear in D and the (P_bar^m) loss minimised
        # over D alone has a closed-form least-squares solution. Replace
        # state_D with the per-species LS value to extract the exact
        # arg-min in D at the converged (theta, u).
        from src.loss import laplacian_1d_neumann_torch, time_derivative
        with torch.no_grad():
            du_dt_ls = time_derivative(state_u, dt)
            lap_ls = laplacian_1d_neumann_torch(state_u, dx)
            u_perm = state_u.permute(0, 1, 3, 2).contiguous()
            f_vals_ls = f_bar(u_perm).permute(0, 1, 3, 2).contiguous()
            resid_no_D = du_dt_ls - f_vals_ls  # (L, T, N, X)
            D_ls = np.zeros(bench.N, dtype=np.float64)
            for n in range(bench.N):
                num = (lap_ls[:, :, n, :] * resid_no_D[:, :, n, :]).sum().item()
                den = (lap_ls[:, :, n, :] ** 2).sum().item()
                D_ls[n] = num / max(den, 1e-12)
            # Clamp to positive (softplus domain) and invert softplus.
            D_ls_clamped = np.maximum(D_ls, 1e-6)
            pre_ls = np.log(np.expm1(D_ls_clamped)).astype(np.float32)
            if state_D.dim() == 1:
                state_D.data = torch.tensor(pre_ls)
            else:
                state_D.data = torch.tensor(
                    np.broadcast_to(pre_ls, (args.n_ICs, bench.N)).copy()
                )
            print(f"[E1] D-refine-LS: D_ls = {D_ls.tolist()}", flush=True)

    with torch.no_grad():
        D_hat_raw = torch.nn.functional.softplus(state_D).cpu().numpy()
        # Normalize to (L, N) for downstream reporting regardless of whether
        # D was tied across ICs or kept per-IC.
        if D_hat_raw.ndim == 1:
            D_hat = np.broadcast_to(D_hat_raw, (args.n_ICs, bench.N)).copy()
        else:
            D_hat = D_hat_raw
        u_hat = state_u.detach().cpu().numpy()

    # Evaluation grid: per-species range padded by 5%
    U_grid_np_list = []
    for n in range(bench.N):
        mn = float(u_true[:, :, n, :].min())
        mx = float(u_true[:, :, n, :].max())
        pad = 0.05 * max(1e-6, mx - mn)
        # Sample uniformly on the per-species range
        U_grid_np_list.append(np.linspace(mn - pad, mx + pad, 2000))
    U_grid_np = np.stack([
        np.random.default_rng(args.seed + i).permutation(arr)
        for i, arr in enumerate(U_grid_np_list)
    ], axis=-1)  # (P, N)
    U_grid = torch.tensor(U_grid_np, dtype=torch.float32)
    f_errs = reaction_term_errors(bench.f, f_bar, U_grid)
    q_viol = quasipositivity_violation_of_f(f_bar, N=bench.N,
                                            hi=float(u_true.max()) + 0.1)

    summary = {
        "args": vars(args),
        "bench": {"name": bench.name, "d_true": bench.d.tolist(),
                  "L": bench.L, "T": bench.T, "N": bench.N,
                  "mass_weights": (bench.mass_weights.tolist()
                                   if bench.mass_weights is not None else None)},
        "f_errors": f_errs,
        "state_error_rel": relative_state_error(u_hat, u_true),
        "D_hat_mean_per_species": D_hat.mean(axis=0).tolist(),
        "D_hat_per_IC": D_hat.tolist(),
        "D_true": bench.d.tolist(),
        "state_negativity_uhat": state_negativity(u_hat),
        "state_negativity_utrue": state_negativity(u_true),
        "qpos_viol_of_f_bar": q_viol,
        "elapsed_sec": out["elapsed"],
    }
    save_json(os.path.join(out_dir, "summary.json"), summary)

    # Save the trained network so that further reaction-term metrics (e.g.
    # the generalization-tube error) can be computed offline.
    torch.save({"f_theta": f_theta.state_dict(),
                "chi_kind": args.chi_kind, "eps": args.eps,
                "enabled": bool(args.enabled),
                "activation": args.activation,
                "N": bench.N, "width": args.width, "depth": args.depth},
               os.path.join(out_dir, "model.pt"))

    plot_f_slices(bench, f_bar, U_grid_np, os.path.join(out_dir, "f_recovery.png"))
    plot_mass(bench, u_true, u_hat, dx, os.path.join(out_dir, "mass.png"))

    # Loss curves
    h = out["history"]
    eps_e = [e["epoch"] for e in h]
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.semilogy(eps_e, [e["L_pde_residual"] for e in h], label="PDE residual")
    ax.semilogy(eps_e, [e["L_pde_ic"] for e in h], label="IC mismatch")
    ax.semilogy(eps_e, [e["L_dat"] for e in h], label="Data fidelity")
    ax.set_xlabel("epoch"); ax.set_ylabel("loss component"); ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "loss_curves.png"), dpi=140)
    plt.close(fig)

    print(f"[E1-{args.bench_name}] f Linf: {f_errs['Linf']:.4f}  L2: {f_errs['L2']:.4f}")
    print(f"[E1-{args.bench_name}] state err (rel): {summary['state_error_rel']:.4f}")
    print(f"[E1-{args.bench_name}] D_hat per species (mean over IC): {summary['D_hat_mean_per_species']}")
    print(f"[E1-{args.bench_name}] D_true:                          {bench.d.tolist()}")
    print(f"[E1-{args.bench_name}] qpos viol of bar_f: {q_viol['max']:.3e}")
    print(f"[E1-{args.bench_name}] state negativity (u_hat / u_true): "
          f"{summary['state_negativity_uhat']:.3e} / {summary['state_negativity_utrue']:.3e}")
    print(f"[E1-{args.bench_name}] elapsed: {out['elapsed']:.1f} s")
    return summary


if __name__ == "__main__":
    main()

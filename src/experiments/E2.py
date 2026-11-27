"""
E2: constrained vs unconstrained side-by-side comparison.

Runs the same pipeline on the same data with identical seeds and
hyperparameters in up to three arms: with the modification map
(constrained: bar_f = mod(f_theta)), without it (unconstrained: f_theta), and
without it but with the soft quasipositivity penalty in the loss (soft).

Besides the recovery quality, it reports
  - qpos violation of the *learned* reaction term (always 0 for constrained;
    typically non-zero for unconstrained on regions of U not visited by the
    data),
  - state-negativity of the *learned* state and of forward-rollouts on a held-
    out hard initial condition (small initial values near the positive-orthant
    boundary, where the unconstrained baseline is known to fail).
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
from src.observation import identity_K  # noqa: E402
from src.param_class import ReactionMLP  # noqa: E402
from src.rd_solver import SolverGrid1D, solve_rd_1d  # noqa: E402
from src.training import TrainConfig, train  # noqa: E402
from src.utils.io import save_json  # noqa: E402

from src.experiments.E1 import make_data_generic  # noqa: E402


def run_one(enabled, bench, y, u_true, u0_true, dt, dx, args, eta_qpos=0.0):
    """One training arm.

    `enabled` selects the modification map; `eta_qpos` adds the soft
    quasipositivity penalty to the *loss only*. The soft arm is
    (enabled=False, eta_qpos>0): no modification map, violations merely
    penalised.

    Merge-compatibility: the data and the network initialisation are both
    fixed before the loss is ever evaluated -- `make_data_generic` is
    deterministic in (bench, n_ICs, nx, nt, noise_std, seed), and this
    function re-seeds torch before constructing `ReactionMLP`. So a soft-only
    run at a given seed sees bit-identical data *and* identical init weights
    to the constrained/unconstrained runs at that seed, and can be merged with
    an existing sweep instead of forcing a re-run of all arms. This holds only
    as long as `eta_qpos` never touches model construction.
    """
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    state_u = torch.tensor(y.cpu().numpy().copy(), dtype=torch.float32, requires_grad=True)
    state_u0 = torch.tensor(y[:, 0].cpu().numpy().copy(), dtype=torch.float32, requires_grad=True)
    init_d = np.maximum(1e-3, bench.d / 5.0)
    pre = np.log(np.expm1(init_d)).astype(np.float32)
    state_D = torch.tensor(np.broadcast_to(pre, (args.n_ICs, bench.N)).copy(),
                          requires_grad=True)

    f_theta = ReactionMLP(N=bench.N, width=args.width, depth=args.depth,
                          activation=args.activation)
    chi = make_chi(args.chi_kind, eps=args.eps)
    f_bar = ModifiedReaction(f_theta, chi, enabled=enabled)

    cfg = TrainConfig(
        epochs=args.epochs, log_every=max(args.epochs // 20, 1),
        warm_pdefit_epochs=args.warm_epochs,
        lam_end=args.lam_end, mu_end=args.mu_end,
        eta_qpos=eta_qpos,
    )
    print(f"[E2-{bench.name}] enabled={enabled} eta_qpos={eta_qpos} START")
    out = train(f_bar, state_u, state_u0, state_D, y, identity_K, dt, dx, cfg)

    with torch.no_grad():
        D_hat = torch.nn.functional.softplus(state_D).cpu().numpy()
        u_hat = state_u.detach().cpu().numpy()

    # Evaluation on the data range
    U_grid_np_list = []
    for n in range(bench.N):
        mn = float(u_true[:, :, n, :].min())
        mx = float(u_true[:, :, n, :].max())
        pad = 0.05 * max(1e-6, mx - mn)
        U_grid_np_list.append(np.linspace(mn - pad, mx + pad, 2000))
    U_grid_np = np.stack(
        [np.random.default_rng(args.seed + i).permutation(arr)
         for i, arr in enumerate(U_grid_np_list)], axis=-1,
    )
    U_grid = torch.tensor(U_grid_np, dtype=torch.float32)
    f_errs = reaction_term_errors(bench.f, f_bar, U_grid)
    q_viol = quasipositivity_violation_of_f(f_bar, N=bench.N,
                                            hi=float(u_true.max()) + 0.1)

    # Held-out hard forward rollout: a near-boundary IC that stresses qpos.
    # We use a small initial amplitude (some species nearly zero) and forward-
    # integrate using the learned (bar_f, D_hat_mean) with the same reference
    # solver.
    grid = SolverGrid1D(L=bench.L, nx=args.nx)
    x = grid.x
    rng = np.random.default_rng(args.seed + 7777)
    base = bench.default_u0(x, rng).copy()
    # Push each species down toward 0, varying which one is small per row
    hard_ICs = []
    for n in range(bench.N):
        u0_hard = base.copy()
        u0_hard[n] *= 0.05  # species n nearly zero
        hard_ICs.append(u0_hard)

    def f_rollout(u_np):
        """Numpy interface to the learned reaction term."""
        # u_np: (N, X). Apply f_bar pointwise over X (so input shape (X, N)).
        ut = torch.tensor(u_np.T, dtype=torch.float32)
        with torch.no_grad():
            v = f_bar(ut).cpu().numpy().T
        return v

    D_mean = D_hat.mean(axis=0)
    t_eval_hard = np.linspace(0.0, bench.T, args.nt)
    hard_rollouts = []
    for u0_hard in hard_ICs:
        u_pred = solve_rd_1d(f_rollout, D_mean, u0_hard, grid, t_eval_hard)
        hard_rollouts.append(u_pred)
    hard_rollouts = np.stack(hard_rollouts, axis=0)  # (N, T, N, X)

    return {
        "enabled": enabled,
        "eta_qpos": eta_qpos,
        "f_errors": f_errs,
        "state_error_rel": relative_state_error(u_hat, u_true),
        "D_hat_mean_per_species": D_hat.mean(axis=0).tolist(),
        "D_true": bench.d.tolist(),
        "state_negativity_uhat": state_negativity(u_hat),
        "state_negativity_hard": state_negativity(hard_rollouts),
        "hard_rollouts": hard_rollouts,
        "qpos_viol_of_f_bar": q_viol,
        "elapsed_sec": out["elapsed"],
        "f_bar": f_bar,
        "u_hat": u_hat,
        "history": out["history"],
        "U_grid_np": U_grid_np,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("bench_name", choices=list(B.REGISTRY.keys()))
    parser.add_argument("--epochs", type=int, default=1500)
    parser.add_argument("--warm-epochs", type=int, default=250)
    parser.add_argument("--n-ICs", type=int, default=4)
    parser.add_argument("--nx", type=int, default=129)
    parser.add_argument("--nt", type=int, default=81)
    parser.add_argument("--T", type=float, default=None)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--activation", default="relu")
    parser.add_argument("--chi-kind", default="quintic")
    parser.add_argument("--eps", type=float, default=0.05)
    parser.add_argument("--noise-std", type=float, default=1e-3)
    parser.add_argument("--lam-end", type=float, default=1000.0)
    parser.add_argument("--mu-end", type=float, default=1000.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    parser.add_argument(
        "--arms", default="con,uncon",
        help="comma-separated subset of {con,uncon,soft} to run "
             "(default: con,uncon). 'soft' is the "
             "penalty-method baseline: no modification map, quasipositivity "
             "violations penalised in the loss with weight --soft-weight. "
             "Arms are written to disjoint keys of summary.json, so a "
             "soft-only run can be merged into an existing sweep.")
    parser.add_argument(
        "--soft-weight", type=float, default=1.0,
        help="weight eta_qpos of the soft quasipositivity penalty, used only "
             "when 'soft' is among --arms (default: 1.0)")
    args = parser.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    unknown = set(arms) - {"con", "uncon", "soft"}
    if unknown:
        parser.error(f"unknown arm(s): {sorted(unknown)}")

    n_thr = int(os.environ.get("TORCH_NUM_THREADS", "8"))
    torch.set_num_threads(n_thr)

    bench = B.REGISTRY[args.bench_name]()
    if args.T is not None:
        bench = B.REGISTRY[args.bench_name](T=args.T)  # type: ignore
    out_dir = args.out or f"runs/E2_{args.bench_name}"
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    grid, t_eval, u_true, u0_true, y_np = make_data_generic(
        bench, args.n_ICs, args.nx, args.nt, args.noise_std, args.seed,
    )
    dt = float(t_eval[1] - t_eval[0])
    dx = float(grid.dx)
    y = torch.tensor(y_np, dtype=torch.float32)

    results = {}
    if "con" in arms:
        results["constrained"] = run_one(
            True, bench, y, u_true, u0_true, dt, dx, args)
    if "uncon" in arms:
        results["unconstrained"] = run_one(
            False, bench, y, u_true, u0_true, dt, dx, args)
    if "soft" in arms:
        results["soft"] = run_one(
            False, bench, y, u_true, u0_true, dt, dx, args,
            eta_qpos=args.soft_weight)

    def _scrub(r):
        return {k: v for k, v in r.items()
                if k not in ("f_bar", "u_hat", "history", "hard_rollouts", "U_grid_np")}

    # Merge into an existing summary.json rather than overwriting it, so that
    # a soft-only run can be added to a completed con/uncon sweep without
    # discarding it. Only the arms just run are replaced.
    summary_path = os.path.join(out_dir, "summary.json")
    payload = {}
    if os.path.exists(summary_path):
        import json
        with open(summary_path) as fh:
            payload = json.load(fh)
    payload["args"] = vars(args)
    payload["bench"] = {"name": bench.name, "N": bench.N,
                        "d_true": bench.d.tolist()}
    for key, r in results.items():
        payload[key] = _scrub(r)
    save_json(summary_path, payload)

    # Save each arm's trained network so that further reaction-term metrics
    # (e.g. the generalization-tube error) can be computed offline with
    # analysis/compute_on_manifold.py. Writing the checkpoints does not affect
    # training or any reported number.
    for key, r in results.items():
        fb = r["f_bar"]
        torch.save({"f_theta": fb.f_theta.state_dict(),
                    "chi_kind": args.chi_kind, "eps": args.eps,
                    "enabled": bool(r["enabled"]),
                    "activation": args.activation,
                    "N": bench.N, "width": args.width, "depth": args.depth},
                   os.path.join(out_dir, f"model_{key}.pt"))

    # Plot styles per arm; the figures render whichever arms were run.
    STYLE = {"constrained":   ("r--", "r-",  "constrained"),
             "unconstrained": ("b:",  "b--", "unconstrained"),
             "soft":          ("g-.", "g-.", "soft penalty")}
    order = [k for k in ("constrained", "unconstrained", "soft") if k in results]
    ref = results[order[0]]

    # ---- figure 1: side-by-side f slices ----
    N = bench.N
    fig, axes = plt.subplots(1, N, figsize=(4.2 * N, 3.5), squeeze=False)
    axes = axes[0]
    u_range = (ref["U_grid_np"].min(axis=0), ref["U_grid_np"].max(axis=0))
    u_mean = ref["U_grid_np"].mean(axis=0)
    for n in range(N):
        u_axis = np.linspace(u_range[0][n], u_range[1][n], 401)
        U = np.tile(u_mean, (len(u_axis), 1))
        U[:, n] = u_axis
        Ut = torch.tensor(U, dtype=torch.float32)
        f_true = bench.f(U.T).T
        ax = axes[n]
        ax.plot(u_axis, f_true[:, n], "k-", label="true")
        for key in order:
            with torch.no_grad():
                f_k = results[key]["f_bar"](Ut).cpu().numpy()
            style, _, label = STYLE[key]
            ax.plot(u_axis, f_k[:, n], style, label=label)
        ax.axhline(0.0, color="gray", lw=0.5)
        ax.axvline(0.0, color="gray", lw=0.5)
        ax.set_xlabel(fr"$u_{{{n}}}$"); ax.set_ylabel(fr"$f_{{{n}}}$")
        ax.legend(fontsize=8)
    fig.suptitle(f"{bench.name}: reaction term by arm ({', '.join(order)})")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "f_compare.png"), dpi=140)
    plt.close(fig)

    # ---- figure 2: hard-rollout state-negativity over time ----
    fig, axes = plt.subplots(1, N, figsize=(4.2 * N, 3.5), squeeze=False)
    axes = axes[0]
    t_axis = np.arange(args.nt)
    for n in range(N):
        ax = axes[n]
        # For each hard IC (one per species pinned near 0), plot min u_n over x
        for k in range(N):
            for key in order:
                _, style, label = STYLE[key]
                u_k = results[key]["hard_rollouts"][k]   # (T, N, X)
                ax.plot(t_axis, u_k[:, n, :].min(axis=-1), style, alpha=0.7,
                        label=f"{label} (hard IC#{k})" if k == 0 else None)
        ax.axhline(0.0, color="k", lw=0.5)
        ax.set_xlabel("t index"); ax.set_ylabel(fr"min$_x\,u_{{{n}}}$")
        ax.set_title(fr"species $u_{{{n}}}$ minimum over x")
        if n == 0:
            ax.legend(fontsize=7)
    fig.suptitle(f"{bench.name}: hard-IC rollout, minimum-over-x by species")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "hard_rollout_min.png"), dpi=140)
    plt.close(fig)

    # ---- print summary table ----
    def _fmt(r, lbl):
        print(f"  {lbl:14s}: "
              f"f_L2={r['f_errors']['L2']:.3f}  "
              f"state_err={r['state_error_rel']:.4f}  "
              f"qpos_viol_f={r['qpos_viol_of_f_bar']['max']:.3e}  "
              f"state_neg(uhat)={r['state_negativity_uhat']:.3e}  "
              f"state_neg(hard)={r['state_negativity_hard']:.3e}")

    print("=" * 78)
    for key in order:
        _fmt(results[key], key)


if __name__ == "__main__":
    main()

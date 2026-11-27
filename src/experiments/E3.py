"""
E3: chi sensitivity + vanishing-gradient study.

For each combination of (chi kind, eps), train the same SIR pipeline and log:
  - per-epoch gradient norm of the loss w.r.t. theta + the state variables;
  - per-epoch L_pde_residual and L_dat;
  - final f L_inf, L_2, state error, qpos viol of bar_f,
    state-negativity of u_hat.

The output is two aggregated figures:
  (A) final L_2(f) and qpos-violation vs eps, with one curve per chi kind;
  (B) median gradient-norm-during-training vs eps, per chi kind.

This tests whether the transition function hinders gradient-based training
(e.g. through vanishing gradients).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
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
from src.training import TrainConfig, train  # noqa: E402
from src.utils.io import save_json  # noqa: E402

from src.experiments.E1 import make_data_generic  # noqa: E402


def run_one_cell(chi_kind, eps, bench, y, u_true, dt, dx, args):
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
    chi = make_chi(chi_kind, eps=eps)
    f_bar = ModifiedReaction(f_theta, chi, enabled=True)

    cfg = TrainConfig(
        epochs=args.epochs, log_every=max(args.epochs // 20, 1),
        warm_pdefit_epochs=args.warm_epochs,
        lam_end=args.lam_end, mu_end=args.mu_end,
    )
    print(f"[E3 cell] chi={chi_kind:10s} eps={eps:.3f} START", flush=True)
    out = train(f_bar, state_u, state_u0, state_D, y, identity_K, dt, dx, cfg)

    with torch.no_grad():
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

    # Gradient norm statistics. The subsampled `history` version is kept for
    # comparability with earlier runs, but it spans the whole all-at-once
    # phase, over which lam^m, mu^m, nu^m are ramped -- so it mixes gradient
    # norms of non-comparable objectives. The tail statistics are taken over
    # the final epochs, where the schedules sit at their end values and the
    # objective is fixed.
    gn = np.array([h["grad_norm"] for h in out["history"]])
    gn_all = np.asarray(out["grad_norms"], dtype=float)
    tail100 = gn_all[-min(100, len(gn_all)):]
    tail_quarter = gn_all[-max(len(gn_all) // 4, 1):]
    return {
        "chi_kind": chi_kind, "eps": eps,
        "f_Linf": f_errs["Linf"], "f_L2": f_errs["L2"],
        "state_err": relative_state_error(u_hat, u_true),
        "qpos_viol_f": q_viol["max"],
        "state_neg_uhat": state_negativity(u_hat),
        "grad_norm_median": float(np.median(gn)),
        "grad_norm_p10":   float(np.percentile(gn, 10)),
        "grad_norm_p90":   float(np.percentile(gn, 90)),
        "grad_norm_median_allep": float(np.median(gn_all)),
        "grad_norm_median_tail100": float(np.median(tail100)),
        "grad_norm_p10_tail100":   float(np.percentile(tail100, 10)),
        "grad_norm_p90_tail100":   float(np.percentile(tail100, 90)),
        "grad_norm_median_tail25pc": float(np.median(tail_quarter)),
        "grad_norm_final": float(gn_all[-1]),
        "n_epochs_logged": int(len(gn_all)),
        "elapsed": out["elapsed"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench-name", default="sir")
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--warm-epochs", type=int, default=300)
    parser.add_argument("--n-ICs", type=int, default=4)
    parser.add_argument("--nx", type=int, default=129)
    parser.add_argument("--nt", type=int, default=81)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--activation", default="relu")
    parser.add_argument("--noise-std", type=float, default=1e-3)
    parser.add_argument("--lam-end", type=float, default=1000.0)
    parser.add_argument("--mu-end", type=float, default=1000.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="runs/E3")
    parser.add_argument("--chi-kinds", nargs="+",
                        default=["mollified", "tanh", "quintic", "hard"])
    parser.add_argument("--eps-list", nargs="+", type=float,
                        default=[0.5, 0.2, 0.1, 0.05, 0.02])
    args = parser.parse_args()

    n_thr = int(os.environ.get("TORCH_NUM_THREADS", "8"))
    torch.set_num_threads(n_thr)

    Path(args.out).mkdir(parents=True, exist_ok=True)

    bench = B.REGISTRY[args.bench_name]()
    grid, t_eval, u_true, u0_true, y_np = make_data_generic(
        bench, args.n_ICs, args.nx, args.nt, args.noise_std, args.seed,
    )
    dt = float(t_eval[1] - t_eval[0]); dx = float(grid.dx)
    y = torch.tensor(y_np, dtype=torch.float32)

    t0 = time.time()
    results = []
    for chi_kind in args.chi_kinds:
        for eps in args.eps_list:
            cell = run_one_cell(chi_kind, eps, bench, y, u_true, dt, dx, args)
            results.append(cell)
            print(f"  -> f_L2={cell['f_L2']:.3f}  f_Linf={cell['f_Linf']:.3f}  "
                  f"qpos_viol={cell['qpos_viol_f']:.2e}  "
                  f"grad_med_tail100={cell['grad_norm_median_tail100']:.2e}  "
                  f"el={cell['elapsed']:.1f}s", flush=True)
            save_json(os.path.join(args.out, "results.json"),
                      {"args": vars(args), "results": results,
                       "elapsed_total": time.time() - t0})

    # ---- aggregated plots ----
    def _idx(kind):
        return [r for r in results if r["chi_kind"] == kind]

    colors = {"mollified": "C0", "tanh": "C1", "quintic": "C2", "hard": "C3"}

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    ax0, ax1, ax2 = axes

    for kind in args.chi_kinds:
        rows = sorted(_idx(kind), key=lambda r: r["eps"])
        eps = [r["eps"] for r in rows]
        c = colors.get(kind, "k")
        ax0.loglog(eps, [r["f_L2"] for r in rows], "o-", color=c, label=kind)
        ax1.semilogx(eps, [r["qpos_viol_f"] for r in rows], "o-", color=c, label=kind)
        ax2.loglog(eps, [r["grad_norm_median_tail100"] for r in rows], "o-", color=c, label=kind)

    ax0.set_xlabel(r"$\epsilon$"); ax0.set_ylabel(r"final $\|\,f-\bar f\,\|_{L^2}$")
    ax1.set_xlabel(r"$\epsilon$"); ax1.set_ylabel(r"qpos violation of $\bar f$")
    ax2.set_xlabel(r"$\epsilon$"); ax2.set_ylabel(r"median $\|\nabla L\|$, final 100 epochs")
    for ax in (ax0, ax1, ax2):
        ax.legend(fontsize=8); ax.grid(True, which="both", alpha=0.3)
    fig.suptitle(rf"E3 -- $\chi$ sensitivity on {args.bench_name}")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "E3_summary.png"), dpi=140)
    plt.close(fig)

    print(f"[E3] total elapsed: {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()

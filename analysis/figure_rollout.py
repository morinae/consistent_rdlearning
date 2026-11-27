"""
Figure 1: stress roll-outs on B4 (SIR).

A constrained and an unconstrained model are trained on B4 (seed 0, recipe
of the paper) and both learned systems are integrated from the stress
initial conditions, in which one species at a time is scaled down to 5% of
its default amplitude. The figure shows, for each species n, the minimum
over x of u_n in the roll-out where species n was scaled down.

The trained pair is retrained for the figure and is not one of the seeds of
the comparison runs. Training is deterministic, and the roll-outs are cached
in results/figure_rollout/, so the figure is redrawn without retraining
unless --retrain is given. The [minima] lines printed below are the values
quoted in the caption.

Output: figures/figure1_rollout.png
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import benchmarks as B  # noqa: E402
from src.chi import make_chi  # noqa: E402
from src.modification import ModifiedReaction  # noqa: E402
from src.observation import identity_K  # noqa: E402
from src.param_class import ReactionMLP  # noqa: E402
from src.rd_solver import SolverGrid1D, solve_rd_1d  # noqa: E402
from src.training import TrainConfig, train  # noqa: E402

from src.experiments.E1 import make_data_generic  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "figures"
CACHE = ROOT / "results" / "figure_rollout"


def cache_path(bench_name, nt):
    return CACHE / f"rollouts_{bench_name}_nt{nt}.npz"


def train_pair(bench_name, seed=0, nt=81, use_cache=True):
    """Train the constrained/unconstrained pair and roll both out.

    The result is cached to results/figure_rollout/ so that replotting the
    figure does not retrain.  Training is made deterministic in main(), so a cache miss
    reproduces the stored arrays rather than a new realization.
    """
    bench = B.REGISTRY[bench_name]()
    cf = cache_path(bench_name, nt)
    if use_cache and cf.exists():
        z = np.load(cf)
        print(f"[figure 1] reusing cached roll-outs {cf}", flush=True)
        return {"bench": bench, "rollouts_on": z["on"], "rollouts_off": z["off"]}
    torch.manual_seed(seed); np.random.seed(seed)
    grid, t_eval, u_true, u0_true, y_np = make_data_generic(
        bench, n_ICs=4, nx=129, nt=nt, noise_std=1e-3, seed=seed,
    )
    dt = float(t_eval[1] - t_eval[0]); dx = float(grid.dx)
    y = torch.tensor(y_np, dtype=torch.float32)

    def _train_with(enabled: bool):
        torch.manual_seed(seed); np.random.seed(seed)
        state_u = torch.tensor(y_np.copy(), dtype=torch.float32, requires_grad=True)
        state_u0 = torch.tensor(y_np[:, 0].copy(), dtype=torch.float32, requires_grad=True)
        init_d = np.maximum(1e-3, bench.d / 5.0)
        pre = np.log(np.expm1(init_d)).astype(np.float32)
        state_D = torch.tensor(np.broadcast_to(pre, (4, bench.N)).copy(),
                               requires_grad=True)
        f_theta = ReactionMLP(N=bench.N, width=64, depth=3, activation="relu")
        chi = make_chi("quintic", eps=0.05)
        f_bar = ModifiedReaction(f_theta, chi, enabled=enabled)
        cfg = TrainConfig(epochs=1500, warm_pdefit_epochs=250,
                          lam_end=1000.0, mu_end=1000.0,
                          log_every=500)
        train(f_bar, state_u, state_u0, state_D, y, identity_K, dt, dx, cfg)
        return f_bar, state_D, grid

    f_on, D_on, grid = _train_with(True)
    f_off, D_off, _  = _train_with(False)

    # Build hard ICs: one per species pinned near 0
    rng = np.random.default_rng(seed + 7777)
    x = grid.x
    base = bench.default_u0(x, rng).copy()
    hard_ICs = []
    for n in range(bench.N):
        ic = base.copy()
        ic[n] *= 0.05
        hard_ICs.append(ic)
    t_eval_hard = np.linspace(0.0, bench.T, 41)

    def _rollout(f_bar, D_state):
        D_mean = torch.nn.functional.softplus(D_state).detach().cpu().numpy().mean(axis=0)
        rollouts = []
        def f_np(u_np):
            ut = torch.tensor(u_np.T, dtype=torch.float32)
            with torch.no_grad():
                return f_bar(ut).cpu().numpy().T
        for ic in hard_ICs:
            rollouts.append(solve_rd_1d(f_np, D_mean, ic, grid, t_eval_hard))
        return np.stack(rollouts, axis=0)

    out = {
        "bench": bench,
        "rollouts_on": _rollout(f_on, D_on),
        "rollouts_off": _rollout(f_off, D_off),
    }
    cf.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cf, on=out["rollouts_on"], off=out["rollouts_off"])
    print(f"[figure 1] wrote {cf}", flush=True)
    return out


def plot_hard_panel(ax, bench, rollouts_on, rollouts_off, report=True):
    """Plot min_x u_n vs time, all species n, both models."""
    nt = rollouts_on.shape[1]
    t_axis = np.linspace(0.0, bench.T, nt)
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
    # For each species, plot min over x and the hardest of the IC traces
    # (the one with that species pinned)
    N = bench.N
    for n in range(N):
        u_on_min = rollouts_on[n][:, n, :].min(axis=-1)     # rolling species n in the IC that pinned it
        u_off_min = rollouts_off[n][:, n, :].min(axis=-1)
        c = colors[n % len(colors)]
        ax.plot(t_axis, u_on_min, "-",  color=c, lw=1.6,
                label=f"$u_{n+1}$ constrained")
        ax.plot(t_axis, u_off_min, "--", color=c, lw=1.6, alpha=0.8,
                label=f"$u_{n+1}$ unconstrained")
        # Minima quoted in the caption of Figure 1.
        if report:
            print(f"[minima] {bench.name} u_{n+1}: constrained "
                  f"{u_on_min.min():+.4f}  unconstrained {u_off_min.min():+.4f}",
                  flush=True)
    ax.axhline(0.0, color="k", lw=0.4)
    ax.set_xlabel("time")
    ax.set_ylabel(r"$\min_x\, u_n(t,x)$")
    display_names = {"lotka_volterra": "Lotka-Volterra", "sir": "SIR"}
    ax.set_title(display_names.get(bench.name, bench.name.replace('_', ' ')),
                 fontsize=10)
    ax.legend(fontsize=7, ncol=1, loc="best")
    ax.grid(True, alpha=0.2)


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--retrain", action="store_true",
                    help="ignore the cached roll-outs and retrain the pair")
    a = ap.parse_args()

    # Determinism: the trained pair shown in the figure must be reproducible,
    # so we pin the thread counts (threaded CPU reductions are the source of
    # run-to-run drift) and reject nondeterministic kernels.
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass  # already initialized
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)

    print("[figure 1] train pair sir at nt=81", flush=True)
    p = train_pair("sir", seed=0, nt=81, use_cache=not a.retrain)

    FIGS.mkdir(parents=True, exist_ok=True)
    f1, a1 = plt.subplots(figsize=(5.0, 3.6))
    plot_hard_panel(a1, p["bench"], p["rollouts_on"], p["rollouts_off"])
    f1.tight_layout()
    f1.savefig(FIGS / "figure1_rollout.png", dpi=160)
    plt.close(f1)
    print(f"  -> {FIGS / 'figure1_rollout.png'}")


if __name__ == "__main__":
    main()

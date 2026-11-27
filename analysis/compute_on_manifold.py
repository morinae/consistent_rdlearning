"""
Compute reaction-term error metrics that complement the bounding-box L^2(U)
metric stored in summary.json by E1.py. Two new metrics:

  - on-manifold: f-error evaluated at the literal trajectory samples
    u_true(l, t, x). Lebesgue-null in R^N but interpretable as the
    training-fit quality at the points the loss saw.

  - tube: f-error evaluated over the tube
        U_tube = { u_true^k + delta  :  delta in [-r_n, r_n] per species }
    with anisotropic radius r_n = alpha * (u_max - u_min)_n. Positive-measure
    open set (matches the theorem's setting) localized to a generalization
    neighborhood of the data. alpha is a small sensitivity parameter; we
    record alpha in {0.05, 0.10, 0.25} so the headline 0.10 column has a
    documented sensitivity band.

For each (summary.json, model.pt) pair we regenerate the trajectory
deterministically from the saved seed/recipe, evaluate the trained f_bar
once at the on-manifold sample and three times at the tube samples, and
append the metrics to summary.json under 'f_errors_onmanifold' and
'f_errors_tube_alpha{0p05,0p10,0p25}'.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import benchmarks as B  # noqa: E402
from src.chi import make_chi  # noqa: E402
from src.modification import ModifiedReaction  # noqa: E402
from src.param_class import ReactionMLP  # noqa: E402
from src.rd_solver import SolverGrid1D, solve_rd_1d  # noqa: E402

TUBE_ALPHAS = (0.05, 0.10, 0.25)
TUBE_MC_POINTS = 4000


_TRAJ_CACHE: dict = {}


def regen_trajectory(bench, n_ICs: int, nx: int, nt: int, seed: int) -> np.ndarray:
    """Reproduce make_data_generic's u_true tensor of shape (L, T, N, X).

    The result depends only on the arguments, so the last trajectory is cached
    (runs of different arms or models on the same data share it).
    """
    key = (bench.name, bench.T, n_ICs, nx, nt, seed)
    if key in _TRAJ_CACHE:
        return _TRAJ_CACHE[key]
    _TRAJ_CACHE.clear()
    _TRAJ_CACHE[key] = _regen_trajectory(bench, n_ICs, nx, nt, seed)
    return _TRAJ_CACHE[key]


def _regen_trajectory(bench, n_ICs: int, nx: int, nt: int, seed: int) -> np.ndarray:
    grid = SolverGrid1D(L=bench.L, nx=nx)
    rng = np.random.default_rng(seed)
    t_eval = np.linspace(0.0, bench.T, nt)
    base_u0 = bench.default_u0(grid.x, rng)
    u_list = []
    for l_ in range(n_ICs):
        sub_rng = np.random.default_rng(seed * 100 + l_)
        amp = 1.0 + 0.10 * sub_rng.normal(size=(bench.N, 1))
        shift = int(((l_ - n_ICs / 2) * grid.nx) // (4 * n_ICs))
        u0 = amp * np.roll(base_u0, shift, axis=-1)
        u0 = np.clip(u0, 0.0, None)
        u = solve_rd_1d(bench.f, bench.d, u0, grid, t_eval)
        u_list.append(u)
    return np.stack(u_list, axis=0)


def reconstruct_fbar(ckpt: dict) -> torch.nn.Module:
    f_theta = ReactionMLP(
        N=ckpt["N"], width=ckpt["width"], depth=ckpt["depth"],
        activation=ckpt["activation"],
    )
    f_theta.load_state_dict(ckpt["f_theta"])
    f_theta.eval()
    chi = make_chi(ckpt["chi_kind"], eps=ckpt["eps"])
    return ModifiedReaction(f_theta, chi, enabled=bool(ckpt["enabled"]))


def _eval_diff(f_bar, bench, u_samples_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate (f_bar - f_true) and f_true at u_samples (P, N)."""
    f_true = bench.f(u_samples_np.T).T  # (P, N)
    with torch.no_grad():
        f_hat = f_bar(torch.tensor(u_samples_np, dtype=torch.float32)).cpu().numpy()
    return f_hat - f_true, f_true


def _metrics(diff: np.ndarray, f_true: np.ndarray) -> dict:
    f_true_l2 = float(np.sqrt(np.mean(f_true ** 2)))
    f_true_linf = float(np.max(np.abs(f_true)))
    L2_abs = float(np.sqrt(np.mean(diff ** 2)))
    Linf_abs = float(np.max(np.abs(diff)))
    return {
        "L2_abs": L2_abs,
        "Linf_abs": Linf_abs,
        "L2_rel": L2_abs / max(f_true_l2, 1e-12),
        "Linf_rel": Linf_abs / max(f_true_linf, 1e-12),
        "f_true_L2": f_true_l2,
        "f_true_Linf": f_true_linf,
    }


def compute_all_metrics(
    bench_name: str, args: dict, ckpt: dict, rng: np.random.Generator,
) -> dict:
    # The time horizon may be overridden per run (E1 --T); the trajectory and
    # hence the data manifold and the tube depend on it.
    bench_kwargs = {"T": float(args["T"])} if args.get("T") else {}
    bench = B.REGISTRY[bench_name](**bench_kwargs)
    u_true = regen_trajectory(
        bench,
        n_ICs=int(args["n_ICs"]),
        nx=int(args["nx"]),
        nt=int(args["nt"]),
        seed=int(args["seed"]),
    )  # (L, T, N, X)

    # On-manifold: every trajectory point as a sample.
    u_on_manifold = u_true.transpose(0, 1, 3, 2).reshape(-1, bench.N)  # (P, N)

    f_bar = reconstruct_fbar(ckpt)
    diff_on, f_true_on = _eval_diff(f_bar, bench, u_on_manifold)
    out = {
        "f_errors_onmanifold": {
            **_metrics(diff_on, f_true_on),
            "n_points": int(u_on_manifold.shape[0]),
        }
    }

    # Per-species data range for tube radius.
    u_min = u_on_manifold.min(axis=0)  # (N,)
    u_max = u_on_manifold.max(axis=0)
    rng_per_species = u_max - u_min  # (N,)

    # Tube metrics, one per alpha in TUBE_ALPHAS.
    # The tube is the box-Minkowski sum of the trajectory by r per species,
    # then *clipped to the non-negative orthant*: the physical domain of
    # f^dagger and the natural state space of an RD system. Without clipping
    # the metric extends into u_n < 0 where f^dagger is not physically
    # meaningful and the network is unconstrained.
    P = u_on_manifold.shape[0]
    base_idx = rng.integers(0, P, size=TUBE_MC_POINTS)
    base_pts = u_on_manifold[base_idx]  # (P_mc, N)
    delta = rng.uniform(-1.0, 1.0, size=(TUBE_MC_POINTS, bench.N))  # unit cube
    for alpha in TUBE_ALPHAS:
        r = alpha * rng_per_species  # (N,)
        u_tube_raw = base_pts + delta * r[None, :]
        u_tube = np.clip(u_tube_raw, 0.0, None)  # project to non-negative orthant
        diff_t, f_true_t = _eval_diff(f_bar, bench, u_tube)
        key = f"f_errors_tube_alpha{str(alpha).replace('.', 'p')}"
        out[key] = {
            **_metrics(diff_t, f_true_t),
            "alpha": float(alpha),
            "tube_radius_per_species": r.tolist(),
            "n_points": int(TUBE_MC_POINTS),
            "frac_clipped": float(np.mean(np.any(u_tube_raw < 0.0, axis=1))),
        }
    return out


def process_run(run_dir: Path, force: bool = False, seed: int = 0) -> dict | None:
    summary_path = run_dir / "summary.json"
    model_path = run_dir / "model.pt"
    if not (summary_path.exists() and model_path.exists()):
        return None
    s = json.loads(summary_path.read_text())
    needed_keys = [
        "f_errors_onmanifold",
        *(f"f_errors_tube_alpha{str(a).replace('.', 'p')}" for a in TUBE_ALPHAS),
    ]
    if (not force) and all(k in s for k in needed_keys):
        return {k: s[k] for k in needed_keys}
    args = s.get("args") or {}
    bench_name = args.get("bench_name") or s.get("bench", {}).get("name")
    if bench_name is None or bench_name not in B.REGISTRY:
        print(f"[skip] {run_dir}: unknown bench '{bench_name}'", flush=True)
        return None
    try:
        ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        print(f"[skip] {run_dir}: torch.load failed ({exc})", flush=True)
        return None
    # Use a per-run RNG so tube sampling is reproducible per run.
    rng = np.random.default_rng(seed + int(args.get("seed", 0)) * 7919)
    out = compute_all_metrics(bench_name, args, ckpt, rng)
    for k, v in out.items():
        s[k] = v
    summary_path.write_text(json.dumps(s, indent=2))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="runs",
                        help="root of run directories (default: runs)")
    parser.add_argument("--include", action="append", default=None,
                        help="restrict to run dirs whose path contains this "
                             "substring (repeatable)")
    parser.add_argument("--force", action="store_true",
                        help="recompute even when metrics already present")
    parser.add_argument("--mc-seed", type=int, default=0,
                        help="seed offset for tube Monte Carlo")
    args = parser.parse_args()

    root = Path(args.root)
    if not root.is_absolute():
        root = Path(__file__).resolve().parents[1] / root

    all_runs = sorted(root.rglob("model.pt"))
    if args.include:
        all_runs = [
            p for p in all_runs
            if any(inc in str(p) for inc in args.include)
        ]

    n_done = 0
    n_skip = 0
    for model_path in all_runs:
        run_dir = model_path.parent
        out = process_run(run_dir, force=args.force, seed=args.mc_seed)
        if out is None:
            n_skip += 1
            continue
        n_done += 1
        onm = out["f_errors_onmanifold"]
        t10 = out["f_errors_tube_alpha0p1"]
        print(
            f"[ok] {run_dir.relative_to(root)}: "
            f"on-manifold L2_rel={onm['L2_rel']:.3f}  "
            f"tube(α=0.10) L2_rel={t10['L2_rel']:.3f}",
            flush=True,
        )
    print(f"\n[done] processed={n_done}  skipped={n_skip}")


if __name__ == "__main__":
    main()

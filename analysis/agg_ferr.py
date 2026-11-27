"""Aggregate reaction-term errors over run directories, per benchmark.

    python analysis/agg_ferr.py 'results/recovery/{bench}_s*'  [more globs]

Reports, per benchmark, the median over seeds of

  onman  ||f_dag - f_bar||_L2(data)  / ||f_dag||_L2(data)
  tube   ||f_dag - f_bar||_L2(U_tube)/ ||f_dag||_L2(U_tube)   (alpha = 0.1)
  box    ||f_dag - f_bar||_L2(U)     / ||f_dag||_L2(U)

together with the state error, Q, and the per-species diffusion errors.

`onman` and `tube` come from compute_on_manifold.py, which stores its own
denominator, so they are read straight off summary.json. `box` is stored by
E1.py as an absolute RMS only, so the denominator ||f_dag||_L2(U) is recomputed
here on the *same* evaluation grid E1.py used (per-species range padded by 5%,
2000 points per species, independently permuted with seed args.seed + n) --
see E1.py, "Evaluation grid". It depends only on f_dag and the trajectory, so
it is a constant of the (benchmark, seed, recipe) triple, not of the model.
"""

from __future__ import annotations

import glob
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import benchmarks as B  # noqa: E402
from src.rd_solver import SolverGrid1D, solve_rd_1d  # noqa: E402

BENCHES = ["fisher_kpp", "lotka_volterra", "schnakenberg", "sir", "mass_action"]

_BOX_DEN_CACHE: dict[tuple, float] = {}


def _regen_u_true(bench, n_ICs: int, nx: int, nt: int, seed: int) -> np.ndarray:
    """Reproduce E1.make_data_generic's u_true, shape (L, T, N, X)."""
    grid = SolverGrid1D(L=bench.L, nx=nx)
    rng = np.random.default_rng(seed)
    t_eval = np.linspace(0.0, bench.T, nt)
    base_u0 = bench.default_u0(grid.x, rng)
    out = []
    for l_ in range(n_ICs):
        sub = np.random.default_rng(seed * 100 + l_)
        amp = 1.0 + 0.10 * sub.normal(size=(bench.N, 1))
        shift = int(((l_ - n_ICs / 2) * grid.nx) // (4 * n_ICs))
        u0 = np.clip(amp * np.roll(base_u0, shift, axis=-1), 0.0, None)
        out.append(solve_rd_1d(bench.f, bench.d, u0, grid, t_eval))
    return np.stack(out, axis=0)


def box_denominator(args: dict) -> float:
    """||f_dag||_L2(U) on E1.py's evaluation grid, for one run's args."""
    key = (args["bench_name"], args["seed"], args["n_ICs"], args["nx"],
           args["nt"], args.get("T"), args.get("diverse_ICs", False),
           tuple(args["d_override"]) if args.get("d_override") else None)
    if key in _BOX_DEN_CACHE:
        return _BOX_DEN_CACHE[key]

    bench = B.REGISTRY[args["bench_name"]]()
    if args.get("T"):
        bench.T = args["T"]
    if args.get("d_override"):
        bench.d = np.array([float(v) for v in args["d_override"].split(",")])
    u_true = _regen_u_true(bench, args["n_ICs"], args["nx"], args["nt"],
                           args["seed"])

    cols = []
    for n in range(bench.N):
        mn = float(u_true[:, :, n, :].min())
        mx = float(u_true[:, :, n, :].max())
        pad = 0.05 * max(1e-6, mx - mn)
        cols.append(np.linspace(mn - pad, mx + pad, 2000))
    U = np.stack([np.random.default_rng(args["seed"] + i).permutation(c)
                  for i, c in enumerate(cols)], axis=-1)          # (P, N)
    f_true = bench.f(U.T).T                                       # (P, N)
    den = float(np.sqrt(np.mean(f_true ** 2)))
    _BOX_DEN_CACHE[key] = den
    return den


def med(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return st.median(xs) if xs else float("nan")


def collect(pattern: str, bench: str) -> dict | None:
    paths = sorted(glob.glob(pattern.replace("{bench}", bench) + "/summary.json"))
    if not paths:
        return None
    onm, tube, box, state, q, derr = [], [], [], [], [], []
    for p in paths:
        d = json.load(open(p))
        onm.append(d.get("f_errors_onmanifold", {}).get("L2_rel"))
        tube.append(d.get("f_errors_tube_alpha0p1", {}).get("L2_rel"))
        try:
            box.append(d["f_errors"]["L2"] / box_denominator(d["args"]))
        except Exception:
            box.append(None)
        state.append(d["state_error_rel"])
        qv = d.get("qpos_viol_of_f_bar")
        q.append(qv["max"] if isinstance(qv, dict) else qv)
        dh, dt = d.get("D_hat_mean_per_species"), d.get("D_true")
        if dh and dt:
            derr.append([abs(a - t) / t for a, t in zip(dh, dt)])
    return dict(n=len(paths), onman=med(onm), tube=med(tube), box=med(box),
                state=med(state), Q=med(q),
                D=[med([r[i] for r in derr]) for i in range(len(derr[0]))]
                if derr else [])


def report(pattern: str, label: str = "") -> dict:
    print(f"\n=== {label or pattern} ===")
    print(f"{'bench':16s} {'n':>3s} {'onman':>7s} {'tube':>7s} {'box':>7s} "
          f"{'state':>8s} {'Q':>9s}   D-errors")
    rows = {}
    for b in BENCHES:
        r = collect(pattern, b)
        if r is None:
            continue
        rows[b] = r
        print(f"{b:16s} {r['n']:3d} {r['onman']:7.3f} {r['tube']:7.3f} "
              f"{r['box']:7.3f} {r['state']:8.4f} {r['Q']:9.2e}   "
              + " | ".join(f"{v:.0%}" for v in r["D"]))
    return rows


if __name__ == "__main__":
    for pat in sys.argv[1:]:
        report(pat)

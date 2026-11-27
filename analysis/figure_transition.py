"""
Table 4 and Figure 2: sensitivity to the transition function chi^m.

Reads the results.json written by src/experiments/E3.py (three transition
functions X1-X3, five cut-off levels, B4, seed 0), prints the numbers of
Table 4 and the range of the tail gradient norms quoted in Subsection 5.4,
and draws Figure 2.

Output: figures/figure2_transition.pdf
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator


def _ensure_two_tick_labels(ax, axis: str = "y", numticks: int = 4):
    """Ensure the given axis (log-scale) shows at least two major tick labels
    inside the visible range, so the scale stays legible even for spans < 1
    decade."""
    a = ax.xaxis if axis == "x" else ax.yaxis
    lo, hi = (ax.get_xlim() if axis == "x" else ax.get_ylim())
    # First try pure powers of 10.
    a.set_major_locator(LogLocator(base=10.0, numticks=numticks))
    visible = [t for t in a.get_majorticklocs() if lo <= t <= hi]
    if len(visible) >= 2:
        return
    # Try 1-2-5 subdivisions within each decade.
    a.set_major_locator(LogLocator(base=10.0, subs=(1.0, 2.0, 5.0),
                                   numticks=numticks * 2))
    visible = [t for t in a.get_majorticklocs() if lo <= t <= hi]
    if len(visible) >= 2:
        a.set_major_formatter(FuncFormatter(
            lambda v, pos: f"{v:g}"))
        return
    # Final fallback: evenly-spaced ticks on the log scale.
    ticks = np.geomspace(lo, hi, num=max(2, numticks))
    a.set_major_locator(FixedLocator(ticks))
    a.set_major_formatter(FuncFormatter(lambda v, pos: f"{v:.2g}"))

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "figures"


def print_table(results, kinds_order):
    """Table 4: final L^2(U) reaction-term error and Q per (chi, eps)."""
    print("Table 4 (transition functions on B4, seed 0)")
    print(f"{'eps':>6s}  " + "  ".join(f"{k + ' L2':>14s} {k + ' Q':>12s}" for k in kinds_order))
    for e in sorted({r["eps"] for r in results}, reverse=True):
        cells = []
        for k in kinds_order:
            r = next(r for r in results if r["chi_kind"] == k and r["eps"] == e)
            cells.append(f"{r['f_L2']:14.2f} {r['qpos_viol_f']:12.1e}")
        print(f"{e:6g}  " + "  ".join(cells))
    small = [r["grad_norm_median_tail100"] for r in results if r["eps"] <= 0.2]
    print(f"median gradient norm over the final 100 epochs, eps <= 0.2: "
          f"{min(small):.1f} - {max(small):.1f}")
    for k in kinds_order:
        r = next(r for r in results if r["chi_kind"] == k and r["eps"] == 0.5)
        print(f"  at eps = 0.5, {k}: {r['grad_norm_median_tail100']:.1f}")


def transition_figure(results_path):
    src = Path(results_path)
    print(f"[figure 2] source: {src}")
    with src.open() as fh:
        payload = json.load(fh)
    results = payload["results"]
    # Drop the non-smooth "hard" ablation (X4) -- outside the theory's
    # smoothness hypothesis on chi^m; not part of the paper.
    results = [r for r in results if r["chi_kind"] != "hard"]
    kinds_order = [k for k in payload["args"]["chi_kinds"] if k != "hard"]
    print_table(results, kinds_order)
    eps_list = sorted(set(r["eps"] for r in results))

    colors = {"mollified": "tab:blue", "tanh": "tab:orange",
              "quintic": "tab:green"}
    markers = {"mollified": "o", "tanh": "s", "quintic": "^"}
    labels = {"mollified": r"X1 mollified Heaviside",
              "tanh": r"X2 $\tanh$",
              "quintic": r"X3 quintic"}

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6))
    ax_l2, ax_q, ax_g = axes
    # In the Q panel, X1 and X3 are both exactly zero (clamped to 1e-12 on the
    # log axis) and would otherwise overlap. Draw X1 with hollow, oversized
    # markers and X3 with the default filled markers so both stay legible.
    q_style = {
        "mollified": dict(markerfacecolor="none", markeredgewidth=1.6,
                          markersize=9, linewidth=1.6),
        "tanh":      dict(markersize=5),
        "quintic":   dict(markersize=5),
    }
    for kind in kinds_order:
        rows = sorted([r for r in results if r["chi_kind"] == kind],
                      key=lambda r: r["eps"])
        eps = [r["eps"] for r in rows]
        c = colors[kind]
        m = markers[kind]
        lbl = labels[kind]
        ax_l2.loglog(eps, [r["f_L2"] for r in rows], m + "-",
                     color=c, label=lbl, markersize=5)
        ax_q.loglog(eps, [max(r["qpos_viol_f"], 1e-12) for r in rows], m + "-",
                    color=c, label=lbl, **q_style[kind])
        # Tail statistic: lam^m, mu^m, nu^m are ramped over training, so a
        # whole-run median mixes gradient norms of non-comparable objectives.
        # Over the final 100 epochs the schedules sit at their end values.
        ax_g.loglog(eps, [r["grad_norm_median_tail100"] for r in rows], m + "-",
                    color=c, label=lbl, markersize=5)

    ax_l2.set_xlabel(r"$\varepsilon^m$")
    ax_l2.set_ylabel(r"$\|f^\dagger-\bar f_\theta\|_{L^2(U)}$")
    ax_l2.set_title("final reaction-term error")

    ax_q.set_xlabel(r"$\varepsilon^m$")
    ax_q.set_ylabel(r"$\mathcal{Q}(\bar f_\theta)$")
    ax_q.set_title("quasipositivity violation")

    ax_g.set_xlabel(r"$\varepsilon^m$")
    ax_g.set_ylabel(r"median $\|\nabla_\theta\mathcal{L}^m\|$, final 100 epochs")
    ax_g.set_title("training gradient norm")

    # Enforce explicit x-ticks at the sweep values (matplotlib's auto-locator
    # leaves only a single major tick on this <2-decade range).
    eps_ticks = sorted({r["eps"] for r in results})
    for ax in axes:
        ax.set_xticks(eps_ticks)
        ax.set_xticklabels([f"{e:g}" for e in eps_ticks])
        ax.legend(fontsize=8, frameon=False)
        ax.grid(True, which="both", alpha=0.25)
        _ensure_two_tick_labels(ax, axis="y")

    fig.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / "figure2_transition.pdf")
    plt.close(fig)
    print(f"[figure 2] -> {FIGS / 'figure2_transition.pdf'}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default=str(ROOT / "results" / "transition" / "results.json"),
                    help="results.json of the transition-function sweep "
                         "(default: the precomputed results)")
    transition_figure(ap.parse_args().results)

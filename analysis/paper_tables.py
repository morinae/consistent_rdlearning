"""
Tables 2, 3, 6, 7, 8 and the numbers quoted in the text of Section 5 and
Appendix B, computed from the per-run results.

    python analysis/paper_tables.py                 # precomputed results/
    python analysis/paper_tables.py --root runs     # freshly computed runs

Table 4 and Figure 2 are produced by analysis/figure_transition.py, Figure 1
by analysis/figure_rollout.py.

All statistics are medians over the seeds unless stated otherwise. Error
conventions (see Subsection 5.1 of the paper):
  tube  ||f_dag - f_bar||_L2(U_tube) / ||f_dag||_L2(U_tube), alpha = 0.1,
  box   ||f_dag - f_bar||_L2(U)      / ||f_dag||_L2(U),
  data  ||f_dag - f_bar||_L2(data)   / ||f_dag||_L2(data),
  state relative L2 state error, D per-species |D - d| / d.

The tube errors of the comparison runs are computed from the saved networks
on first use and then stored in the runs' summary.json files.
"""

from __future__ import annotations

import argparse
import glob
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

import agg_ferr as A  # noqa: E402
import compute_on_manifold as C  # noqa: E402

BENCH_LABEL = {"fisher_kpp": "B1 (Fisher-KPP)", "lotka_volterra": "B2 (Lotka-Volterra)",
               "schnakenberg": "B3 (Schnakenberg)", "sir": "B4 (SIR)",
               "mass_action": "B5 (mass-action)"}
MULTI = ("lotka_volterra", "schnakenberg", "sir", "mass_action")
ARMS = (("con", "constrained"), ("uncon", "unconstrained"), ("soft", "soft"))
ARM_LABEL = {"constrained": "con.", "unconstrained": "uncon.", "soft": "pen."}
TUBE = "f_errors_tube_alpha0p1"


def med(xs):
    return st.median(xs)


def iqr(xs):
    q1, q3 = np.percentile(xs, [25, 75])
    return q1, q3


def pct(x, nd=0):
    return f"{100 * x:.{nd}f}%"


def d_errors(rows):
    """Median and sample standard deviation over seeds, per species."""
    D = np.array(rows)
    return [(np.median(D[:, i]), D[:, i].std(ddof=1)) for i in range(D.shape[1])]


def fmt_d(stats):
    return " | ".join(f"{pct(m)} (+-{100 * s:.0f})" for m, s in stats)


def load(path):
    return json.loads(Path(path).read_text())


def section(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


# --------------------------------------------------------------------------
# comparison runs (src/experiments/E2.py, one arm per run directory)
# --------------------------------------------------------------------------

def comparison_arm(root, bench, seed, arm, key):
    """Summary of one arm, with its tube error (computed once, then stored)."""
    d = root / "comparison" / f"{bench}_s{seed}_{arm}"
    summ = load(d / "summary.json")
    r = summ[key]
    if TUBE not in r:
        ck = torch.load(d / f"model_{key}.pt", map_location="cpu", weights_only=False)
        rng = np.random.default_rng(int(summ["args"]["seed"]) * 7919)
        r[TUBE] = C.compute_all_metrics(bench, summ["args"], ck, rng)[TUBE]
        summ[key] = r
        (d / "summary.json").write_text(json.dumps(summ, indent=2))
    return summ, r


def tables_2_3(root):
    section("Table 2: recovery quality (tube error [IQR], state error, diffusion errors)")
    rec = [load(p) for p in sorted(glob.glob(str(root / "recovery" / "fisher_kpp_s*" / "summary.json")))]
    tube = [s[TUBE]["L2_rel"] for s in rec]
    q1, q3 = iqr(tube)
    D = [[abs(a - t) / t for a, t in zip(s["D_hat_mean_per_species"], s["D_true"])] for s in rec]
    print(f"{BENCH_LABEL['fisher_kpp']:20s} con.   {pct(med(tube))} [{100*q1:.0f},{100*q3:.0f}]  "
          f"state {pct(med([s['state_error_rel'] for s in rec]), 2)}  D {fmt_d(d_errors(D))}")
    t3 = {}
    for b in MULTI:
        for arm, key in ARMS:
            rows = [comparison_arm(root, b, s, arm, key) for s in range(10)]
            tube = [r[TUBE]["L2_rel"] for _, r in rows]
            q1, q3 = iqr(tube)
            D = [[abs(a - t) / t for a, t in zip(r["D_hat_mean_per_species"], r["D_true"])]
                 for _, r in rows]
            tube_s = "-" if b == "mass_action" else f"{pct(med(tube))} [{100*q1:.0f},{100*q3:.0f}]"
            print(f"{BENCH_LABEL[b]:20s} {ARM_LABEL[key]:6s} {tube_s:14s}  "
                  f"state {pct(med([r['state_error_rel'] for _, r in rows]), 2)}  "
                  f"D {fmt_d(d_errors(D))}")
            t3[(b, key)] = rows
    print("(B5 tube ratio not reported in the paper; see the text of Subsection 5.2.)")

    section("Table 3: quasipositivity violation Q and stress roll-out negativity (median (min/max))")
    for b in MULTI:
        for _, key in ARMS:
            rows = t3[(b, key)]
            q = [r["qpos_viol_of_f_bar"]["max"] for _, r in rows]
            n = [r["state_negativity_hard"] for _, r in rows]
            print(f"{BENCH_LABEL[b]:20s} {ARM_LABEL[key]:6s} Q {med(q):.2g} ({min(q):.2g}/{max(q):.2g})   "
                  f"N_stress {med(n):.2g} ({min(n):.2g}/{max(n):.2g})")
    return t3


# --------------------------------------------------------------------------
# numbers in the text of Section 5
# --------------------------------------------------------------------------

def text_section5(root, t3):
    section("Section 5: numbers quoted in the text")
    rates = {}
    for b in BENCH_LABEL:
        rec = [load(p) for p in sorted(glob.glob(str(root / "recovery" / f"{b}_s*" / "summary.json")))]
        rates[b] = med([s["f_errors_onmanifold"]["f_true_Linf"] for s in rec])
    print("typical reaction rates ||f_dag||_Linf(data): "
          + ", ".join(f"{b.split()[0]} {rates[k]:.2g}" for k, b in BENCH_LABEL.items()))

    print("smallest state values in the data (seed 0) vs. support of chi^m, which vanishes for u_n >= 0.075:")
    for b in MULTI:
        s = load(root / "comparison" / f"{b}_s0_con" / "summary.json")["args"]
        u = A._regen_u_true(A.B.REGISTRY[b](), s["n_ICs"], s["nx"], s["nt"], s["seed"])
        print(f"  {BENCH_LABEL[b]:20s} min over data {u.min():.3g}")

    rec = {b: [load(p) for p in sorted(glob.glob(str(root / "recovery" / f"{b}_s*" / "summary.json")))]
           for b in ("fisher_kpp", "sir", "mass_action")}
    print("absolute tube errors ||f_dag - f_bar||_L2(U_tube) and normalizations ||f_dag||_L2(U_tube):")
    for b, rows in rec.items():
        print(f"  {BENCH_LABEL[b]:20s} abs {med([s[TUBE]['L2_abs'] for s in rows]):.2g}   "
              f"norm {med([s[TUBE]['f_true_L2'] for s in rows]):.2g}")

    print("unconstrained Q relative to the typical reaction rate:")
    for b in ("lotka_volterra", "schnakenberg", "sir"):
        q = med([r["qpos_viol_of_f_bar"]["max"] for _, r in t3[(b, "unconstrained")]])
        print(f"  {BENCH_LABEL[b]:20s} {pct(q / rates[b])}")


# --------------------------------------------------------------------------
# Appendix B
# --------------------------------------------------------------------------

def e1_block(pattern):
    return A.collect(pattern, "x")


def table_6(root):
    section("Table 6: penalty weight on B4 (box error, state error, Q)")
    for w in (1, 10, 100, 1000):
        fs = sorted(glob.glob(str(root / "penalty_weight" / f"w{w}_s*" / "summary.json")))
        rows = [(load(f), load(f)["soft"]) for f in fs]
        rel = [r["f_errors"]["L2"] / A.box_denominator(s["args"]) for s, r in rows]
        print(f"eta_qp = {w:<5d} n={len(fs):2d}  box {pct(med(rel))}  "
              f"state {med([r['state_error_rel'] for _, r in rows]):.4f}  "
              f"Q {med([r['qpos_viol_of_f_bar']['max'] for _, r in rows]):.3f}")
    for arm, key in ARMS[:2]:
        rows = [comparison_arm(root, "sir", s, arm, key) for s in range(10)]
        rel = [r["f_errors"]["L2"] / A.box_denominator(s["args"]) for s, r in rows]
        print(f"{key:13s} n=10  box {pct(med(rel))}  "
              f"state {med([r['state_error_rel'] for _, r in rows]):.4f}  "
              f"Q {med([r['qpos_viol_of_f_bar']['max'] for _, r in rows]):.3f}")


def table_7(root):
    section("Table 7: activation functions (box error, state error)")
    for act, pat in (("ReLU", "recovery/{bench}_s*"), ("ReQU", "activation/{bench}_requ_s*"),
                     ("tanh", "activation/{bench}_tanh_s*")):
        for b in BENCH_LABEL:
            r = A.collect(str(root / pat), b)
            print(f"{BENCH_LABEL[b]:20s} {act:5s} n={r['n']:2d}  box {pct(r['box'])}  "
                  f"state {pct(r['state'], 2)}")


def table_8(root):
    section("Table 8: observation operators on B4 (tube error, state error, diffusion errors)")
    for k, lbl in (("identity", "Id"), ("subsample", "K_2"), ("fourier", "P_16")):
        rows = [load(p) for p in sorted(glob.glob(str(root / "observation" / f"sir_{k}_s*" / "summary.json")))]
        D = [[abs(a - t) / t for a, t in zip(s["D_hat_mean_per_species"], s["D_true"])] for s in rows]
        print(f"{lbl:5s} tube {pct(med([s[TUBE]['L2_rel'] for s in rows]))}  "
              f"state {pct(med([s['state_error_rel'] for s in rows]), 2)}  "
              f"D " + " | ".join(pct(m) for m, _ in d_errors(D)))


def appendix_text(root):
    section("Appendix B: numbers quoted in the text")
    rec = {b: A.collect(str(root / "recovery/{bench}_s*"), b) for b in BENCH_LABEL}
    print("off-manifold behavior, box errors: "
          + ", ".join(f"{BENCH_LABEL[b].split()[0]} {pct(r['box'])}" for b, r in rec.items()))
    print("||f_dag||_L2(data) / ||f_dag||_L2(U):")
    for b in BENCH_LABEL:
        fs = sorted(glob.glob(str(root / "recovery" / f"{b}_s*" / "summary.json")))
        ratio = [load(f)["f_errors_onmanifold"]["f_true_L2"] / A.box_denominator(load(f)["args"]) for f in fs]
        print(f"  {BENCH_LABEL[b]:20s} {med(ratio):.2g}")

    cap = {b: e1_block(str(root / "capacity" / f"{b}_w128d4_s*")) for b in ("schnakenberg", "sir")}
    print("capacity W=128, D_net=4 (n=3), diffusion errors: "
          f"B3 {fmt_d([(m, 0) for m in cap['schnakenberg']['D']]).replace(' (+-0)', '')}, "
          f"B4 {fmt_d([(m, 0) for m in cap['sir']['D']]).replace(' (+-0)', '')}")

    t30, t15 = (e1_block(str(root / "identifiability" / f"B3_T{T}_s*")) for T in (30, 15))
    print(f"B3 horizon T=30 -> T=15 (n=5): data {pct(t30['onman'])} -> {pct(t15['onman'])}, "
          f"tube {pct(t30['tube'])} -> {pct(t15['tube'])}, "
          f"D {' | '.join(pct(v) for v in t30['D'])} -> {' | '.join(pct(v) for v in t15['D'])}")
    ov = e1_block(str(root / "identifiability" / "B5_overlap_s*"))
    fs = sorted(glob.glob(str(root / "identifiability" / "B5_overlap_s*" / "summary.json")))
    ratio = med([load(f)["f_errors_onmanifold"]["f_true_L2"] / A.box_denominator(load(f)["args"]) for f in fs])
    print(f"B5 overlapping initial condition (n=5): data {pct(ov['onman'])}, "
          f"D {' | '.join(pct(v) for v in ov['D'])}, "
          f"||f_dag||_L2(data) / ||f_dag||_L2(U) = {ratio:.2g}")
    for b in ("lotka_volterra", "schnakenberg", "sir"):
        l8 = e1_block(str(root / "identifiability" / f"{b}_L8_s*"))
        print(f"L=8 vs L=4, {BENCH_LABEL[b]:20s} tube {pct(l8['tube'], 1)} vs {pct(rec[b]['tube'], 1)}")

    for b in ("lotka_volterra", "sir"):
        r = [rec[b]] + [e1_block(str(root / "noise" / f"{b}_sig{s}_s*")) for s in ("1e-2", "1e-1")]
        print(f"noise sigma = 1e-3, 1e-2, 1e-1, {BENCH_LABEL[b]:20s} box "
              + " -> ".join(pct(x["box"]) for x in r) + ", D species 1 "
              + " -> ".join(pct(x["D"][0]) for x in r))

    print("regularization schedules, median absolute error ||f_dag - f_bar||_L2(U):")
    for m in (50, 100, 200, 400):
        fs = sorted(glob.glob(str(root / "schedules_coupled" / f"m{m}_joint_s*" / "summary.json")))
        print(f"  coupled noise, m={m:3d}: {med([load(f)['f_errors']['L2'] for f in fs]):.3f}, "
              f"state {pct(med([load(f)['state_error_rel'] for f in fs]), 2)}")
    for name in ("constant", "scaled", "extreme"):
        cells = []
        for m in (50, 200):
            v = [load(f)["f_errors"]["L2"] for f in
                 sorted(glob.glob(str(root / "schedules_fixed_noise" / f"m{m}_{name}_s*" / "summary.json")))]
            cells.append(f"m={m}: {med(v):.3f} ({min(v):.2f}/{max(v):.2f})")
        print(f"  fixed noise, {name:8s} " + "   ".join(cells))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(ROOT / "results"),
                    help="directory holding the run blocks (default: results/)")
    root = Path(ap.parse_args().root)
    t3 = tables_2_3(root)
    text_section5(root, t3)
    table_6(root)
    table_7(root)
    table_8(root)
    appendix_text(root)


if __name__ == "__main__":
    main()

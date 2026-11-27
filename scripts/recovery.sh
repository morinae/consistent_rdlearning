#!/usr/bin/env bash
# Constrained model on all five benchmarks, 10 seeds each (Table 2, row B1,
# and the numbers in the text of Subsection 5.2 and Appendix B). 50 runs.
source "$(dirname "$0")/_common.sh"
for b in fisher_kpp lotka_volterra schnakenberg sir mass_action; do
  for s in 0 1 2 3 4 5 6 7 8 9; do
    job "$OUT/recovery/${b}_s${s}" src.experiments.E1 "$b" $RECIPE \
      --activation relu --noise-std 1e-3 --seed $s
  done
done
run_jobs
tube_metrics recovery

#!/usr/bin/env bash
# Constrained, unconstrained and penalty-method model on B1-B5, 10 seeds each,
# one run per model (Tables 2 and 3). 150 runs.
source "$(dirname "$0")/_common.sh"
for b in fisher_kpp lotka_volterra schnakenberg sir mass_action; do
  for s in 0 1 2 3 4 5 6 7 8 9; do
    for a in con uncon soft; do
      job "$OUT/comparison/${b}_s${s}_${a}" src.experiments.E2 "$b" $RECIPE \
        --activation relu --noise-std 1e-3 --seed $s --arms $a --soft-weight 10
    done
  done
done
run_jobs

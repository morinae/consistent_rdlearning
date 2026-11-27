#!/usr/bin/env bash
# Choice of the penalty weight on B4 (Table 6). 14 runs.
source "$(dirname "$0")/_common.sh"
for w in 1 10 100 1000; do
  case $w in 10|100) seeds="0 1 2 3 4" ;; *) seeds="0 1" ;; esac
  for s in $seeds; do
    job "$OUT/penalty_weight/w${w}_s${s}" src.experiments.E2 sir $RECIPE \
      --activation relu --noise-std 1e-3 --seed $s --arms soft --soft-weight $w
  done
done
run_jobs

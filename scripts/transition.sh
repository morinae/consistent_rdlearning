#!/usr/bin/env bash
# Transition functions X1-X3 at five cut-off levels on B4, seed 0
# (Table 4, Figure 2). One job looping over the 15 combinations.
source "$(dirname "$0")/_common.sh"
out="$OUT/transition"
if [ -n "${DRY_RUN:-}" ]; then
  echo "E3 transition sweep -> $out"
elif [ ! -f "$out/results.json" ]; then
  mkdir -p "$out"
  $PY -u -m src.experiments.E3 --bench-name sir --nt 81 --nx 129 --n-ICs 4 \
    --epochs 800 --warm-epochs 300 --width 64 --depth 3 --activation relu \
    --noise-std 1e-3 --lam-end 1000 --mu-end 1000 --seed 0 \
    --chi-kinds mollified tanh quintic --eps-list 0.5 0.2 0.1 0.05 0.02 \
    --out "$out" > "$out/run.log" 2>&1
fi

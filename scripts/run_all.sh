#!/usr/bin/env bash
# All runs of the paper, followed by the tables and figures. About 10 hours
# with 6 parallel runs on a 14-core laptop.
set -euo pipefail
cd "$(dirname "$0")"
bash recovery.sh
bash comparison.sh
bash penalty_weight.sh
bash transition.sh
bash appendix.sh
cd ..
OUT=${OUT:-runs}
${PYTHON:-python} analysis/paper_tables.py --root "$OUT"
${PYTHON:-python} analysis/figure_transition.py --results "$OUT/transition/results.json"
${PYTHON:-python} analysis/figure_rollout.py --retrain

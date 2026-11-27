# Shared settings of the run scripts, sourced by each of them.
#
# Environment variables:
#   PYTHON   python interpreter            (default: python)
#   WORKERS  number of runs in parallel    (default: 6)
#   OUT      output root for the runs      (default: runs)
#   DRY_RUN  if set, only print the commands
#
# Each run uses two CPU threads. Runs whose summary.json already exists are
# skipped, so an interrupted script can simply be restarted.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PY=${PYTHON:-python}
WORKERS=${WORKERS:-6}
OUT=${OUT:-runs}
export OMP_NUM_THREADS=2 TORCH_NUM_THREADS=2

# Recipe of the paper (Table 5), shared by most blocks.
RECIPE="--epochs 1500 --warm-epochs 250 --n-ICs 4 --nx 129 --nt 81 \
--width 64 --depth 3 --chi-kind quintic --eps 0.05 --lam-end 1000 --mu-end 1000"

JOBS=$(mktemp)
trap 'rm -f "$JOBS"' EXIT

# job <output dir> <module> <arguments...>
job() {
  local out=$1; shift
  [ -f "$out/summary.json" ] && return 0
  echo "mkdir -p $out && $PY -u -m $* --out $out > $out.log 2>&1" >> "$JOBS"
}

run_jobs() {
  local n
  n=$(wc -l < "$JOBS")
  if [ -n "${DRY_RUN:-}" ]; then cat "$JOBS"; : > "$JOBS"; return 0; fi
  echo "[$(date +%H:%M:%S)] $n runs, $WORKERS in parallel"
  if [ "$n" -gt 0 ]; then
    xargs -a "$JOBS" -P "$WORKERS" -I CMD bash -c CMD
  fi
  : > "$JOBS"
  echo "[$(date +%H:%M:%S)] done"
}

# Generalization-tube and on-manifold errors for runs with a saved model.pt.
tube_metrics() {
  [ -n "${DRY_RUN:-}" ] && return 0
  $PY analysis/compute_on_manifold.py --root "$OUT" --include "$1"
}

python_int() { $PY -c "print(int(round($1)))"; }
python_float() { $PY -c "print(round($1, 4))"; }

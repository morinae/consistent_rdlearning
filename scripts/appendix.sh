#!/usr/bin/env bash
# Extended experiments of Appendix B (except the penalty weight, see
# penalty_weight.sh): activation functions (Table 7), observation operators
# (Table 8), noise levels, identifiability of (D, f), network capacity and
# regularization schedules. 143 runs.
source "$(dirname "$0")/_common.sh"

# Activation functions; the ReLU rows are the runs of recovery.sh.
for b in fisher_kpp lotka_volterra schnakenberg sir mass_action; do
  for a in requ tanh; do
    for s in 0 1 2 3 4; do
      job "$OUT/activation/${b}_${a}_s${s}" src.experiments.E1 "$b" $RECIPE \
        --activation $a --noise-std 1e-3 --seed $s
    done
  done
done

# Observation operators on B4.
for k in identity subsample fourier; do
  for s in 0 1 2 3 4; do
    job "$OUT/observation/sir_${k}_s${s}" src.experiments.E1 sir $RECIPE \
      --activation relu --noise-std 1e-3 --seed $s --K-kind $k --K-stride 2 --K-modes 16
  done
done

# Noise levels; sigma = 1e-3 are the runs of recovery.sh.
for b in lotka_volterra sir; do
  for sg in 1e-2 1e-1; do
    for s in 0 1 2; do
      job "$OUT/noise/${b}_sig${sg}_s${s}" src.experiments.E1 "$b" $RECIPE \
        --activation relu --noise-std $sg --seed $s
    done
  done
done

# Identifiability of (D, f): time horizon on B3, overlapping reactants on B5,
# and twice the number of initial conditions.
for s in 0 1 2 3 4; do
  for T in 30 15; do
    job "$OUT/identifiability/B3_T${T}_s${s}" src.experiments.E1 schnakenberg $RECIPE \
      --T $T --activation relu --noise-std 1e-3 --seed $s
  done
  job "$OUT/identifiability/B5_overlap_s${s}" src.experiments.E1 mass_action_overlap $RECIPE \
    --activation relu --noise-std 1e-3 --seed $s
  for b in lotka_volterra schnakenberg sir; do
    job "$OUT/identifiability/${b}_L8_s${s}" src.experiments.E1 "$b" \
      --epochs 1500 --warm-epochs 250 --n-ICs 8 --nx 129 --nt 81 \
      --width 64 --depth 3 --activation relu --chi-kind quintic --eps 0.05 \
      --noise-std 1e-3 --lam-end 1000 --mu-end 1000 --seed $s
  done
done

# Network capacity W = 128, D_net = 4 on B3 and B4.
for b in schnakenberg sir; do
  for s in 0 1 2; do
    job "$OUT/capacity/${b}_w128d4_s${s}" src.experiments.E1 "$b" \
      --warm-epochs 250 --epochs 1500 --n-ICs 4 --nx 129 --nt 81 \
      --chi-kind quintic --eps 0.05 --activation relu \
      --width 128 --depth 4 --lam-end 1000 --mu-end 1000 --seed $s
  done
done

# Regularization schedules on B2 (E_w = 200, E = 600). The approximation level
# m enters through the width W(m) and the cut-off eps^m = 0.5 m^(-1/2).
SCHED="--warm-epochs 200 --epochs 600 --n-ICs 4 --nx 129 --nt 81 \
--chi-kind quintic --activation relu --depth 3"
# fixed noise level, constant and ramped schedules (width capped at 200)
for m in 50 200; do
  case $m in 50) width=113 ;; 200) width=200 ;; esac
  eps=$(python_float "0.5 * $m ** -0.5")
  for sched in constant scaled extreme; do
    case $sched in
      constant) lam=1000 ;;
      scaled)   lam=$(python_int "200 * $m ** 0.5") ;;
      extreme)  lam=$(python_int "1e4 * $m ** 0.5") ;;
    esac
    for s in 0 1 2; do
      job "$OUT/schedules_fixed_noise/m${m}_${sched}_s${s}" src.experiments.E1 lotka_volterra \
        $SCHED --eps $eps --width $width --lam-end $lam --mu-end $lam --seed $s
    done
  done
done
# noise level coupled to the schedule, sigma(m) = 1e-3 * 50 / m
for m in 50 100 200 400; do
  width=$(python_int "16 * $m ** 0.5")
  eps=$(python_float "0.5 * $m ** -0.5")
  lam=$(python_int "200 * $m ** 0.5")
  sig=$($PY -c "print(1e-3 * 50 / $m)")
  for s in 0 1 2; do
    job "$OUT/schedules_coupled/m${m}_joint_s${s}" src.experiments.E1 lotka_volterra \
      $SCHED --eps $eps --width $width --lam-end $lam --mu-end $lam --noise-std $sig --seed $s
  done
done

run_jobs
for block in activation observation noise identifiability capacity; do
  tube_metrics $block
done

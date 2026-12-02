# consistent_rdlearning

This repository provides the source code for the paper "Physically Consistent Model Learning for Reaction-Diffusion Systems" (see [Publication](#publication)). It contains the implementation of the physically consistent parameterization of reaction terms, the learning framework, the scripts to reproduce all numerical results of the paper, and the precomputed results of these runs.

## Requirements
The code was written and tested with Python 3.12 under Linux, on CPU. The dependencies are listed in [requirements.txt](requirements.txt) and can be installed, e.g., by
```
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
No further installation is needed. All commands below are run from the root of the repository. The tests are run by
```
python -m pytest tests
```

## Quick start
The tables and figures of the paper can be reproduced from the precomputed results in [results](results/) within a few minutes, without any training:
```
python analysis/paper_tables.py        # Tables 2, 3, 6, 7, 8 and the numbers in the text
python analysis/figure_transition.py   # Table 4 and Figure 2
python analysis/figure_rollout.py      # Figure 1
```
The tables are printed to the terminal, the figures are written to `figures/`.

A single training run, e.g. the constrained model on the SIR benchmark (B4) with seed 0, takes about five minutes:
```
python -m src.experiments.E1 sir --seed 0 --out runs/demo
```
It writes a `summary.json` with the errors, the trained network and a few plots to `runs/demo`.

## Reproducing the results of the paper
All runs of the paper are started by
```
bash scripts/run_all.sh
```
which takes about 10 hours with 6 runs in parallel on a 14-core laptop. The runs are written to `runs/`, and the tables and figures are then computed from there. The runs can also be started block by block:

| script | runs | paper |
|---|---|---|
| `scripts/recovery.sh` | 50 | Table 2 (row B1), text of Subsection 5.2 and Appendix B |
| `scripts/comparison.sh` | 120 | Tables 2 and 3 |
| `scripts/penalty_weight.sh` | 14 | Table 6 |
| `scripts/transition.sh` | 1 | Table 4, Figure 2 |
| `scripts/appendix.sh` | 143 | Tables 7 and 8, text of Appendix B |

and evaluated by
```
python analysis/paper_tables.py --root runs
python analysis/figure_transition.py --results runs/transition/results.json
python analysis/figure_rollout.py --retrain
```
The number of parallel runs, the Python interpreter and the output directory can be set by the environment variables `WORKERS`, `PYTHON` and `OUT`. With `DRY_RUN=1` the scripts only print the commands. Runs whose `summary.json` already exists are skipped, so an interrupted script can be restarted.

> [!NOTE]
> The runs are deterministic on a fixed machine. On different hardware or with different library versions, the numbers can deviate slightly from those in the paper.

## Description of the code

**Model and learning framework:** *see [src](src/)*
* <code>benchmarks.py</code>: the five reaction-diffusion systems B1-B5 of the paper (Table 1)
* <code>rd_solver.py</code>: reference solver used to generate the data
* <code>param_class.py</code>: feed-forward networks for the reaction term
* <code>chi.py</code>: transition functions $\chi^m$ (X1 mollified Heaviside, X2 tanh, X3 quintic)
* <code>modification.py</code>: the modification of the reaction term that enforces quasipositivity
* <code>observation.py</code>: observation operators $K^m$ (identity, subsampling, Fourier truncation)
* <code>loss.py</code>: discretized all-at-once loss
* <code>training.py</code>: training loop (warm-up and all-at-once stage)
* <code>metrics.py</code>: error measures and the empirical quasipositivity violation

**Experiments:** *see [src/experiments](src/experiments/)*
* <code>E1.py</code>: learning of a single model on one benchmark (recovery, activation functions, observation operators, noise, identifiability, capacity, schedules)
* <code>E2.py</code>: constrained, unconstrained and penalty-method model on the same data, including the stress roll-outs
* <code>E3.py</code>: sweep over transition functions and cut-off levels

Calling a module with `--help` lists its options. Some options are not used in the paper.

**Evaluation:** *see [analysis](analysis/)*
* <code>paper_tables.py</code>: Tables 2, 3, 6, 7, 8 and the numbers quoted in the text
* <code>figure_transition.py</code>: Table 4 and Figure 2
* <code>figure_rollout.py</code>: Figure 1
* <code>compute_on_manifold.py</code>: reaction-term errors on the data and on the generalization tube
* <code>agg_ferr.py</code>: aggregation of the errors over seeds, including the bounding-box normalization

**Precomputed results:** *see [results](results/)*

One directory per run with its `summary.json` and the trained network(s), grouped as the scripts above (`recovery`, `comparison`, `penalty_weight`, `transition`, `activation`, `observation`, `noise`, `identifiability`, `capacity`, `schedules_fixed_noise`, `schedules_coupled`), and the cached roll-outs of Figure 1 in `figure_rollout`.

## Authors of the code
* Erion Morina [erion.morina@uni-graz.at](mailto:erion.morina@uni-graz.at)
* Martin Holler [martin.holler@uni-graz.at](mailto:martin.holler@uni-graz.at)

EM is affiliated with the Department of Mathematics and Scientific Computing, University of Graz, Graz, Austria. MH is affiliated with the IDea_Lab - The Interdisciplinary Digital Lab at the University of Graz, Graz, Austria.

The code was written with the assistance of Claude (Anthropic).

## Publication
> [!IMPORTANT]
> If you use this code, please cite the following associated publication.
* E. Morina and M. Holler. Physically Consistent Model Learning for Reaction-Diffusion Systems. ArXiv preprint 2512.14240, 2026.

## License
The code in this project is licensed under the GPLv3 license - see the [LICENSE](LICENSE) file for details.

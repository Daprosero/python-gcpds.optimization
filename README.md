# GCPDS - Optimization

## CL-RPINN: reproducing the paper

This repository holds the code, the data and the notebooks behind the paper *CL-RPINN: A Feasible-by-Construction Closure-Layer Regularized Physics-Informed Neural Network for Steady-State Natural Gas Dispatch* (Pérez-Rosero, Montes-Monsalve and Álvarez-Meza, submitted to RACCEFYN). Every table, statistic and figure of the paper can be regenerated from this repository, either from the committed results in minutes or by rerunning the experiments from scratch.

### Setup

Python 3.11. From the repository root:

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r CLRPINN/requirements.txt
pytest -q tests/test_reproducibility.py      # Tables 3 and 4 and the figure copies match the paper
```

IPOPT runs through GEKKO, which ships the solver; no separate install is needed. Figures 1 and 2 (TikZ) need `pdflatex`.

### Notebooks

The notebooks in `CLRPINN/Notebooks/` run in order. Each one wraps the scripts that produced the published results. Steps 00 to 03 have a `REGENERATE` switch. Off (the default), they read and check the committed data. On, they rerun their step and **overwrite** the committed files, which the later notebooks then read. Steps 04 and 05 always recompute.

| Notebook | What it does | Committed output it reads or overwrites | Time if regenerated |
|---|---|---|---|
| `00_data` | Draws the demand scenarios S, M, D of both networks (seed 0, 70/30 split) | `RPINN/Data/v1-paper-run/*/split/8_test.npy`, `CLRPINN/Data/net48-run/*/split/48_test.npy` | 1 min |
| `01_train_clrpinn` | Trains CL-RPINN, 5 seeds × 2 networks × 3 scenarios (`python -m CLRPINN.poc_runs`) | `CLRPINN/Results/full-run/*/out/*/{pred,record,theta}_*`; seed-0 timing runs in `CLRPINN/Results/train-mac/` | ~20 min (8-node) and ~70 min (48-node) per run on a 4-core CPU |
| `02_baselines` | Solves with IPOPT and IPOPT* (`python -m RPINN.ipopt_runs`); the published RPINN model | `CLRPINN/Data/net8-ipopt-mac`, `CLRPINN/Data/net48-run/*/{ipopt,ipopt_star}`, `RPINN/Data/v1-paper-run` | minutes (IPOPT*) to hours (IPOPT, 60 s cap) |
| `03_timing` | Prediction and solve times on one machine (`tools/timing_*.py`); needs the weights from 01 | `CLRPINN/Results/timing-{e3,pob,batch,batch-v1}` | ~3 h |
| `04_analysis` | Shared feasibility check, McNemar and Wilcoxon tests with Holm, Tables 2-4 compared with the paper (`tools/full_analysis.py`) | `CLRPINN/Results/full/{tables.json, significance_full.json, arrays.npz}` | 1 min |
| `05_paper_figures` | The eight paper figures, compared with the committed copies (`tools/results_figures.py`, TikZ sources) | `CLRPINN/Results/paper-figures/` (R1-R6) and `paper-figures/paper/` | 1 min |

The trained weights (about 760 MB) are not committed. The analysis reads the per-sample predictions, records and capacity scales of every run instead, so 04 and 05 reproduce the paper without them. Rerunning 01 recreates the weights, and 03 needs them.

### Where each paper result comes from

| Paper | Notebook | File |
|---|---|---|
| Table 2 (architecture, parameters) | 04 | computed from `CLRPINN.model.flow_model_v2` |
| Table 3 (convergence, McNemar) | 04 | `CLRPINN/Results/full/tables.json` (E0, E1, E1b) |
| Table 4 (cost gap, Wilcoxon, unsupplied gas) | 04 | `tables.json` (E3, E3b) |
| Figure 1 (method summary), Figure 2 (networks) | 05 | `paper-figures/tikz/{summary,networks}.tex` |
| Figure 3 (residuals) | 05 | `paper-figures/paper/residuals.pdf` (R1) |
| Figure 4 (tolerance) | 05 | `paper/tolerance.pdf` (R2) |
| Figure 5 (limits) | 05 | `paper/limits.pdf` (R3) |
| Figure 6 (cost) | 05 | `paper/cost.pdf` (R4) |
| Figure 7 (time) | 05 | `paper/time.pdf` (R5) |
| Figure 8 (scaling) | 05 | `paper/scaling.pdf` (R6) |
| Training times in the text | 01, 04 | `CLRPINN/Results/train-mac` (seed 0, one machine) |

### Hardware used for the paper

The 30 CL-RPINN runs trained on Kaggle CPU sessions (4 cores, Python 3.11; notebooks in `tools/kaggle/fullrun/`). The solvers, the timing and the seed-0 training-time runs ran on one 8-core Apple-silicon Mac (Python 3.11.14, GEKKO 1.3.3). Absolute times differ across machines; the paper reports ratios between methods measured on the same machine.

## About this repository

The provided code constitutes a comprehensive framework for research and development in the fields of artificial intelligence and computational biology. Its architecture consists of specialized modules addressing key aspects of modeling, machine learning, and optimization, with an emphasis on code robustness and reusability.

From a technical perspective, the code includes:

Training Data Generation: Functionality for generating synthetic data and manipulating real datasets, with advanced options for controlled noise introduction and simulation of specific scenarios.

Machine Learning Model Development: Tools for constructing and customizing machine learning models, including deep neural network architectures and supervised and unsupervised learning algorithms.

Performance Evaluation: Capabilities for systematically evaluating model performance under various conditions, using statistical metrics and visualizations to analyze prediction quality and generalization ability.

Optimization Solver Comparison: Functionality for comparing different optimization methods used in solving specific problems, with tools for measuring convergence, computational efficiency, and scalability.

The underlying technical approach is based on the efficient implementation of algorithms and data structures, leveraging high-performance software libraries, and adopting software engineering practices such as modularity, encapsulation, and detailed documentation.


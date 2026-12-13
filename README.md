# A Constructive Approach to Bipartite Graph Realization in D-Mapper

Code and trial-level records for the paper, prepared for FJCAI 2027.

**Authors:** Minh-Khoi Pham, Minh-Huy Bui, Quyet Le Chi Nguyen, Quang-Thinh Bui

## Setup

    pip install -r requirements.txt

The records in `results/` were produced with Python 3.10.12 and the versions in `requirements.txt`.

## Run

    python DMapper.py --experiment all --headless --output-dir results_new

Single experiments: `--experiment` with one of `baseline`, `sample-size`, `perturbation`,
`two-part`, `iris`, `failure`, `disconnected`.

## Seed schedule

Base seed: 2026 (Iris target: 314159). The formulas are in `DMapper.py`.
In the sample-size experiment the graph seed is `2026 + 1000000 + |V|*100000 + run`,
so all requested ratios are evaluated on the same 30 graphs per graph size.

## Records

| Paper item | File in `results/` |
|---|---|
| Table I, 200 reference runs | `graph_benchmark_200_runs_raw.csv` |
| Figure 1, separation margin | `canonical_search_D_vs_margin.png`, `canonical_search_trajectory.csv` |
| D0 / Delta D grid | `D0_DeltaD_sensitivity.csv` |
| Figure 2, sample size (1050 runs) | `sample_size_raw.csv`, `sample_size_success_rate.png` |
| Perturbation robustness | `perturbation_robustness_raw.csv` |
| Controlled failures | `failure_modes_raw.csv` |
| Table II, stratification | `stratification/stratification_paired_raw.csv` |
| Iris | `iris_feasibility_summary.csv` |
| Disconnected targets (30 runs) | `disconnected_targets_raw.csv` |

Runtimes depend on the machine and will differ from those in the paper.
A few secondary diagnostic columns (capacity deficits, EM iteration counts) can also differ slightly across platforms.

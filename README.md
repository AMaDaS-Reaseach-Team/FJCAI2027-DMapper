# A Constructive Approach to Bipartite Graph Realization in D-Mapper

Code and trial-level records for the paper
*A Constructive Approach to Bipartite Graph Realization in D-Mapper* (FJCAI 2027).

## Setup

    pip install -r requirements.txt

The records in `results/` were produced with Python 3.10.12 and the versions in `requirements.txt`.

## Run

    python DMapper.py --experiment all --headless --output-dir results_new

Single experiments: `--experiment` with one of `baseline`, `sample-size`, `perturbation`,
`two-part`, `iris`, `failure`.

## Seed schedule

Base seed: 2026 (Iris target: 314159). The formulas are in `DMapper.py`.
In the sample-size experiment the graph seed is `2026 + 1000000 + |V|*100000 + run`,
so all requested ratios are evaluated on the same 30 graphs per graph size.

## Records

| Paper item | File in `results/` |
|---|---|
| Table I, 200 reference runs | `graph_benchmark_200_runs_raw.csv` |
| Figure 1, separation margin | `p2_algorithm2_D_vs_margin.png`, `p2_algorithm2_trajectory.csv` |
| D0 / Delta D grid | `p2_D0_DeltaD_sensitivity.csv` |
| Figure 2, sample size (1050 runs) | `p1_sample_size_stress_raw.csv`, `p1_sample_size_success_rate.png` |
| Perturbation robustness | `p1_perturbation_robustness_raw.csv` |
| Controlled failures | `p2_failure_modes_raw.csv` |
| Table II, stratification | `two_part_bfs/work4_paired_raw.csv` |
| Iris | `iris_feasibility_summary.csv` |

Runtimes depend on the machine and will differ from those in the paper.

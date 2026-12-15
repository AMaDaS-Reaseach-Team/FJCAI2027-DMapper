# Constructive Bipartite Graph Realization with Distribution-Guided Mapper

Code and data for the numerical experiments of the paper (FJCAI 2027).

**Authors:** Minh-Khoi Pham, Minh-Huy Bui, Quyet Le Chi Nguyen, Quang-Thinh Bui

## Run (Python 3.11)

    pip install -r requirements.txt
    python run_experiments.py

The script reproduces the realization results for the target graphs G_A and G_B (two BFS roots
each) and the two illustrative cases on the separation and capacity conditions.

## Files

| File | Content |
|---|---|
| `data/graph_A.csv` | G_A: 10 vertices, 9 edges |
| `data/graph_B.csv` | G_B: 50 vertices, 63 edges |
| `run_experiments.py` | Construction and experiments |
| `results/realization_results.csv` | Realization results table |

The observations are the Digits data shipped with scikit-learn (`sklearn.datasets.load_digits`).

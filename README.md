# A Constructive Approach to Bipartite Graph Realization in D-Mapper

Code and data for the experiments of the paper, prepared for FJCAI 2027.

**Authors:** Minh-Khoi Pham, Minh-Huy Bui, Quyet Le Chi Nguyen, Quang-Thinh Bui

## Setup (Python 3.11)

    pip install -r requirements.txt

## Run

    python run_experiments.py

The script prints the realization results for the four configurations (two target graphs,
two BFS roots each), saves them to `results/table1.csv`, and reproduces the two rejected cases
(separation and capacity).

## Data

| File | Content |
|---|---|
| `data/graph_10.csv` | Target graph with 10 vertices and 9 edges |
| `data/graph_50.csv` | Target graph with 50 vertices and 63 edges |

The observations are the Digits data shipped with scikit-learn (`sklearn.datasets.load_digits`).
Runtimes depend on the machine.

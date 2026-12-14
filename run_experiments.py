"""Experiments of Section IV: bipartite graph realization with D-Mapper on the Digits data.

Run:  python run_experiments.py
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import csv
import math
import platform
import statistics
import time
from pathlib import Path

import networkx as nx
import numpy as np
import scipy
import sklearn
from scipy.stats import norm
from sklearn.datasets import load_digits
from sklearn.mixture import GaussianMixture

ROOT = Path(__file__).resolve().parent
GRAPHS = {"graph_10": (8, 1), "graph_50": (38, 1)}  # graph file -> BFS roots
D_START, D_TRIALS = 3, 100
RHO_START, RHO_TRIALS = 0.1, 30
SEED = 2026
TIMING_RUNS = 10


def load_graph(name):
    with open(ROOT / "data" / f"{name}.csv", newline="") as fh:
        return nx.Graph((int(r["u"]), int(r["v"])) for r in csv.DictReader(fh))


def bfs_structure(G, root):
    dist = nx.single_source_shortest_path_length(G, root)
    k = max(dist.values()) + 1
    levels = [sorted(v for v in G if dist[v] == i) for i in range(k)]
    edges = [
        sorted(tuple(sorted(e)) for e in G.edges if sorted((dist[e[0]], dist[e[1]])) == [i, i + 1])
        for i in range(k - 1)
    ]
    m_star = max(max(map(len, edges)), max(map(len, levels)))
    return k, levels, edges, m_star


def fit_gmm(x, k, D):
    """1-D GMM with fixed initialisation; returns means and std devs sorted by mean."""
    gmm = GaussianMixture(
        n_components=k, covariance_type="diag", tol=1e-8, max_iter=5000, reg_covar=1e-12,
        random_state=SEED, weights_init=np.full(k, 1 / k),
        means_init=(np.arange(1, k + 1) * D).reshape(-1, 1),
        precisions_init=np.full((k, 1), 1.5),
    ).fit(x.reshape(-1, 1))
    order = np.argsort(gmm.means_[:, 0])
    return gmm.means_[order, 0], np.sqrt(gmm.covariances_[order, 0])


def separation(x, mu, sigma):
    """Return (ordering_ok, B, S) of the Proposition."""
    xs = np.sort(x)
    z = [xs[0]] + [xs[np.argmin(np.abs(xs - (a + b) / 2))] for a, b in zip(mu[:-1], mu[1:])] + [xs[-1]]
    z = np.array(z)
    ok = bool(np.all(z[:-1] < mu) and np.all(mu < z[1:]))
    R = max(np.max(mu - z[:-1]), np.max(z[1:] - mu))
    d0 = np.min(np.diff(mu))
    return ok, float(R / sigma.min()), float(d0 / sigma.max())


def canonical_sample(k, D):
    return np.array([i * D + a for i in range(1, k + 1) for a in (-1, 0, 1)], float)


def expanded_sample(k, D, M, rho):
    offsets = rho * (2 * np.arange(1, M + 1) - M - 1) / (2 * M)
    return np.array([i * D + a + d for i in range(1, k + 1) for a in (-1, 0, 1) for d in offsets])


def rank_filter(Y, values):
    """f = h o r: the observation of rank j receives the j-th smallest designed value."""
    sd = Y.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    score = ((Y - Y.mean(axis=0)) / sd).mean(axis=1)
    order = np.lexsort((np.arange(len(score)), score))
    f = np.empty(len(score))
    f[order] = np.sort(values)
    return f


def cover_regions(f, mu, sigma, t):
    """Overlap regions O_i, exclusive regions Q_i and strict-consecutiveness flag."""
    A = np.array([(f > m - t * s) & (f < m + t * s) for m, s in zip(mu, sigma)])
    k, count = len(mu), A.sum(axis=0)
    O = [np.flatnonzero(A[i] & A[i + 1]) for i in range(k - 1)]
    Q = [np.flatnonzero(A[i] & (count == 1)) for i in range(k)]
    consecutive = (
        all(len(o) for o in O)
        and not any((A[i] & A[j]).any() for i in range(k) for j in range(i + 2, k))
        and bool(np.all(count > 0))
    )
    return O, Q, consecutive


def first_canonical_D(k):
    for D in range(D_START, D_START + D_TRIALS):
        x = canonical_sample(k, D)
        ok, B, S = separation(x, *fit_gmm(x, k, D))
        if ok and B < S:
            return D
    raise RuntimeError("no canonical configuration found")


def realize(G, root, Y):
    k, levels, edges, m_star = bfs_structure(G, root)
    M = len(Y) // (3 * k)
    D = first_canonical_D(k)

    rho = RHO_START
    for _ in range(RHO_TRIALS):
        f = rank_filter(Y, expanded_sample(k, D, M, rho))
        mu, sigma = fit_gmm(f, k, D)
        ok, B, S = separation(f, mu, sigma)
        if ok and B < S:
            t = (B + S) / 2
            O, Q, consecutive = cover_regions(f, mu, sigma, t)
            if consecutive and all(len(a) >= M for a in O + Q) and M >= m_star:
                break
        rho /= 2
    else:
        raise RuntimeError("no expanded configuration found")

    # partition of the regions according to the vertices and edges of G
    clusters = {v: set() for v in G}
    for i in range(k):
        for j, y in enumerate(Q[i]):
            clusters[levels[i][j % len(levels[i])]].add(int(y))
    for i in range(k - 1):
        for j, y in enumerate(O[i]):
            for v in edges[i][j % len(edges[i])]:
                clusters[v].add(int(y))

    # D-Mapper graph: clusters are nodes, non-empty intersections are edges
    mapper = nx.Graph()
    mapper.add_nodes_from(G)
    mapper.add_edges_from((u, v) for u in G for v in G if u < v and clusters[u] & clusters[v])
    target = {frozenset(e) for e in G.edges}
    built = {frozenset(e) for e in mapper.edges}
    return {
        "V": G.number_of_nodes(), "E": G.number_of_edges(), "root": root, "k": k, "m_star": m_star,
        "M": M, "N": len(Y), "D": D, "p0": float(2 * norm.sf(t)),
        "mismatch": len(target ^ built), "isomorphic": nx.is_isomorphic(G, mapper),
    }


def common_sample_size(G, roots):
    info = [bfs_structure(G, r) for r in roots]
    step = math.lcm(*[3 * k for k, *_ in info])
    N = step
    while any(N // (3 * k) < m for k, _, _, m in info):
        N += step
    return N


def rejected_cases(G, X):
    print("\nRejected case 1 (separation): 10-vertex graph, root 1, D = 3")
    k = bfs_structure(G, 1)[0]
    x = canonical_sample(k, 3)
    ok, B, S = separation(x, *fit_gmm(x, k, 3))
    print(f"  ordering ok = {ok}, B = {B:.4f}, S = {S:.4f}, B < S = {B < S}")

    print("Rejected case 2 (capacity): 10-vertex graph, root 8, D = 4, M = 1, N = 18")
    k, levels, edges, m_star = bfs_structure(G, 8)
    f = rank_filter(X[: 3 * k], expanded_sample(k, 4, 1, RHO_START))
    mu, sigma = fit_gmm(f, k, 4)
    ok, B, S = separation(f, mu, sigma)
    O, Q, consecutive = cover_regions(f, mu, sigma, (B + S) / 2)
    print(f"  m* = {m_star}, strictly consecutive cover = {consecutive}")
    print(f"  |O_i| = {[len(a) for a in O]}  |E_i| = {[len(a) for a in edges]}")
    print(f"  |Q_i| = {[len(a) for a in Q]}  |L_i| = {[len(a) for a in levels]}")


def main():
    X = load_digits().data
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}, "
          f"scikit-learn {sklearn.__version__}, NetworkX {nx.__version__}")
    print(f"{platform.platform()} ({platform.machine()}), 1 thread, median of {TIMING_RUNS} runs\n")

    rows = []
    for name, roots in GRAPHS.items():
        G = load_graph(name)
        assert nx.is_connected(G) and nx.is_bipartite(G)
        N = common_sample_size(G, roots)
        for root in roots:
            realize(G, root, X[:N])  # warm-up, not timed
            times = []
            for _ in range(TIMING_RUNS):
                start = time.perf_counter()
                row = realize(G, root, X[:N])
                times.append(time.perf_counter() - start)
            row["seconds"] = round(statistics.median(times), 3)
            rows.append(row)

    header = list(rows[0])
    print("  ".join(f"{h:>10}" for h in header))
    for row in rows:
        print("  ".join(f"{row[h]:>10.3g}" if h == "p0" else f"{str(row[h]):>10}" for h in header))

    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / "table1.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)

    rejected_cases(load_graph("graph_10"), X)


if __name__ == "__main__":
    main()

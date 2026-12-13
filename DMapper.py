import argparse
import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import random
import time
from collections import defaultdict, deque

import matplotlib


_backend_override = os.environ.get('DMAPPER_MPL_BACKEND')
if _backend_override:
    matplotlib.use(_backend_override)
elif '--headless' in sys.argv or (os.name != 'nt' and not os.environ.get('DISPLAY') and not os.environ.get('WAYLAND_DISPLAY') and sys.platform != 'darwin'):
    matplotlib.use('Agg')
elif os.name == 'nt':
    matplotlib.use('TkAgg')

import matplotlib.pyplot as plt
plt.ion()


PLOT_KEEP_WINDOWS_OPEN = True
_PLOT_LAST_REFRESH = 0.0


def show_plot_nonblocking(figure):
    if matplotlib.get_backend().lower() == 'agg':

        plt.close(figure)
        return

    figure.canvas.draw_idle()
    plt.show(block=False)
    plt.pause(0.05)


def refresh_plot_windows():
    global _PLOT_LAST_REFRESH
    if matplotlib.get_backend().lower() == 'agg' or not plt.get_fignums():
        return
    now = time.perf_counter()
    if now - _PLOT_LAST_REFRESH >= 0.5:
        plt.pause(0.001)
        _PLOT_LAST_REFRESH = now


FIGURE_FONT_SIZE = 14
plt.rcParams.update({
    'font.size': FIGURE_FONT_SIZE,
    'axes.titlesize': FIGURE_FONT_SIZE,
    'axes.labelsize': FIGURE_FONT_SIZE,
    'xtick.labelsize': FIGURE_FONT_SIZE,
    'ytick.labelsize': FIGURE_FONT_SIZE,
    'legend.fontsize': FIGURE_FONT_SIZE
})
import networkx as nx
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import norm
from sklearn.datasets import load_iris
from sklearn.mixture import GaussianMixture


D0 = 3.0
DELTA_D = 1.0
MAX_OUTER_ITERATIONS = 10000

EM_TOLERANCE = 1e-8
EM_MAX_ITERATIONS = 5000
REG_COVAR = 1e-12

AQS_MAX_ITERATIONS = 200000
NUMERICAL_TOLERANCE = 1e-12

INITIAL_RHO = 0.10
RHO_SHRINK_FACTOR = 0.50
MAX_RHO_ATTEMPTS = 30

MIN_LEVELS = 5
MAX_LEVELS = 8
EXTRA_EDGE_PROBABILITY = 0.05

GRAPH_SIZES = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
RUNS_PER_SIZE = 20
DIM = 2
BASE_SEED = 2026
PLOT_RUNS_PER_SIZE = 2

RUN_IRIS_EXPERIMENT = True
IRIS_TARGET_VERTICES = 10
IRIS_REQUIRED_LEVELS = 5
IRIS_SEED = 314159


RUN_SAMPLE_SIZE = True
RUN_PERTURBATION_ROBUSTNESS = True

SAMPLE_SIZE_GRAPH_SIZES = [20, 40, 60, 80, 100]
SAMPLE_SIZE_RATIOS = [0.50, 0.75, 0.90, 1.00, 1.25, 1.50, 2.00]
SAMPLE_SIZE_RUNS_PER_PAIR = 30

PERTURBATION_GRAPH_SIZES = [20, 40, 60, 80, 100]
ETA_VALUES = [1e-5, 1e-4, 1e-3, 5e-3, 1e-2, 2e-2, 5e-2, 1e-1]
PERTURBATION_SEEDS_PER_ETA = 30



RUN_FINITE_BEHAVIOR = True
RUN_FAILURE_MODE_ANALYSIS = True


D0_GRID = [2.5, 3.0, 4.0]
DELTA_D_GRID = [0.25, 0.5, 1.0, 2.0]


FAILURE_GRAPH_SIZES = [20, 60, 100]
FAILURE_RUNS_PER_SIZE = 10


# Graph generation and stratification
def build_adjacency(vertices, edges):
    adjacency = {vertex: set() for vertex in vertices}
    for u, v in edges:
        adjacency[u].add(v)
        adjacency[v].add(u)
    return adjacency


def check_no_self_loop(edges):
    return all(u != v for u, v in edges)


def check_no_odd_cycle(vertices, edges):
    adjacency = build_adjacency(vertices, edges)
    color = {}

    for start in vertices:
        if start in color:
            continue

        color[start] = 0
        queue = deque([start])

        while queue:
            u = queue.popleft()
            for v in adjacency[u]:
                if v not in color:
                    color[v] = 1 - color[u]
                    queue.append(v)
                elif color[v] == color[u]:
                    return False

    return True


def vertex_sort_key(vertex):
    try:
        return int(vertex.replace('v', ''))
    except Exception:
        return vertex


def bfs_levels(vertices, edges, root):
    adjacency = build_adjacency(vertices, edges)
    levels = {root: 1}
    queue = deque([root])

    while queue:
        u = queue.popleft()
        for v in sorted(adjacency[u], key=vertex_sort_key):
            if v not in levels:
                levels[v] = levels[u] + 1
                queue.append(v)

    return levels


def count_edges_between_levels(edges, levels):
    result = defaultdict(list)

    for u, v in edges:
        level_u = levels[u]
        level_v = levels[v]

        if abs(level_u - level_v) != 1:
            raise RuntimeError(
                f'Edge ({u}, {v}) does not join consecutive levels.'
            )

        j = min(level_u, level_v)
        result[j].append((u, v))

    for j in result:
        result[j] = sorted(
            result[j],
            key=lambda edge: (
                vertex_sort_key(edge[0]),
                vertex_sort_key(edge[1])
            )
        )

    return result


def compute_edge_counts(edges, levels):
    k = max(levels.values())
    edges_between_levels = count_edges_between_levels(edges, levels)
    n_j = {
        j: len(edges_between_levels[j])
        for j in range(1, k)
    }
    n_max = max(n_j.values())
    return n_j, n_max, edges_between_levels


def compute_level_statistics(vertices, edges, levels):
    k = max(levels.values())

    level_sizes = {
        level: sum(1 for vertex in vertices if levels[vertex] == level)
        for level in range(1, k + 1)
    }
    ell_max = max(level_sizes.values())

    n_j, n_max, edges_between_levels = compute_edge_counts(
        edges=edges,
        levels=levels
    )
    m_star = max(n_max, ell_max)

    return {
        'k': k,
        'level_sizes': level_sizes,
        'ell_max': ell_max,
        'n_j': n_j,
        'n_max': n_max,
        'm_star': m_star,
        'edges_between_levels': edges_between_levels
    }


def generate_graph_for_vertex_size(
    n_vertices,
    seed=None,
    min_levels=5,
    max_levels=8,
    max_trials=10000,
    extra_edge_probability=0.05
):
    if n_vertices < min_levels:
        raise ValueError('The number of vertices must be >= the minimum number of levels.')

    if not 0.0 <= extra_edge_probability <= 1.0:
        raise ValueError('extra_edge_probability must lie in [0,1].')

    rng = random.Random(seed)
    k_upper = min(max_levels, n_vertices)

    for _ in range(max_trials):
        k = rng.randint(min_levels, k_upper)
        vertices = [f'v{i}' for i in range(1, n_vertices + 1)]
        shuffled_vertices = vertices[:]
        rng.shuffle(shuffled_vertices)

        backbone = shuffled_vertices[:k]
        root = backbone[0]
        designed_level_groups = defaultdict(list)

        for level in range(1, k + 1):
            designed_level_groups[level].append(backbone[level - 1])

        for vertex in shuffled_vertices[k:]:
            level = rng.randint(2, k)
            designed_level_groups[level].append(vertex)

        edges = set()

        for level in range(1, k):
            u = backbone[level - 1]
            v = backbone[level]
            edges.add(tuple(sorted((u, v))))

        for level in range(2, k + 1):
            for vertex in designed_level_groups[level]:
                if vertex == backbone[level - 1]:
                    continue
                parent = rng.choice(designed_level_groups[level - 1])
                edges.add(tuple(sorted((parent, vertex))))

        candidate_edges = []
        for level in range(1, k):
            for u in designed_level_groups[level]:
                for v in designed_level_groups[level + 1]:
                    edge = tuple(sorted((u, v)))
                    if edge not in edges:
                        candidate_edges.append(edge)

        rng.shuffle(candidate_edges)

        for edge in candidate_edges:
            if rng.random() < extra_edge_probability:
                edges.add(edge)

        edges = sorted(edges)
        levels = bfs_levels(vertices, edges, root)

        if len(levels) != len(vertices):
            continue
        if not check_no_self_loop(edges):
            continue
        if not check_no_odd_cycle(vertices, edges):
            continue
        if max(levels.values()) != k:
            continue
        if not all(abs(levels[u] - levels[v]) == 1 for u, v in edges):
            continue

        return vertices, edges, levels, root

    raise RuntimeError(
        f'Could not generate a valid graph with |V|={n_vertices}.'
    )


# Gaussian mixture fitting and canonical separation
def compute_z_values(data_R, means, tie_tolerance=1e-12):
    data_R = np.sort(np.asarray(data_R, dtype=float))
    means = np.asarray(means, dtype=float)
    k = len(means)

    Z = np.empty(k + 1, dtype=float)
    Z[0] = np.min(data_R)
    Z[-1] = np.max(data_R)

    for i in range(k - 1):
        midpoint = (means[i] + means[i + 1]) / 2.0
        distances = np.abs(data_R - midpoint)
        minimum_distance = np.min(distances)
        candidates = data_R[
            np.isclose(
                distances,
                minimum_distance,
                rtol=0.0,
                atol=tie_tolerance
            )
        ]
        Z[i + 1] = np.min(candidates)

    return Z


def fit_gmm_with_prescribed_initialization(
    data_R,
    k,
    D,
    em_tolerance=1e-8,
    em_max_iterations=5000,
    random_state=None
):
    data_R = np.asarray(data_R, dtype=float)
    X_for_gmm = data_R.reshape(-1, 1)

    initial_weights = np.full(k, 1.0 / k)
    initial_means = (
        np.arange(1, k + 1, dtype=float) * D
    ).reshape(-1, 1)
    initial_variance = 2.0 / 3.0
    initial_precisions = np.full((k, 1), 1.0 / initial_variance)

    gmm = GaussianMixture(
        n_components=k,
        covariance_type='diag',
        tol=em_tolerance,
        max_iter=em_max_iterations,
        n_init=1,
        init_params='random',
        weights_init=initial_weights,
        means_init=initial_means,
        precisions_init=initial_precisions,
        reg_covar=REG_COVAR,
        random_state=random_state
    )

    gmm.fit(X_for_gmm)

    unsorted_means = gmm.means_.reshape(-1)
    order = np.argsort(unsorted_means)

    return {
        'weights': gmm.weights_[order],
        'means': unsorted_means[order],
        'variances': gmm.covariances_.reshape(-1)[order],
        'sigmas': np.sqrt(gmm.covariances_.reshape(-1)[order]),
        'converged': bool(gmm.converged_),
        'n_iter': int(gmm.n_iter_),
        'lower_bound': float(gmm.lower_bound_),
        'gmm': gmm
    }


def evaluate_gmm_geometry(data_R, means, sigmas):
    data_R = np.asarray(data_R, dtype=float)
    means = np.asarray(means, dtype=float)
    sigmas = np.asarray(sigmas, dtype=float)

    Z = compute_z_values(data_R, means)
    mean_gaps = np.diff(means)

    P_sep = float(
        min(
            np.min(mean_gaps / sigmas[:-1]),
            np.min(mean_gaps / sigmas[1:])
        )
    )

    right_boundary_values = (Z[1:] - means) / sigmas
    left_boundary_values = (means - Z[:-1]) / sigmas
    P_bd = float(
        max(
            np.max(right_boundary_values),
            np.max(left_boundary_values)
        )
    )

    z_order_valid = (
        np.all(Z[:-1] < means)
        and np.all(means < Z[1:])
        and np.all(np.diff(Z) > 0)
    )

    return {
        'Z': Z,
        'P_sep': P_sep,
        'P_bd': P_bd,
        'z_order_valid': bool(z_order_valid)
    }


def run_canonical_search(
    k,
    D0=3.0,
    delta_D=1.0,
    max_outer_iterations=10000,
    em_tolerance=1e-8,
    em_max_iterations=5000,
    random_state=None
):
    if k < 2:
        raise ValueError('The canonical search requires k >= 2.')
    if D0 <= 2:
        raise ValueError('D0 must be greater than 2.')
    if delta_D <= 0:
        raise ValueError('delta_D must be greater than 0.')

    D = float(D0)
    history_rows = []

    for outer_iteration in range(1, max_outer_iterations + 1):
        X0 = np.array(
            [
                value
                for c in range(1, k + 1)
                for value in (c * D - 1, c * D, c * D + 1)
            ],
            dtype=float
        )


        try:
            gmm_result = fit_gmm_with_prescribed_initialization(
                data_R=X0,
                k=k,
                D=D,
                em_tolerance=em_tolerance,
                em_max_iterations=em_max_iterations,
                random_state=random_state
            )

            fitted_arrays = (
                gmm_result['weights'],
                gmm_result['means'],
                gmm_result['variances'],
                gmm_result['sigmas']
            )
            if any(not np.all(np.isfinite(a)) for a in fitted_arrays):
                raise FloatingPointError('GMM returned non-finite parameters.')
            if np.any(gmm_result['sigmas'] <= 0):
                raise FloatingPointError('GMM returned nonpositive standard deviation.')

            geometry = evaluate_gmm_geometry(
                data_R=X0,
                means=gmm_result['means'],
                sigmas=gmm_result['sigmas']
            )
            if not np.isfinite(geometry['P_sep']) or not np.isfinite(geometry['P_bd']):
                raise FloatingPointError('GMM geometry returned non-finite values.')
        except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as error:
            history_rows.append({
                'iteration': outer_iteration,
                'D': D,
                'P_sep': np.nan,
                'P_bd': np.nan,
                'P_sep-P_bd': np.nan,
                'EM_converged': False,
                'EM_iterations': np.nan,
                'Z_order_valid': False,
                'fit_error': str(error)
            })
            D += delta_D
            continue

        history_rows.append(
            {
                'iteration': outer_iteration,
                'D': D,
                'P_sep': geometry['P_sep'],
                'P_bd': geometry['P_bd'],
                'P_sep-P_bd': geometry['P_sep'] - geometry['P_bd'],
                'EM_converged': gmm_result['converged'],
                'EM_iterations': gmm_result['n_iter'],
                'Z_order_valid': geometry['z_order_valid']
            }
        )

        if (
            gmm_result['converged']
            and geometry['P_sep'] > geometry['P_bd']
            and geometry['z_order_valid']
        ):
            return {
                'X0': np.sort(X0),
                'D': D,
                'Z0': geometry['Z'],
                'weights': gmm_result['weights'],
                'means': gmm_result['means'],
                'variances': gmm_result['variances'],
                'sigmas': gmm_result['sigmas'],
                'P_sep': geometry['P_sep'],
                'P_bd': geometry['P_bd'],
                'outer_iteration': outer_iteration,
                'EM_iterations': gmm_result['n_iter'],
                'history': pd.DataFrame(history_rows)
            }

        D += delta_D

    raise RuntimeError(
        f'The canonical search did not converge after {max_outer_iterations} iterations.'
    )


# Packet expansion
def make_symmetric_offsets(M, rho):
    if M < 1:
        raise ValueError('M must be >= 1.')
    if rho <= 0:
        raise ValueError('rho must be > 0.')

    if M == 1:
        return np.array([0.0], dtype=float)

    offsets = np.linspace(-0.8 * rho, 0.8 * rho, M, dtype=float)
    offsets = offsets - np.mean(offsets)

    if not np.all(np.abs(offsets) < rho):
        raise RuntimeError('Perturbations do not satisfy |delta| < rho.')
    if len(np.unique(offsets)) != M:
        raise RuntimeError('Perturbations within a packet are not distinct.')

    return offsets


def make_random_zero_sum_offsets(M, rho, rng):
    if M < 1:
        raise ValueError('M must be >= 1.')
    if rho <= 0:
        raise ValueError('rho must be > 0.')

    if M == 1:
        return np.array([0.0], dtype=float)

    for _ in range(100):
        raw = rng.uniform(-1.0, 1.0, size=M)
        centered = raw - np.mean(raw)
        max_abs = np.max(np.abs(centered))

        if max_abs <= NUMERICAL_TOLERANCE:
            continue

        offsets = centered / max_abs * (0.8 * rho)

        if (
            np.all(np.abs(offsets) < rho)
            and len(np.unique(offsets)) == M
            and abs(np.sum(offsets)) < 1e-10
        ):
            return offsets.astype(float)

    raise RuntimeError(
        'Could not generate distinct zero-sum random perturbations.'
    )


def identify_boundary_index_for_base_value(
    base_value,
    canonical_Z,
    tolerance=1e-10
):
    for j in range(1, len(canonical_Z) - 1):
        if np.isclose(
            base_value,
            canonical_Z[j],
            rtol=0.0,
            atol=tolerance
        ):
            return j
    return 0


def build_expanded_projection(
    k,
    D,
    M,
    rho,
    canonical_Z,
    perturbation_mode='deterministic',
    random_state=None
):
    if perturbation_mode not in {'deterministic', 'random'}:
        raise ValueError(
            "perturbation_mode must be 'deterministic' or 'random'."
        )

    rng = np.random.default_rng(random_state)
    deterministic_offsets = (
        make_symmetric_offsets(M=M, rho=rho)
        if perturbation_mode == 'deterministic'
        else None
    )

    records = []
    record_id = 0

    for component in range(1, k + 1):
        for anchor in (-1, 0, 1):
            base_value = component * D + anchor
            boundary_index = identify_boundary_index_for_base_value(
                base_value=base_value,
                canonical_Z=canonical_Z
            )

            if perturbation_mode == 'deterministic':
                offsets = deterministic_offsets
            else:
                offsets = make_random_zero_sum_offsets(
                    M=M,
                    rho=rho,
                    rng=rng
                )

            for packet_rank, delta in enumerate(offsets, start=1):
                record_id += 1
                records.append(
                    {
                        'projection_id': f'x{record_id}',
                        'component': component,
                        'anchor': anchor,
                        'packet_rank': packet_rank,
                        'base_value': float(base_value),
                        'delta': float(delta),
                        'x_value': float(base_value + delta),
                        'boundary_index': int(boundary_index)
                    }
                )

    projection_df = (
        pd.DataFrame(records)
        .sort_values('x_value', kind='stable')
        .reset_index(drop=True)
    )

    x_values = projection_df['x_value'].to_numpy(dtype=float)

    if len(x_values) != 3 * k * M:
        raise RuntimeError('The size of X_rho(D) is not 3kM.')

    if np.any(np.diff(x_values) <= NUMERICAL_TOLERANCE):
        raise RuntimeError('Projected values in X_rho(D) are not distinct.')

    return projection_df


# Adaptive quantile selection
def adaptive_quantile_selection(
    data_R,
    means,
    sigmas,
    max_iterations=200000,
    tolerance=1e-12
):
    data_R = np.sort(np.asarray(data_R, dtype=float))
    means = np.asarray(means, dtype=float)
    sigmas = np.asarray(sigmas, dtype=float)
    k = len(means)

    if k < 2:
        raise ValueError('AQS requires k >= 2.')
    if len(sigmas) != k:
        raise ValueError('The numbers of means and standard deviations must match.')
    if np.any(sigmas <= 0):
        raise ValueError('Every sigma_i must be > 0.')
    if not np.all(np.diff(means) > 0):
        raise ValueError('The means mu_i must be strictly increasing.')

    Z = compute_z_values(data_R, means)

    if not (
        np.all(Z[:-1] < means)
        and np.all(means < Z[1:])
    ):
        raise ValueError('The condition z_(i-1) < mu_i < z_i is violated.')

    for m in range(1, max_iterations + 1):
        tentative_starts = np.empty(k)
        tentative_ends = np.empty(k)
        p_components = np.empty(k)

        for i in range(k):
            left_distance = abs(means[i] - Z[i])
            right_distance = abs(Z[i + 1] - means[i])

            if left_distance > right_distance:
                tentative_starts[i] = Z[i] - 1.0 / m
                tentative_ends[i] = 2.0 * means[i] - tentative_starts[i]
            else:
                tentative_ends[i] = Z[i + 1] + 1.0 / m
                tentative_starts[i] = 2.0 * means[i] - tentative_ends[i]

            radius = tentative_ends[i] - means[i]
            standardized_radius = radius / sigmas[i]
            p_components[i] = 2.0 * norm.sf(standardized_radius)

        p = float(np.min(p_components))

        if not np.isfinite(p) or p <= 0:
            raise FloatingPointError('p is zero or not finite.')

        quantile_radius = norm.isf(p / 2.0)
        starts = means - quantile_radius * sigmas
        ends = means + quantile_radius * sigmas

        left_separated = np.all(starts[1:] > means[:-1] + tolerance)
        right_separated = np.all(ends[:-1] < means[1:] - tolerance)
        consecutive_overlap = np.all(starts[1:] < ends[:-1] - tolerance)

        if left_separated and right_separated and consecutive_overlap:
            internal_Z = Z[1:-1]
            z_in_left_interval = np.all(
                (starts[:-1] < internal_Z)
                & (internal_Z < ends[:-1])
            )
            z_in_right_interval = np.all(
                (starts[1:] < internal_Z)
                & (internal_Z < ends[1:])
            )

            if not (z_in_left_interval and z_in_right_interval):
                raise RuntimeError(
                    'Consecutive intervals do not both contain z_i.'
                )

            return {
                'p': p,
                'starts': starts,
                'ends': ends,
                'Z': Z,
                'm': m,
                'p_components': p_components
            }

    raise RuntimeError(
        f'AQS did not converge after {max_iterations} iterations.'
    )


def check_boundary_packets_inside_overlaps(
    projection_df,
    starts,
    ends,
    k,
    M,
    tolerance=1e-12
):
    for j in range(1, k):
        packet_values = projection_df.loc[
            projection_df['boundary_index'] == j,
            'x_value'
        ].to_numpy(dtype=float)

        if len(packet_values) != M:
            return False

        inside_left = np.all(
            (packet_values > starts[j - 1] + tolerance)
            & (packet_values < ends[j - 1] - tolerance)
        )
        inside_right = np.all(
            (packet_values > starts[j] + tolerance)
            & (packet_values < ends[j] - tolerance)
        )

        if not (inside_left and inside_right):
            return False

    return True


def check_center_packets_exclusive(
    projection_df,
    starts,
    ends,
    k,
    M,
    tolerance=1e-12
):
    starts = np.asarray(starts, dtype=float)
    ends = np.asarray(ends, dtype=float)

    for component in range(1, k + 1):
        packet_values = projection_df.loc[
            (projection_df['component'] == component)
            & (projection_df['anchor'] == 0),
            'x_value'
        ].to_numpy(dtype=float)

        if len(packet_values) != M:
            return False

        for x_value in packet_values:
            memberships = [
                interval_index
                for interval_index, (start, end) in enumerate(
                    zip(starts, ends),
                    start=1
                )
                if (
                    x_value > start + tolerance
                    and x_value < end - tolerance
                )
            ]

            if memberships != [component]:
                return False

    return True


def check_cover_memberships_for_projection(
    x_values,
    starts,
    ends,
    tolerance=1e-12
):
    for x_value in x_values:
        memberships = [
            interval_index
            for interval_index, (start, end) in enumerate(
                zip(starts, ends),
                start=1
            )
            if (
                x_value > start + tolerance
                and x_value < end - tolerance
            )
        ]

        if len(memberships) == 0:
            return False
        if len(memberships) > 2:
            return False
        if len(memberships) == 2 and memberships[1] != memberships[0] + 1:
            return False

    return True


# Expanded-sample feasibility
def build_feasible_expanded_projection(
    canonical_result,
    M,
    initial_rho=0.10,
    rho_shrink_factor=0.50,
    max_rho_attempts=30,
    em_tolerance=1e-8,
    em_max_iterations=5000,
    aqs_max_iterations=200000,
    random_state=None
):
    if M < 1:
        raise ValueError('M must be >= 1.')
    if not 0.0 < rho_shrink_factor < 1.0:
        raise ValueError('rho_shrink_factor must lie in (0,1).')

    D = float(canonical_result['D'])
    canonical_Z = np.asarray(canonical_result['Z0'], dtype=float)
    k = len(canonical_Z) - 1
    rho = min(float(initial_rho), 0.49)
    history_rows = []

    for attempt in range(1, max_rho_attempts + 1):
        projection_df = build_expanded_projection(
            k=k,
            D=D,
            M=M,
            rho=rho,
            canonical_Z=canonical_Z
        )
        X = projection_df['x_value'].to_numpy(dtype=float)

        gmm_result = fit_gmm_with_prescribed_initialization(
            data_R=X,
            k=k,
            D=D,
            em_tolerance=em_tolerance,
            em_max_iterations=em_max_iterations,
            random_state=random_state
        )

        geometry = evaluate_gmm_geometry(
            data_R=X,
            means=gmm_result['means'],
            sigmas=gmm_result['sigmas']
        )

        aqs_success = False
        boundary_packets_valid = False
        cover_memberships_valid = False
        failure_reason = ''
        aqs_result = None

        if not gmm_result['converged']:
            failure_reason = 'Expanded GMM did not converge.'
        elif not geometry['z_order_valid']:
            failure_reason = 'Expanded Z order is invalid.'
        elif not geometry['P_sep'] > geometry['P_bd']:
            failure_reason = 'Expanded GMM does not satisfy P_sep > P_bd.'
        else:
            try:
                aqs_result = adaptive_quantile_selection(
                    data_R=X,
                    means=gmm_result['means'],
                    sigmas=gmm_result['sigmas'],
                    max_iterations=aqs_max_iterations,
                    tolerance=NUMERICAL_TOLERANCE
                )
                aqs_success = True

                boundary_packets_valid = check_boundary_packets_inside_overlaps(
                    projection_df=projection_df,
                    starts=aqs_result['starts'],
                    ends=aqs_result['ends'],
                    k=k,
                    M=M,
                    tolerance=NUMERICAL_TOLERANCE
                )

                cover_memberships_valid = check_cover_memberships_for_projection(
                    x_values=X,
                    starts=aqs_result['starts'],
                    ends=aqs_result['ends'],
                    tolerance=NUMERICAL_TOLERANCE
                )

                if not boundary_packets_valid:
                    failure_reason = (
                        'A boundary packet is not entirely inside its overlap.'
                    )
                elif not cover_memberships_valid:
                    failure_reason = (
                        'The projected dataset has invalid interval memberships.'
                    )

            except Exception as error:
                failure_reason = str(error)

        history_rows.append(
            {
                'attempt': attempt,
                'rho': rho,
                'EM_converged': gmm_result['converged'],
                'EM_iterations': gmm_result['n_iter'],
                'P_sep': geometry['P_sep'],
                'P_bd': geometry['P_bd'],
                'P_sep-P_bd': geometry['P_sep'] - geometry['P_bd'],
                'AQS_success': aqs_success,
                'boundary_packets_valid': boundary_packets_valid,
                'cover_memberships_valid': cover_memberships_valid,
                'failure_reason': failure_reason
            }
        )

        if (
            gmm_result['converged']
            and geometry['z_order_valid']
            and geometry['P_sep'] > geometry['P_bd']
            and aqs_success
            and boundary_packets_valid
            and cover_memberships_valid
        ):
            return {
                'projection_df': projection_df,
                'X': X,
                'rho': rho,
                'rho_attempt': attempt,
                'weights': gmm_result['weights'],
                'means': gmm_result['means'],
                'variances': gmm_result['variances'],
                'sigmas': gmm_result['sigmas'],
                'EM_iterations': gmm_result['n_iter'],
                'Z': geometry['Z'],
                'P_sep': geometry['P_sep'],
                'P_bd': geometry['P_bd'],
                'p': aqs_result['p'],
                'starts': aqs_result['starts'],
                'ends': aqs_result['ends'],
                'AQS_iterations': aqs_result['m'],
                'history': pd.DataFrame(history_rows)
            }

        rho *= rho_shrink_factor

    raise RuntimeError(
        f'No feasible rho found after {max_rho_attempts} attempts.'
    )


def evaluate_fixed_expanded_projection(
    canonical_result,
    M,
    rho,
    perturbation_seed,
    em_tolerance=1e-8,
    em_max_iterations=5000,
    aqs_max_iterations=200000
):
    D = float(canonical_result['D'])
    canonical_Z = np.asarray(canonical_result['Z0'], dtype=float)
    k = len(canonical_Z) - 1

    result = {
        'success_to_cover_stage': False,
        'failure_stage': '',
        'failure_reason': '',
        'projection_df': None,
        'X': None,
        'rho': float(rho),
        'eta': float(rho / D),
        'EM_converged': False,
        'EM_iterations': np.nan,
        'P_sep': np.nan,
        'P_bd': np.nan,
        'separation_margin': np.nan,
        'z_order_valid': False,
        'AQS_success': False,
        'AQS_iterations': np.nan,
        'p': np.nan,
        'starts': None,
        'ends': None,
        'boundary_packets_valid': False,
        'center_packets_exclusive': False,
        'cover_memberships_valid': False
    }

    try:
        projection_df = build_expanded_projection(
            k=k,
            D=D,
            M=M,
            rho=rho,
            canonical_Z=canonical_Z,
            perturbation_mode='random',
            random_state=perturbation_seed
        )
        X = projection_df['x_value'].to_numpy(dtype=float)

        result['projection_df'] = projection_df
        result['X'] = X
    except Exception as error:
        result['failure_stage'] = 'projection'
        result['failure_reason'] = str(error)
        return result

    try:
        gmm_result = fit_gmm_with_prescribed_initialization(
            data_R=X,
            k=k,
            D=D,
            em_tolerance=em_tolerance,
            em_max_iterations=em_max_iterations,
            random_state=perturbation_seed
        )

        geometry = evaluate_gmm_geometry(
            data_R=X,
            means=gmm_result['means'],
            sigmas=gmm_result['sigmas']
        )
    except Exception as error:
        result['failure_stage'] = 'expanded_gmm'
        result['failure_reason'] = str(error)
        return result

    result.update(
        {
            'weights': gmm_result['weights'],
            'means': gmm_result['means'],
            'variances': gmm_result['variances'],
            'sigmas': gmm_result['sigmas'],
            'EM_converged': gmm_result['converged'],
            'EM_iterations': gmm_result['n_iter'],
            'P_sep': geometry['P_sep'],
            'P_bd': geometry['P_bd'],
            'separation_margin': geometry['P_sep'] - geometry['P_bd'],
            'z_order_valid': geometry['z_order_valid']
        }
    )

    if not gmm_result['converged']:
        result['failure_stage'] = 'expanded_gmm'
        result['failure_reason'] = 'Expanded GMM did not converge.'
        return result

    if not geometry['z_order_valid']:
        result['failure_stage'] = 'z_order'
        result['failure_reason'] = 'Expanded Z order is invalid.'
        return result

    if not geometry['P_sep'] > geometry['P_bd']:
        result['failure_stage'] = 'separation'
        result['failure_reason'] = 'Expanded GMM does not satisfy P_sep > P_bd.'
        return result

    try:
        aqs_result = adaptive_quantile_selection(
            data_R=X,
            means=gmm_result['means'],
            sigmas=gmm_result['sigmas'],
            max_iterations=aqs_max_iterations,
            tolerance=NUMERICAL_TOLERANCE
        )
    except Exception as error:
        result['failure_stage'] = 'AQS'
        result['failure_reason'] = str(error)
        return result

    result['AQS_success'] = True
    result['AQS_iterations'] = aqs_result['m']
    result['p'] = aqs_result['p']
    result['starts'] = aqs_result['starts']
    result['ends'] = aqs_result['ends']

    boundary_packets_valid = check_boundary_packets_inside_overlaps(
        projection_df=projection_df,
        starts=aqs_result['starts'],
        ends=aqs_result['ends'],
        k=k,
        M=M,
        tolerance=NUMERICAL_TOLERANCE
    )
    center_packets_exclusive = check_center_packets_exclusive(
        projection_df=projection_df,
        starts=aqs_result['starts'],
        ends=aqs_result['ends'],
        k=k,
        M=M,
        tolerance=NUMERICAL_TOLERANCE
    )
    cover_memberships_valid = check_cover_memberships_for_projection(
        x_values=X,
        starts=aqs_result['starts'],
        ends=aqs_result['ends'],
        tolerance=NUMERICAL_TOLERANCE
    )

    result['boundary_packets_valid'] = boundary_packets_valid
    result['center_packets_exclusive'] = center_packets_exclusive
    result['cover_memberships_valid'] = cover_memberships_valid
    result['success_to_cover_stage'] = bool(cover_memberships_valid)

    if not cover_memberships_valid:
        result['failure_stage'] = 'cover_membership'
        result['failure_reason'] = (
            'The projected dataset has invalid interval memberships.'
        )
    elif not boundary_packets_valid:
        result['failure_stage'] = 'boundary_packet_containment'
        result['failure_reason'] = (
            'A boundary packet is not entirely inside its overlap.'
        )
    elif not center_packets_exclusive:
        result['failure_stage'] = 'center_packet_exclusivity'
        result['failure_reason'] = (
            'A center packet is no longer entirely inside its exclusive core.'
        )

    return result


# Rank-based lens
def compute_standardized_mean_scores(coordinates):
    coordinates = np.asarray(coordinates, dtype=float)

    if coordinates.ndim != 2:
        raise ValueError('coordinates must be a two-dimensional array.')

    feature_means = np.mean(coordinates, axis=0)
    feature_stds = np.std(coordinates, axis=0, ddof=0)
    safe_feature_stds = np.where(
        feature_stds > NUMERICAL_TOLERANCE,
        feature_stds,
        1.0
    )

    standardized_coordinates = (
        coordinates - feature_means
    ) / safe_feature_stds
    g_scores = np.mean(standardized_coordinates, axis=1)

    return g_scores, feature_means, safe_feature_stds


def assign_rank_based_filter(coordinates, projection_df):
    coordinates = np.asarray(coordinates, dtype=float)
    n_points = len(coordinates)

    if len(projection_df) != n_points:
        raise ValueError('The number of projected values must equal the number of points in Y.')

    g_scores, feature_means, feature_stds = (
        compute_standardized_mean_scores(coordinates)
    )

    point_order = np.argsort(g_scores, kind='stable')
    sorted_projection = (
        projection_df
        .sort_values('x_value', kind='stable')
        .reset_index(drop=True)
    )

    projection_records = sorted_projection.to_dict(orient='records')
    assigned_projection_rows = [None] * n_points
    filter_ranks = np.empty(n_points, dtype=int)

    for rank, (point_index, projection_row) in enumerate(
        zip(point_order, projection_records),
        start=1
    ):
        point_index = int(point_index)
        assigned_projection_rows[point_index] = projection_row.copy()
        filter_ranks[point_index] = rank

    return {
        'g_scores': g_scores,
        'assigned_projection_rows': assigned_projection_rows,
        'filter_ranks': filter_ranks,
        'feature_means': feature_means,
        'feature_stds': feature_stds
    }


def build_Y_dataframe(coordinates, projection_df, point_prefix='y'):
    coordinates = np.asarray(coordinates, dtype=float)
    rank_filter_result = assign_rank_based_filter(
        coordinates=coordinates,
        projection_df=projection_df
    )

    rows = []

    for point_index in range(len(coordinates)):
        projection_row = rank_filter_result[
            'assigned_projection_rows'
        ][point_index]

        rows.append(
            {
                'point': f'{point_prefix}{point_index + 1}',
                'coordinates': coordinates[point_index].astype(float).tolist(),
                'g_score': float(rank_filter_result['g_scores'][point_index]),
                'filter_rank': int(
                    rank_filter_result['filter_ranks'][point_index]
                ),
                'f_value': float(projection_row['x_value']),
                'projection_id': projection_row['projection_id'],
                'component': int(projection_row['component']),
                'anchor': int(projection_row['anchor']),
                'packet_rank': int(projection_row['packet_rank']),
                'base_value': float(projection_row['base_value']),
                'delta': float(projection_row['delta']),
                'boundary_index': int(projection_row['boundary_index']),
                'filter_method': 'rank-based f = h(r(y))'
            }
        )

    Y_df = pd.DataFrame(rows)
    Y_df.attrs['filter_feature_means'] = (
        rank_filter_result['feature_means'].tolist()
    )
    Y_df.attrs['filter_feature_stds'] = (
        rank_filter_result['feature_stds'].tolist()
    )
    Y_df.attrs['filter_definition'] = (
        'g(y) = mean of standardized coordinates; '
        'r(y) = unique rank of (g(y), observation index); '
        'h maps ranks bijectively to sorted values of X_rho(D)'
    )

    if Y_df['f_value'].nunique() != len(Y_df):
        raise RuntimeError(
            'The filter f does not map Y bijectively onto distinct projected values.'
        )

    return Y_df


def generate_synthetic_dataset_Y(n_Y, dim, projection_df, seed=None):
    if n_Y < 1:
        raise ValueError('The number of points in Y must be greater than 0.')
    if dim < 1:
        raise ValueError('The dimension must be >= 1.')
    if len(projection_df) != n_Y:
        raise ValueError('|X_rho(D)| must equal |Y|.')

    rng_numpy = np.random.default_rng(seed)
    coordinates = rng_numpy.normal(
        loc=0.0,
        scale=1.0,
        size=(n_Y, dim)
    )

    return build_Y_dataframe(
        coordinates=coordinates,
        projection_df=projection_df,
        point_prefix='y'
    )


def generate_iris_dataset_Y(projection_df):
    iris = load_iris()
    coordinates = np.asarray(iris.data, dtype=float)

    if len(projection_df) != len(coordinates):
        raise ValueError(
            'Iris has 150 observations, so |X_rho(D)| must equal 150.'
        )

    return build_Y_dataframe(
        coordinates=coordinates,
        projection_df=projection_df,
        point_prefix='iris_'
    )


# Pullback partition and nerve
def filter_function_f(Y_df):
    required_columns = {
        'f_value',
        'g_score',
        'filter_rank',
        'boundary_index'
    }

    missing_columns = required_columns.difference(Y_df.columns)
    if missing_columns:
        raise ValueError(
            'Y_df is missing columns: ' + ', '.join(sorted(missing_columns))
        )

    lens = Y_df['f_value'].astype(float).to_numpy()

    if not np.all(np.isfinite(lens)):
        raise RuntimeError('f(y) contains NaN or inf.')
    if len(np.unique(lens)) != len(lens):
        raise RuntimeError('The values f(y) must be distinct.')

    ranks = Y_df['filter_rank'].astype(int).to_numpy()
    expected_ranks = np.arange(1, len(Y_df) + 1)

    if not np.array_equal(np.sort(ranks), expected_ranks):
        raise RuntimeError('filter_rank is not a permutation of 1,...,|Y|.')

    rank_order = np.argsort(ranks, kind='stable')
    ordered_filter_values = lens[rank_order]

    if np.any(np.diff(ordered_filter_values) <= NUMERICAL_TOLERANCE):
        raise RuntimeError('h does not preserve the strict order.')

    return lens


def build_quantile_cover_from_p(p, means, sigmas):
    means = np.asarray(means, dtype=float)
    sigmas = np.asarray(sigmas, dtype=float)

    if len(means) != len(sigmas):
        raise ValueError('The numbers of means and standard deviations must match.')
    if np.any(sigmas <= 0):
        raise ValueError('Every sigma_i must be > 0.')
    if not 0.0 < p < 1.0:
        raise ValueError('p must lie in (0,1).')

    quantile_radius = norm.isf(p / 2.0)
    starts = means - quantile_radius * sigmas
    ends = means + quantile_radius * sigmas
    return starts, ends


def orient_edge_by_levels(edge, levels):
    u, v = edge
    level_u = levels[u]
    level_v = levels[v]

    if abs(level_u - level_v) != 1:
        raise ValueError(
            f'Edge {edge} does not join consecutive levels.'
        )

    if level_u < level_v:
        return u, v
    return v, u


def compute_interval_memberships(lens, starts, ends, tolerance=1e-12):
    memberships_by_index = []

    for f_value in lens:
        memberships = [
            interval_index
            for interval_index, (start, end) in enumerate(
                zip(starts, ends),
                start=1
            )
            if (
                f_value > start + tolerance
                and f_value < end - tolerance
            )
        ]

        if len(memberships) == 0:
            raise RuntimeError(
                'A projected point belongs to no interval.'
            )
        if len(memberships) > 2:
            raise RuntimeError(
                'A projected point belongs to more than two intervals.'
            )
        if len(memberships) == 2 and memberships[1] != memberships[0] + 1:
            raise RuntimeError(
                'A projected point belongs to two non-consecutive intervals.'
            )

        memberships_by_index.append(memberships)

    return memberships_by_index


def target_aware_pullback_partition(
    Y_df,
    lens,
    starts,
    ends,
    vertices,
    edges,
    levels,
    tolerance=1e-12,
    edge_candidate_mode='boundary_packet'
):
    lens = np.asarray(lens, dtype=float)
    starts = np.asarray(starts, dtype=float)
    ends = np.asarray(ends, dtype=float)
    k = len(starts)

    if edge_candidate_mode not in {'boundary_packet', 'all_overlap'}:
        raise ValueError(
            "edge_candidate_mode must be 'boundary_packet' or 'all_overlap'."
        )

    if max(levels.values()) != k:
        raise ValueError('The number of intervals must equal the number of BFS levels.')

    memberships_by_index = compute_interval_memberships(
        lens=lens,
        starts=starts,
        ends=ends,
        tolerance=tolerance
    )

    level_vertices = defaultdict(list)
    for vertex in vertices:
        level_vertices[levels[vertex]].append(vertex)

    for level in level_vertices:
        level_vertices[level] = sorted(
            level_vertices[level],
            key=vertex_sort_key
        )

    edges_between_levels = count_edges_between_levels(edges, levels)
    oriented_edges_between_levels = defaultdict(list)

    for level in range(1, k):
        for edge in edges_between_levels[level]:
            oriented_edges_between_levels[level].append(
                orient_edge_by_levels(edge, levels)
            )

    cluster_points = {}
    node_to_original_vertex = {}
    original_vertex_to_node = {}

    for level in range(1, k + 1):
        for vertex in level_vertices[level]:
            cluster_id = f'I{level}_cluster_{vertex}'
            cluster_points[cluster_id] = set()
            node_to_original_vertex[cluster_id] = vertex
            original_vertex_to_node[vertex] = cluster_id

    witness_edge_by_point = {}
    witness_rows = []

    for level in range(1, k):
        target_edges = oriented_edges_between_levels[level]

        if edge_candidate_mode == 'boundary_packet':
            candidate_points = [
                point_index
                for point_index, memberships in enumerate(memberships_by_index)
                if (
                    int(Y_df.iloc[point_index]['boundary_index']) == level
                    and memberships == [level, level + 1]
                )
            ]
        else:
            candidate_points = [
                point_index
                for point_index, memberships in enumerate(memberships_by_index)
                if memberships == [level, level + 1]
            ]

        candidate_points = sorted(
            candidate_points,
            key=lambda point_index: float(lens[point_index])
        )

        if len(candidate_points) < len(target_edges):
            raise RuntimeError(
                f'Overlap of I_{level} and I_{level + 1} has only '
                f'{len(candidate_points)} candidate points, '
                f'but {len(target_edges)} edge witnesses are required.'
            )

        for edge, point_index in zip(target_edges, candidate_points):
            witness_edge_by_point[point_index] = edge
            witness_rows.append(
                {
                    'level_pair': f'{level}-{level + 1}',
                    'point_index': point_index,
                    'point': Y_df.iloc[point_index]['point'],
                    'f_value': float(lens[point_index]),
                    'edge': str(tuple(sorted(edge)))
                }
            )

    single_interval_counter = defaultdict(int)
    fallback_edge_counter = defaultdict(int)
    assignment_rows = []
    membership_rows = []

    for point_index, (_, row) in enumerate(Y_df.iterrows()):
        memberships = memberships_by_index[point_index]
        f_value = float(lens[point_index])
        point_name = str(row['point'])

        membership_rows.append(
            {
                'point_index': point_index,
                'point': point_name,
                'f_value': f_value,
                'interval_memberships': memberships,
                'num_interval_memberships': len(memberships),
                'boundary_index': int(row['boundary_index'])
            }
        )

        if len(memberships) == 1:
            level = memberships[0]
            candidate_vertices = level_vertices[level]
            counter = single_interval_counter[level]
            chosen_vertex = candidate_vertices[counter % len(candidate_vertices)]
            single_interval_counter[level] += 1

            cluster_id = original_vertex_to_node[chosen_vertex]
            cluster_points[cluster_id].add(point_index)

            assignment_rows.append(
                {
                    'point_index': point_index,
                    'point': point_name,
                    'f_value': f_value,
                    'interval': f'I_{level}',
                    'level': level,
                    'cluster_id': cluster_id,
                    'original_vertex': chosen_vertex,
                    'assignment_reason': 'single interval',
                    'edge_used': ''
                }
            )

        else:
            left_level, right_level = memberships

            if point_index in witness_edge_by_point:
                chosen_edge = witness_edge_by_point[point_index]
                assignment_reason = 'target edge witness'
            else:
                candidate_edges = oriented_edges_between_levels[left_level]

                if not candidate_edges:
                    raise RuntimeError(
                        f'No target edge between level '
                        f'{left_level} and {right_level}.'
                    )

                counter = fallback_edge_counter[left_level]
                chosen_edge = candidate_edges[counter % len(candidate_edges)]
                fallback_edge_counter[left_level] += 1
                assignment_reason = (
                    'extra overlap point assigned to existing target edge'
                )

            lower_vertex, upper_vertex = chosen_edge
            lower_cluster_id = original_vertex_to_node[lower_vertex]
            upper_cluster_id = original_vertex_to_node[upper_vertex]

            cluster_points[lower_cluster_id].add(point_index)
            cluster_points[upper_cluster_id].add(point_index)

            edge_text = str(tuple(sorted((lower_vertex, upper_vertex))))

            assignment_rows.append(
                {
                    'point_index': point_index,
                    'point': point_name,
                    'f_value': f_value,
                    'interval': f'I_{left_level}',
                    'level': left_level,
                    'cluster_id': lower_cluster_id,
                    'original_vertex': lower_vertex,
                    'assignment_reason': assignment_reason,
                    'edge_used': edge_text
                }
            )

            assignment_rows.append(
                {
                    'point_index': point_index,
                    'point': point_name,
                    'f_value': f_value,
                    'interval': f'I_{right_level}',
                    'level': right_level,
                    'cluster_id': upper_cluster_id,
                    'original_vertex': upper_vertex,
                    'assignment_reason': assignment_reason,
                    'edge_used': edge_text
                }
            )

    empty_clusters = [
        cluster_id
        for cluster_id, members in cluster_points.items()
        if len(members) == 0
    ]

    if empty_clusters:
        raise RuntimeError(
            'Empty clusters: ' + ', '.join(empty_clusters)
        )

    assignment_df = pd.DataFrame(assignment_rows)
    membership_df = pd.DataFrame(membership_rows)
    witness_df = pd.DataFrame(witness_rows)

    for interval_index in range(1, k + 1):
        expected_points = set(
            membership_df.loc[
                membership_df['interval_memberships'].apply(
                    lambda memberships: interval_index in memberships
                ),
                'point_index'
            ].astype(int)
        )

        actual_rows = assignment_df[
            assignment_df['level'] == interval_index
        ]
        actual_points = set(actual_rows['point_index'].astype(int))

        if expected_points != actual_points:
            raise RuntimeError(
                f'The partition of I_{interval_index} does not cover its pullback set.'
            )

        if actual_rows['point_index'].duplicated().any():
            raise RuntimeError(
                f'A point is assigned to several clusters in I_{interval_index}.'
            )

    return {
        'clusters': cluster_points,
        'node_to_original_vertex': node_to_original_vertex,
        'original_vertex_to_node': original_vertex_to_node,
        'assignments': assignment_df,
        'memberships': membership_df,
        'edge_witnesses': witness_df
    }


def compute_nerve_from_clusters(cluster_points):
    cluster_ids = sorted(cluster_points)
    links = {cluster_id: [] for cluster_id in cluster_ids}
    edges = []
    shared_points = {}

    for left_index in range(len(cluster_ids)):
        for right_index in range(left_index + 1, len(cluster_ids)):
            left_cluster = cluster_ids[left_index]
            right_cluster = cluster_ids[right_index]

            intersection = (
                set(cluster_points[left_cluster])
                & set(cluster_points[right_cluster])
            )

            if intersection:
                edge = (left_cluster, right_cluster)
                edges.append(edge)
                links[left_cluster].append(right_cluster)
                links[right_cluster].append(left_cluster)
                shared_points[edge] = sorted(intersection)

    graph_nx = nx.Graph()
    graph_nx.add_nodes_from(cluster_ids)
    graph_nx.add_edges_from(edges)

    return {
        'links': links,
        'edges': edges,
        'simplices': [list(edge) for edge in edges],
        'shared_points': shared_points,
        'graph_nx': graph_nx
    }


def run_dmapper(
    Y_df,
    p,
    means,
    sigmas,
    vertices,
    edges,
    levels,
    edge_candidate_mode='boundary_packet'
):
    lens = filter_function_f(Y_df)
    starts, ends = build_quantile_cover_from_p(
        p=p,
        means=means,
        sigmas=sigmas
    )

    partition_result = target_aware_pullback_partition(
        Y_df=Y_df,
        lens=lens,
        starts=starts,
        ends=ends,
        vertices=vertices,
        edges=edges,
        levels=levels,
        tolerance=NUMERICAL_TOLERANCE,
        edge_candidate_mode=edge_candidate_mode
    )

    nerve_result = compute_nerve_from_clusters(
        partition_result['clusters']
    )

    return {
        'nodes': {
            cluster_id: sorted(member_indices)
            for cluster_id, member_indices
            in partition_result['clusters'].items()
        },
        'links': nerve_result['links'],
        'simplices': nerve_result['simplices'],
        'edges': nerve_result['edges'],
        'shared_points': nerve_result['shared_points'],
        'graph_nx': nerve_result['graph_nx'],
        'lens': lens,
        'starts': starts,
        'ends': ends,
        'p': p,
        'node_to_original_vertex': partition_result['node_to_original_vertex'],
        'original_vertex_to_node': partition_result['original_vertex_to_node'],
        'assignments': partition_result['assignments'],
        'memberships': partition_result['memberships'],
        'edge_witnesses': partition_result['edge_witnesses']
    }


# Graph comparison
def compare_graphs(dmapper_result, vertices, edges):
    original_graph = nx.Graph()
    original_graph.add_nodes_from(vertices)
    original_graph.add_edges_from(edges)

    mapped_graph = nx.relabel_nodes(
        dmapper_result['graph_nx'],
        dmapper_result['node_to_original_vertex'],
        copy=True
    )

    original_edge_set = {
        frozenset((u, v))
        for u, v in edges
    }
    mapped_edge_set = {
        frozenset((u, v))
        for u, v in mapped_graph.edges()
    }

    exact_node_match = set(mapped_graph.nodes()) == set(vertices)
    exact_edge_match = mapped_edge_set == original_edge_set
    realization_success = exact_node_match and exact_edge_match


    isomorphic = realization_success

    mapped_node_set = set(mapped_graph.nodes())
    target_node_set = set(vertices)

    missing_vertex_count = len(target_node_set - mapped_node_set)
    extra_vertex_count = len(mapped_node_set - target_node_set)
    missing_edge_count = len(original_edge_set - mapped_edge_set)
    extra_edge_count = len(mapped_edge_set - original_edge_set)

    edge_mismatch_count = missing_edge_count + extra_edge_count

    return {
        'original_graph': original_graph,
        'mapped_graph': mapped_graph,
        'exact_node_match': exact_node_match,
        'exact_edge_match': exact_edge_match,
        'realization_success': realization_success,
        'isomorphic': isomorphic,
        'missing_vertex_count': missing_vertex_count,
        'extra_vertex_count': extra_vertex_count,
        'missing_edge_count': missing_edge_count,
        'extra_edge_count': extra_edge_count,
        'edge_mismatch_count': edge_mismatch_count
    }


# Visualization and tabulation
def create_layered_positions(vertices, levels):
    level_groups = defaultdict(list)

    for vertex in vertices:
        level_groups[levels[vertex]].append(vertex)

    positions = {}

    for level in sorted(level_groups):
        nodes = sorted(level_groups[level], key=vertex_sort_key)
        count = len(nodes)

        for index, vertex in enumerate(nodes):
            y_coordinate = (count - 1) / 2.0 - index
            positions[vertex] = (level, y_coordinate)

    return positions, level_groups


def get_graph_drawing_parameters(n_vertices):
    if n_vertices <= 30:
        return 650, FIGURE_FONT_SIZE
    if n_vertices <= 40:
        return 550, FIGURE_FONT_SIZE
    if n_vertices <= 50:
        return 480, FIGURE_FONT_SIZE
    return 400, FIGURE_FONT_SIZE


def plot_graph_comparison(dmapper_result, vertices, edges, levels, output_path=None):
    comparison = compare_graphs(
        dmapper_result=dmapper_result,
        vertices=vertices,
        edges=edges
    )

    original_graph = comparison['original_graph']
    mapped_graph = comparison['mapped_graph']
    positions, level_groups = create_layered_positions(vertices, levels)
    node_size, font_size = get_graph_drawing_parameters(len(vertices))

    y_values = [y for _, y in positions.values()]
    min_y = min(y_values)
    max_y = max(y_values)
    level_label_y = min_y - 1.0

    figure, axes = plt.subplots(nrows=1, ncols=2, figsize=(18, 7))
    axis_left = axes[0]
    axis_right = axes[1]

    nx.draw_networkx(
        original_graph,
        pos=positions,
        ax=axis_left,
        node_size=node_size,
        font_size=font_size,
        font_color='white',
        font_weight='bold',
        width=1.5
    )

    for level in sorted(level_groups):
        axis_left.text(
            level,
            level_label_y,
            f'L{level}',
            ha='center',
            va='top',
            fontweight='bold',
            fontsize=FIGURE_FONT_SIZE
        )

    axis_left.set_ylim(level_label_y - 0.5, max_y + 0.6)
    axis_left.axis('off')

    nx.draw_networkx(
        mapped_graph,
        pos=positions,
        ax=axis_right,
        node_size=node_size,
        font_size=font_size,
        font_color='white',
        font_weight='bold',
        width=1.5
    )

    axis_right.set_ylim(level_label_y - 0.5, max_y + 0.6)
    axis_right.axis('off')

    plt.subplots_adjust(
        left=0.02,
        right=0.98,
        top=0.98,
        bottom=0.08,
        wspace=0.05
    )

    if output_path is not None:
        figure.savefig(output_path, dpi=300, bbox_inches="tight")
    show_plot_nonblocking(figure)


def show_dataframe(title, dataframe):
    print(f'\n===== {title} =====')

    print(dataframe.to_string(index=False))


def format_table_value(value):
    if pd.isna(value):
        return ''

    if isinstance(value, (int, np.integer)):
        return f'{int(value)}'

    if isinstance(value, (float, np.floating)):
        if abs(value) >= 100:
            return f'{value:.2f}'
        if abs(value - round(value)) < 1e-12:
            return f'{value:.0f}'
        if abs(value) >= 1:
            return f'{value:.4f}'
        return (
            f'{value:.4e}'
            if abs(value) < 1e-3 and value != 0
            else f'{value:.4f}'
        )

    return str(value)


def save_dataframe_as_white_image(
    dataframe,
    output_path,
    title='',
    dpi=220
):
    df = dataframe.copy()

    cell_text = [
        [format_table_value(value) for value in row]
        for row in df.to_numpy()
    ]

    n_rows, n_cols = df.shape

    figure_width = max(14, 1.6 * n_cols)
    figure_height = max(4.5, 0.55 * (n_rows + 2))

    fig, ax = plt.subplots(
        figsize=(figure_width, figure_height),
        facecolor='white'
    )
    ax.set_facecolor('white')
    ax.axis('off')

    if title:
        ax.set_title(
            title,
            fontsize=FIGURE_FONT_SIZE,
            fontweight='bold',
            pad=18
        )

    table = ax.table(
        cellText=cell_text,
        colLabels=list(df.columns),
        cellLoc='center',
        loc='center'
    )

    table.auto_set_font_size(False)
    table.set_fontsize(FIGURE_FONT_SIZE)
    table.scale(1.0, 1.5)

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor('black')
        cell.set_linewidth(0.8)
        cell.set_facecolor('white')

        if row == 0:
            cell.set_text_props(weight='bold')
            cell.set_linewidth(1.0)


    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=dpi,
        bbox_inches='tight',
        facecolor='white'
    )
    show_plot_nonblocking(fig)


# Reference experiment
def run_single_synthetic_experiment(
    n_vertices,
    run_id,
    seed,
    plot_result=False
):
    run_start_time = time.perf_counter()

    vertices, edges, levels, root = generate_graph_for_vertex_size(
        n_vertices=n_vertices,
        seed=seed,
        min_levels=MIN_LEVELS,
        max_levels=MAX_LEVELS,
        extra_edge_probability=EXTRA_EDGE_PROBABILITY
    )

    graph_stats = compute_level_statistics(
        vertices=vertices,
        edges=edges,
        levels=levels
    )
    k = graph_stats['k']
    number_of_edges = len(edges)
    n_j = graph_stats['n_j']
    n_max = graph_stats['n_max']
    ell_max = graph_stats['ell_max']
    m_star = graph_stats['m_star']

    M = m_star
    n_Y = 3 * k * M

    graph_density = (
        2.0 * number_of_edges
        / (n_vertices * (n_vertices - 1))
    )

    t0 = time.perf_counter()
    canonical_result = run_canonical_search(
        k=k,
        D0=D0,
        delta_D=DELTA_D,
        max_outer_iterations=MAX_OUTER_ITERATIONS,
        em_tolerance=EM_TOLERANCE,
        em_max_iterations=EM_MAX_ITERATIONS,
        random_state=seed
    )
    canonical_search_runtime = time.perf_counter() - t0

    t0 = time.perf_counter()
    expanded_result = build_feasible_expanded_projection(
        canonical_result=canonical_result,
        M=M,
        initial_rho=INITIAL_RHO,
        rho_shrink_factor=RHO_SHRINK_FACTOR,
        max_rho_attempts=MAX_RHO_ATTEMPTS,
        em_tolerance=EM_TOLERANCE,
        em_max_iterations=EM_MAX_ITERATIONS,
        aqs_max_iterations=AQS_MAX_ITERATIONS,
        random_state=seed
    )
    expanded_projection_runtime = time.perf_counter() - t0

    Y_df = generate_synthetic_dataset_Y(
        n_Y=n_Y,
        dim=DIM,
        projection_df=expanded_result['projection_df'],
        seed=seed
    )

    t0 = time.perf_counter()
    dmapper_result = run_dmapper(
        Y_df=Y_df,
        p=expanded_result['p'],
        means=expanded_result['means'],
        sigmas=expanded_result['sigmas'],
        vertices=vertices,
        edges=edges,
        levels=levels
    )
    dmapper_runtime = time.perf_counter() - t0

    comparison = compare_graphs(
        dmapper_result=dmapper_result,
        vertices=vertices,
        edges=edges
    )

    total_runtime = time.perf_counter() - run_start_time
    capacity = compute_cover_capacity_statistics(
        Y_df, expanded_result['starts'], expanded_result['ends'], vertices, edges, levels
    )

    if plot_result:
        plot_graph_comparison(
            dmapper_result=dmapper_result,
            vertices=vertices,
            edges=edges,
            levels=levels,
            output_path=f"reference_graph_{n_vertices}_{run_id}.png"
        )

    return {
        '|V|': n_vertices,
        'run': run_id,
        'seed': seed,
        'd': DIM,
        'k': k,
        '|E|': number_of_edges,
        'n_max': n_max,
        'ell_max': ell_max,
        'm_star': m_star,
        'M': M,
        '|Y|': n_Y,
        'graph_density': graph_density,
        'edge_capacity_deficit': capacity['edge_capacity_deficit'],
        'exclusive_capacity_deficit': capacity['exclusive_capacity_deficit'],
        'minimum_overlap_count': capacity['minimum_overlap_count'],
        'minimum_exclusive_count': capacity['minimum_exclusive_count'],
        'capacity_conditions_met': not (capacity['edge_capacity_deficit'] or capacity['exclusive_capacity_deficit']),
        'D_final': canonical_result['D'],
        'CanonicalSearch_iterations': canonical_result['outer_iteration'],
        'Canonical_P_sep': canonical_result['P_sep'],
        'Canonical_P_bd': canonical_result['P_bd'],
        'rho': expanded_result['rho'],
        'rho_attempt': expanded_result['rho_attempt'],
        'Expanded_GMM_iterations': expanded_result['EM_iterations'],
        'Expanded_P_sep': expanded_result['P_sep'],
        'Expanded_P_bd': expanded_result['P_bd'],
        'Expanded_margin': (
            expanded_result['P_sep'] - expanded_result['P_bd']
        ),
        'AQS_p': expanded_result['p'],
        'AQS_iterations': expanded_result['AQS_iterations'],
        'exact_node_match': comparison['exact_node_match'],
        'exact_edge_match': comparison['exact_edge_match'],
        'realization_success': comparison['realization_success'],
        'isomorphic': comparison['isomorphic'],
        'missing_vertex_count': comparison['missing_vertex_count'],
        'extra_vertex_count': comparison['extra_vertex_count'],
        'missing_edge_count': comparison['missing_edge_count'],
        'extra_edge_count': comparison['extra_edge_count'],
        'edge_mismatch_count': comparison['edge_mismatch_count'],
        'CanonicalSearch_runtime_seconds': canonical_search_runtime,
        'Expanded_projection_runtime_seconds': expanded_projection_runtime,
        'DMapper_runtime_seconds': dmapper_runtime,
        'runtime_seconds': total_runtime,
        'error': ''
    }


def generate_iris_admissible_target(
    seed=314159,
    n_vertices=10,
    required_levels=5,
    max_trials=10000
):
    if 150 % (3 * required_levels) != 0:
        raise ValueError(
            'required_levels does not satisfy 150 = 3kM with integer M.'
        )

    M = 150 // (3 * required_levels)

    for trial in range(max_trials):
        current_seed = seed + trial

        vertices, edges, levels, root = generate_graph_for_vertex_size(
            n_vertices=n_vertices,
            seed=current_seed,
            min_levels=required_levels,
            max_levels=required_levels,
            extra_edge_probability=EXTRA_EDGE_PROBABILITY
        )

        n_j, n_max, _ = compute_edge_counts(edges, levels)

        if n_max <= M:
            return {
                'vertices': vertices,
                'edges': edges,
                'levels': levels,
                'root': root,
                'n_j': n_j,
                'n_max': n_max,
                'M': M,
                'seed': current_seed
            }

    raise RuntimeError(
        'No target graph satisfying the Iris conditions was found.'
    )


def run_iris_feasibility_experiment(plot_result=True):
    iris_start_time = time.perf_counter()

    target = generate_iris_admissible_target(
        seed=IRIS_SEED,
        n_vertices=IRIS_TARGET_VERTICES,
        required_levels=IRIS_REQUIRED_LEVELS
    )

    vertices = target['vertices']
    edges = target['edges']
    levels = target['levels']
    M = target['M']
    k = max(levels.values())
    graph_stats = compute_level_statistics(
        vertices=vertices,
        edges=edges,
        levels=levels
    )

    canonical_result = run_canonical_search(
        k=k,
        D0=D0,
        delta_D=DELTA_D,
        max_outer_iterations=MAX_OUTER_ITERATIONS,
        em_tolerance=EM_TOLERANCE,
        em_max_iterations=EM_MAX_ITERATIONS,
        random_state=target['seed']
    )

    expanded_result = build_feasible_expanded_projection(
        canonical_result=canonical_result,
        M=M,
        initial_rho=INITIAL_RHO,
        rho_shrink_factor=RHO_SHRINK_FACTOR,
        max_rho_attempts=MAX_RHO_ATTEMPTS,
        em_tolerance=EM_TOLERANCE,
        em_max_iterations=EM_MAX_ITERATIONS,
        aqs_max_iterations=AQS_MAX_ITERATIONS,
        random_state=target['seed']
    )

    if len(expanded_result['projection_df']) != 150:
        raise RuntimeError('Iris requires |X| = |Y| = 150.')

    Y_df = generate_iris_dataset_Y(
        projection_df=expanded_result['projection_df']
    )

    dmapper_result = run_dmapper(
        Y_df=Y_df,
        p=expanded_result['p'],
        means=expanded_result['means'],
        sigmas=expanded_result['sigmas'],
        vertices=vertices,
        edges=edges,
        levels=levels
    )

    comparison = compare_graphs(
        dmapper_result=dmapper_result,
        vertices=vertices,
        edges=edges
    )

    iris_runtime = time.perf_counter() - iris_start_time
    capacity = compute_cover_capacity_statistics(Y_df, expanded_result['starts'], expanded_result['ends'], vertices, edges, levels)

    iris_summary = pd.DataFrame(
        [
            {
                '|V|': len(vertices),
                '|E|': len(edges),
                'k': k,
                'n_max': target['n_max'],
                'ell_max': graph_stats['ell_max'],
                'm_star': graph_stats['m_star'],
                'M': M,
                '|Y|': 150,
                'D_final': canonical_result['D'],
                'CanonicalSearch_iterations': canonical_result['outer_iteration'],
                'rho': expanded_result['rho'],
                'Expanded_P_sep': expanded_result['P_sep'],
                'Expanded_P_bd': expanded_result['P_bd'],
                'Expanded_margin': (
                    expanded_result['P_sep'] - expanded_result['P_bd']
                ),
                'AQS_p': expanded_result['p'],
                'AQS_iterations': expanded_result['AQS_iterations'],
                'runtime_seconds': iris_runtime,
                'realization_success': comparison['realization_success'],
                'isomorphic': comparison['isomorphic'],
                'edge_mismatch_count': comparison['edge_mismatch_count'],
                'target_seed': target['seed'],
                'edge_capacity_deficit': capacity['edge_capacity_deficit'],
                'exclusive_capacity_deficit': capacity['exclusive_capacity_deficit']
            }
        ]
    )

    if plot_result:
        plot_graph_comparison(
            dmapper_result=dmapper_result,
            vertices=vertices,
            edges=edges,
            levels=levels,
            output_path='iris_realization.png'
        )

    iris_summary.to_csv(
        'iris_feasibility_summary.csv',
        index=False
    )

    return {
        'summary': iris_summary,
        'Y_df': Y_df,
        'projection_df': expanded_result['projection_df'],
        'dmapper_result': dmapper_result,
        'target': target
    }


def run_reference_suite():
    print('=' * 90)
    print('SYSTEMATIC RANDOM GRAPH EXPERIMENT')
    print('=' * 90)
    print(f'Graph sizes |V| = {GRAPH_SIZES}')
    print(f'Runs per size = {RUNS_PER_SIZE}')
    print(f'Dimension d = {DIM}')
    print(f'Extra edge probability = {EXTRA_EDGE_PROBABILITY}')
    print(f'Initial rho = {INITIAL_RHO}')
    print(f'Base seed = {BASE_SEED}')

    all_results = []
    total_runs = len(GRAPH_SIZES) * RUNS_PER_SIZE
    completed_runs = 0
    global_start_time = time.perf_counter()

    for n_vertices in GRAPH_SIZES:
        refresh_plot_windows()
        print('\n' + '=' * 90)
        print(f'GRAPH SIZE |V| = {n_vertices}')
        print('=' * 90)

        for run_id in range(1, RUNS_PER_SIZE + 1):
            refresh_plot_windows()
            completed_runs += 1
            current_seed = BASE_SEED + n_vertices * 10000 + run_id
            run_start_time = time.perf_counter()

            try:
                result = run_single_synthetic_experiment(
                    n_vertices=n_vertices,
                    run_id=run_id,
                    seed=current_seed,
                    plot_result=(run_id <= PLOT_RUNS_PER_SIZE)
                )
                all_results.append(result)

                print(
                    f'[{completed_runs:4d}/{total_runs}] '
                    f'|V|={n_vertices:3d} | '
                    f'run={run_id:2d}/{RUNS_PER_SIZE} | '
                    f'k={int(result["k"]):2d} | '
                    f'|E|={int(result["|E|"]):4d} | '
                    f'M={int(result["M"]):3d} | '
                    f'|Y|={int(result["|Y|"]):5d} | '
                    f'D={result["D_final"]:.2f} | '
                    f'rho={result["rho"]:.3e} | '
                    f'p={result["AQS_p"]:.3e} | '
                    f'success={result["realization_success"]} | '
                    f'iso={result["isomorphic"]} | '
                    f'edge_mismatch={int(result["edge_mismatch_count"]):3d} | '
                    f'time={result["runtime_seconds"]:.4f}s'
                )

            except Exception as error:
                total_runtime = time.perf_counter() - run_start_time

                all_results.append(
                    {
                        '|V|': n_vertices,
                        'run': run_id,
                        'seed': current_seed,
                        'd': DIM,
                        'k': np.nan,
                        '|E|': np.nan,
                        'n_max': np.nan,
                        'ell_max': np.nan,
                        'm_star': np.nan,
                        'M': np.nan,
                        '|Y|': np.nan,
                        'graph_density': np.nan,
                        'D_final': np.nan,
                        'CanonicalSearch_iterations': np.nan,
                        'Canonical_P_sep': np.nan,
                        'Canonical_P_bd': np.nan,
                        'rho': np.nan,
                        'rho_attempt': np.nan,
                        'Expanded_GMM_iterations': np.nan,
                        'Expanded_P_sep': np.nan,
                        'Expanded_P_bd': np.nan,
                        'Expanded_margin': np.nan,
                        'AQS_p': np.nan,
                        'AQS_iterations': np.nan,
                        'exact_node_match': False,
                        'exact_edge_match': False,
                        'realization_success': False,
                        'isomorphic': False,
                        'missing_vertex_count': np.nan,
                        'extra_vertex_count': np.nan,
                        'missing_edge_count': np.nan,
                        'extra_edge_count': np.nan,
                        'edge_mismatch_count': np.nan,
                        'CanonicalSearch_runtime_seconds': np.nan,
                        'Expanded_projection_runtime_seconds': np.nan,
                        'DMapper_runtime_seconds': np.nan,
                        'runtime_seconds': total_runtime,
                        'error': str(error)
                    }
                )

                print(
                    f'[{completed_runs:4d}/{total_runs}] '
                    f'|V|={n_vertices:3d} | '
                    f'run={run_id:2d}/{RUNS_PER_SIZE} | '
                    f'FAILED: {error}'
                )

    results_df = pd.DataFrame(all_results)
    results_df['failed_run'] = (
        results_df['error'].astype(str).str.len() > 0
    )

    summary_df = (
        results_df
        .groupby('|V|')
        .agg(
            number_of_runs=('run', 'count'),
            failed_runs=('failed_run', 'sum'),
            successful_realizations=('realization_success', 'sum'),
            realization_success_rate=('realization_success', 'mean'),
            graph_isomorphism_rate=('isomorphic', 'mean'),
            mean_edge_mismatch_count=('edge_mismatch_count', 'mean'),
            mean_k=('k', 'mean'),
            mean_E=('|E|', 'mean'),
            mean_n_max=('n_max', 'mean'),
            mean_ell_max=('ell_max', 'mean'),
            mean_m_star=('m_star', 'mean'),
            mean_M=('M', 'mean'),
            mean_Y=('|Y|', 'mean'),
            mean_final_D=('D_final', 'mean'),
            median_final_D=('D_final', 'median'),
            q1_final_D=('D_final', lambda x: x.quantile(0.25)),
            q3_final_D=('D_final', lambda x: x.quantile(0.75)),
            mean_rho=('rho', 'mean'),
            median_rho=('rho', 'median'),
            mean_AQS_p=('AQS_p', 'mean'),
            median_AQS_p=('AQS_p', 'median'),
            q1_AQS_p=('AQS_p', lambda x: x.quantile(0.25)),
            q3_AQS_p=('AQS_p', lambda x: x.quantile(0.75)),
            mean_runtime_seconds=('runtime_seconds', 'mean'),
            median_runtime_seconds=('runtime_seconds', 'median'),
            q1_runtime_seconds=('runtime_seconds', lambda x: x.quantile(0.25)),
            q3_runtime_seconds=('runtime_seconds', lambda x: x.quantile(0.75))
        )
        .reset_index()
    )

    summary_df['realization_success_rate'] *= 100.0
    summary_df['graph_isomorphism_rate'] *= 100.0
    summary_df['failures'] = (
        summary_df['number_of_runs']
        - summary_df['successful_realizations']
    )

    results_df.to_csv(
        'graph_benchmark_200_runs_raw.csv',
        index=False
    )
    summary_df.to_csv(
        'graph_benchmark_200_runs_summary.csv',
        index=False
    )

    global_runtime = time.perf_counter() - global_start_time

    print('\n' + '=' * 90)
    print('SYSTEMATIC BENCHMARK SUMMARY')
    print('=' * 90)

    show_dataframe(
        'RESULTS BY GRAPH SIZE',
        summary_df
    )

    paper_summary_df = summary_df[
        [
            '|V|',
            'number_of_runs',
            'successful_realizations',
            'failures',
            'realization_success_rate',
            'mean_final_D',
            'median_final_D',
            'mean_AQS_p',
            'median_AQS_p',
            'mean_rho',
            'median_rho',
            'mean_runtime_seconds'
        ]
    ].copy()

    paper_summary_df.columns = [
        '|V|',
        'Runs',
        'Successful realizations',
        'Failures',
        'Success rate (%)',
        'Mean final D',
        'Median final D',
        'Mean AQS p',
        'Median AQS p',
        'Mean rho',
        'Median rho',
        'Mean runtime (s)'
    ]

    show_dataframe(
        'REFERENCE BENCHMARK TABLE',
        paper_summary_df
    )


    table_200_runs_df = summary_df[
        [
            '|V|',
            'mean_final_D',
            'median_final_D',
            'mean_AQS_p',
            'median_AQS_p',
            'mean_runtime_seconds'
        ]
    ].copy()

    table_200_runs_df.columns = [
        '|V|',
        'Mean final D',
        'Median final D',
        'Mean AQS p',
        'Median AQS p',
        'Mean runtime (s)'
    ]


    table_200_runs_df.to_csv(
        'graph_benchmark_200_runs_table.csv',
        index=False
    )


    table_200_runs_image_df = table_200_runs_df.copy()


    table_200_runs_image_df['Median AQS p'] = (
        table_200_runs_image_df['Median AQS p']
        .apply(lambda value: f'{value:.10f}')
    )

    save_dataframe_as_white_image(
        dataframe=table_200_runs_image_df,
        output_path='graph_benchmark_200_runs_table.png',
        title=(
            'Computational realization results '
            'over 200 random bipartite graphs'
        )
    )

    print(f'\nBaseline runtime: {global_runtime:.4f} seconds')

    if RUN_IRIS_EXPERIMENT:
        iris_result = run_iris_feasibility_experiment(plot_result=True)
        show_dataframe(
            'IRIS FEASIBILITY SUMMARY',
            iris_result['summary']
        )

    if RUN_SAMPLE_SIZE:
        run_sample_size_stress_test()

    if RUN_PERTURBATION_ROBUSTNESS:
        run_perturbation_robustness()


    if RUN_FINITE_BEHAVIOR:
        run_finite_behavior_analysis(results_df)


    if RUN_FAILURE_MODE_ANALYSIS:
        run_failure_mode_analysis()

    return results_df


# Capacity diagnostics and sample-size experiment
def compute_cover_capacity_statistics(
    Y_df,
    starts,
    ends,
    vertices,
    edges,
    levels
):
    lens = filter_function_f(Y_df)
    memberships_by_index = compute_interval_memberships(
        lens=lens,
        starts=starts,
        ends=ends,
        tolerance=NUMERICAL_TOLERANCE
    )

    graph_stats = compute_level_statistics(
        vertices=vertices,
        edges=edges,
        levels=levels
    )
    k = graph_stats['k']

    overlap_counts = {
        level: sum(
            memberships == [level, level + 1]
            for memberships in memberships_by_index
        )
        for level in range(1, k)
    }
    exclusive_counts = {
        level: sum(
            memberships == [level]
            for memberships in memberships_by_index
        )
        for level in range(1, k + 1)
    }

    edge_capacity_deficit = sum(
        max(0, graph_stats['n_j'][level] - overlap_counts[level])
        for level in range(1, k)
    )
    exclusive_capacity_deficit = sum(
        max(0, graph_stats['level_sizes'][level] - exclusive_counts[level])
        for level in range(1, k + 1)
    )

    return {
        'overlap_counts': overlap_counts,
        'exclusive_counts': exclusive_counts,
        'minimum_overlap_count': min(overlap_counts.values()),
        'minimum_exclusive_count': min(exclusive_counts.values()),
        'edge_capacity_deficit': int(edge_capacity_deficit),
        'exclusive_capacity_deficit': int(exclusive_capacity_deficit)
    }


def run_single_sample_size_stress_trial(
    n_vertices,
    requested_ratio,
    run_id,
    seed
):
    run_start_time = time.perf_counter()
    stage = 'graph_generation'

    record = {
        '|V|': n_vertices,
        'requested_ratio': float(requested_ratio),
        'run': run_id,
        'seed': seed,
        'd': DIM,
        'root': '',
        'k': np.nan,
        '|E|': np.nan,
        'n_max': np.nan,
        'ell_max': np.nan,
        'm_star': np.nan,
        'M': np.nan,
        'realized_ratio': np.nan,
        '|Y|': np.nan,
        'theorem_sample_condition_met': False,
        'D_final': np.nan,
        'rho': np.nan,
        'rho_attempt': np.nan,
        'AQS_p': np.nan,
        'Expanded_P_sep': np.nan,
        'Expanded_P_bd': np.nan,
        'separation_margin': np.nan,
        'minimum_overlap_count': np.nan,
        'minimum_exclusive_count': np.nan,
        'edge_capacity_deficit': np.nan,
        'exclusive_capacity_deficit': np.nan,
        'realization_success': False,
        'isomorphic': False,
        'missing_vertex_count': np.nan,
        'extra_vertex_count': np.nan,
        'missing_edge_count': np.nan,
        'extra_edge_count': np.nan,
        'edge_mismatch_count': np.nan,
        'failure_stage': '',
        'error': '',
        'runtime_seconds': np.nan
    }

    try:
        vertices, edges, levels, root = generate_graph_for_vertex_size(
            n_vertices=n_vertices,
            seed=seed,
            min_levels=MIN_LEVELS,
            max_levels=MAX_LEVELS,
            extra_edge_probability=EXTRA_EDGE_PROBABILITY
        )

        graph_stats = compute_level_statistics(
            vertices=vertices,
            edges=edges,
            levels=levels
        )

        k = graph_stats['k']
        n_max = graph_stats['n_max']
        ell_max = graph_stats['ell_max']
        m_star = graph_stats['m_star']


        M = max(
            1,
            int(np.floor(float(requested_ratio) * m_star + 1e-12))
        )
        realized_ratio = M / m_star
        n_Y = 3 * k * M

        record.update(
            {
                'root': root,
                'k': k,
                '|E|': len(edges),
                'n_max': n_max,
                'ell_max': ell_max,
                'm_star': m_star,
                'M': M,
                'realized_ratio': realized_ratio,
                '|Y|': n_Y,
                'theorem_sample_condition_met': bool(M >= m_star)
            }
        )

        stage = 'canonical_search'
        canonical_result = run_canonical_search(
            k=k,
            D0=D0,
            delta_D=DELTA_D,
            max_outer_iterations=MAX_OUTER_ITERATIONS,
            em_tolerance=EM_TOLERANCE,
            em_max_iterations=EM_MAX_ITERATIONS,
            random_state=seed
        )
        record['D_final'] = canonical_result['D']

        stage = 'expanded_projection'
        expanded_result = build_feasible_expanded_projection(
            canonical_result=canonical_result,
            M=M,
            initial_rho=INITIAL_RHO,
            rho_shrink_factor=RHO_SHRINK_FACTOR,
            max_rho_attempts=MAX_RHO_ATTEMPTS,
            em_tolerance=EM_TOLERANCE,
            em_max_iterations=EM_MAX_ITERATIONS,
            aqs_max_iterations=AQS_MAX_ITERATIONS,
            random_state=seed
        )

        record.update(
            {
                'rho': expanded_result['rho'],
                'rho_attempt': expanded_result['rho_attempt'],
                'AQS_p': expanded_result['p'],
                'Expanded_P_sep': expanded_result['P_sep'],
                'Expanded_P_bd': expanded_result['P_bd'],
                'separation_margin': (
                    expanded_result['P_sep'] - expanded_result['P_bd']
                )
            }
        )

        stage = 'dataset_and_filter'
        Y_df = generate_synthetic_dataset_Y(
            n_Y=n_Y,
            dim=DIM,
            projection_df=expanded_result['projection_df'],
            seed=seed
        )

        capacity = compute_cover_capacity_statistics(
            Y_df=Y_df,
            starts=expanded_result['starts'],
            ends=expanded_result['ends'],
            vertices=vertices,
            edges=edges,
            levels=levels
        )
        record.update(
            {
                'minimum_overlap_count': capacity['minimum_overlap_count'],
                'minimum_exclusive_count': capacity['minimum_exclusive_count'],
                'edge_capacity_deficit': capacity['edge_capacity_deficit'],
                'exclusive_capacity_deficit': (
                    capacity['exclusive_capacity_deficit']
                )
            }
        )

        stage = 'target_aware_partition_and_nerve'


        dmapper_result = run_dmapper(
            Y_df=Y_df,
            p=expanded_result['p'],
            means=expanded_result['means'],
            sigmas=expanded_result['sigmas'],
            vertices=vertices,
            edges=edges,
            levels=levels,
            edge_candidate_mode='all_overlap'
        )

        comparison = compare_graphs(
            dmapper_result=dmapper_result,
            vertices=vertices,
            edges=edges
        )

        record.update(
            {
                'realization_success': comparison['realization_success'],
                'isomorphic': comparison['isomorphic'],
                'missing_vertex_count': comparison['missing_vertex_count'],
                'extra_vertex_count': comparison['extra_vertex_count'],
                'missing_edge_count': comparison['missing_edge_count'],
                'extra_edge_count': comparison['extra_edge_count'],
                'edge_mismatch_count': comparison['edge_mismatch_count']
            }
        )

    except Exception as error:
        record['failure_stage'] = stage
        record['error'] = str(error)

    record['runtime_seconds'] = time.perf_counter() - run_start_time
    return record


def plot_sample_size_stress_results(summary_df):
    if summary_df.empty:
        return

    figure = plt.figure(figsize=(9, 6))

    for n_vertices in sorted(summary_df['|V|'].unique()):
        subset = (
            summary_df[summary_df['|V|'] == n_vertices]
            .sort_values('requested_ratio')
        )
        plt.plot(
            subset['requested_ratio'],
            subset['success_rate_percent'],
            marker='o',
            label=f'|V|={n_vertices}'
        )

    plt.axvline(1.0, linestyle='--', linewidth=1.2)
    plt.xlabel(r'Requested ratio $r_{\mathrm{req}}$')
    plt.ylabel('Realization success rate (%)')
    plt.ylim(-2, 102)
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(
        'sample_size_success_rate.png',
        dpi=300,
        bbox_inches='tight'
    )
    show_plot_nonblocking(figure)


def run_sample_size_stress_test(
    graph_sizes=None,
    ratios=None,
    runs_per_pair=None
):
    if graph_sizes is None:
        graph_sizes = SAMPLE_SIZE_GRAPH_SIZES
    if ratios is None:
        ratios = SAMPLE_SIZE_RATIOS
    if runs_per_pair is None:
        runs_per_pair = SAMPLE_SIZE_RUNS_PER_PAIR

    print('\n' + '=' * 90)
    print('SAMPLE-SIZE STRESS TEST')
    print('=' * 90)
    print(f'Graph sizes = {graph_sizes}')
    print(f'Ratios M/m* = {ratios}')
    print(f'Runs per (|V|, ratio) = {runs_per_pair}')

    rows = []
    total_runs = len(graph_sizes) * len(ratios) * runs_per_pair
    completed = 0

    for n_vertices in graph_sizes:
        for ratio_index, ratio in enumerate(ratios, start=1):
            refresh_plot_windows()
            for run_id in range(1, runs_per_pair + 1):
                refresh_plot_windows()
                completed += 1

                seed = (
                    BASE_SEED
                    + 1_000_000
                    + n_vertices * 100_000
                    + run_id
                )

                result = run_single_sample_size_stress_trial(
                    n_vertices=n_vertices,
                    requested_ratio=ratio,
                    run_id=run_id,
                    seed=seed
                )
                rows.append(result)

                print(
                    f'[{completed:4d}/{total_runs}] '
                    f'|V|={n_vertices:3d} | '
                    f'r={ratio:4.2f} | '
                    f'M={result["M"]} | '
                    f'm*={result["m_star"]} | '
                    f'achieved={result["realized_ratio"]:.3f} | '
                    f'success={result["realization_success"]} | '
                    f'stage={result["failure_stage"] or "ok"}'
                )

    raw_df = pd.DataFrame(rows)

    summary_df = (
        raw_df
        .groupby(['|V|', 'requested_ratio'], dropna=False)
        .agg(
            runs=('run', 'count'),
            mean_realized_ratio=('realized_ratio', 'mean'),
            median_realized_ratio=('realized_ratio', 'median'),
            theorem_condition_rate=(
                'theorem_sample_condition_met',
                'mean'
            ),
            successful_realizations=('realization_success', 'sum'),
            success_rate=('realization_success', 'mean'),
            mean_edge_capacity_deficit=('edge_capacity_deficit', 'mean'),
            mean_exclusive_capacity_deficit=(
                'exclusive_capacity_deficit',
                'mean'
            ),
            mean_margin=('separation_margin', 'mean'),
            median_margin=('separation_margin', 'median'),
            mean_final_D=('D_final', 'mean'),
            mean_AQS_p=('AQS_p', 'mean'),
            mean_runtime_seconds=('runtime_seconds', 'mean')
        )
        .reset_index()
    )
    summary_df['theorem_condition_rate_percent'] = (
        100.0 * summary_df['theorem_condition_rate']
    )
    summary_df['success_rate_percent'] = (
        100.0 * summary_df['success_rate']
    )

    overall_df = (
        raw_df
        .groupby('requested_ratio', dropna=False)
        .agg(
            runs=('run', 'count'),
            mean_realized_ratio=('realized_ratio', 'mean'),
            successful_realizations=('realization_success', 'sum'),
            success_rate=('realization_success', 'mean'),
            median_margin=('separation_margin', 'median'),
            mean_runtime_seconds=('runtime_seconds', 'mean')
        )
        .reset_index()
    )
    overall_df['success_rate_percent'] = 100.0 * overall_df['success_rate']

    raw_df.to_csv('sample_size_raw.csv', index=False)
    summary_df.to_csv('sample_size_summary.csv', index=False)
    overall_df.to_csv(
        'sample_size_overall_summary.csv',
        index=False
    )

    plot_sample_size_stress_results(summary_df)

    show_dataframe(
        'SAMPLE-SIZE STRESS SUMMARY',
        summary_df
    )

    return {
        'raw': raw_df,
        'summary': summary_df,
        'overall': overall_df
    }


def plot_perturbation_success_results(overall_df):
    if overall_df.empty:
        return

    ordered = overall_df.sort_values('eta')

    figure = plt.figure(figsize=(9, 6))
    plt.semilogx(
        ordered['eta'],
        ordered['final_isomorphism_rate_percent'],
        marker='o',
        label='Final graph isomorphism'
    )
    plt.semilogx(
        ordered['eta'],
        ordered['packet_condition_rate_percent'],
        marker='s',
        label='Boundary + center packet conditions'
    )
    plt.xlabel(r'Normalized perturbation $\eta=\rho/D$')
    plt.ylabel('Success rate (%)')
    plt.ylim(-2, 102)
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        'perturbation_success_rate.png',
        dpi=300,
        bbox_inches='tight'
    )
    show_plot_nonblocking(figure)


def plot_perturbation_margin_results(overall_df):
    if overall_df.empty:
        return

    ordered = overall_df.sort_values('eta')

    figure = plt.figure(figsize=(9, 6))
    plt.semilogx(
        ordered['eta'],
        ordered['median_margin'],
        marker='o',
        label='Median separation margin'
    )
    plt.fill_between(
        ordered['eta'].to_numpy(dtype=float),
        ordered['margin_q1'].to_numpy(dtype=float),
        ordered['margin_q3'].to_numpy(dtype=float),
        alpha=0.20,
        label='IQR'
    )
    plt.axhline(0.0, linestyle='--', linewidth=1.2)
    plt.xlabel(r'Normalized perturbation $\eta=\rho/D$')
    plt.ylabel(r'$P_{\mathrm{sep}}^{X}-P_{\mathrm{bd}}^{X}$')
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        'perturbation_margin.png',
        dpi=300,
        bbox_inches='tight'
    )
    show_plot_nonblocking(figure)


# Perturbation experiment
def run_perturbation_robustness(
    graph_sizes=None,
    eta_values=None,
    seeds_per_eta=None
):
    if graph_sizes is None:
        graph_sizes = PERTURBATION_GRAPH_SIZES
    if eta_values is None:
        eta_values = ETA_VALUES
    if seeds_per_eta is None:
        seeds_per_eta = PERTURBATION_SEEDS_PER_ETA

    print('\n' + '=' * 90)
    print('PERTURBATION ROBUSTNESS')
    print('=' * 90)
    print(f'Graph sizes = {graph_sizes}')
    print(f'Eta values = {eta_values}')
    print(f'Perturbation seeds per eta and graph size = {seeds_per_eta}')

    rows = []
    total_runs = len(graph_sizes) * len(eta_values) * seeds_per_eta
    completed = 0

    for n_vertices in graph_sizes:
        graph_seed = BASE_SEED + 2_000_000 + n_vertices * 10_000

        vertices, edges, levels, root = generate_graph_for_vertex_size(
            n_vertices=n_vertices,
            seed=graph_seed,
            min_levels=MIN_LEVELS,
            max_levels=MAX_LEVELS,
            extra_edge_probability=EXTRA_EDGE_PROBABILITY
        )

        graph_stats = compute_level_statistics(
            vertices=vertices,
            edges=edges,
            levels=levels
        )
        k = graph_stats['k']
        M = graph_stats['m_star']
        n_Y = 3 * k * M

        canonical_result = run_canonical_search(
            k=k,
            D0=D0,
            delta_D=DELTA_D,
            max_outer_iterations=MAX_OUTER_ITERATIONS,
            em_tolerance=EM_TOLERANCE,
            em_max_iterations=EM_MAX_ITERATIONS,
            random_state=graph_seed
        )
        D = canonical_result['D']

        for eta_index, eta in enumerate(eta_values, start=1):
            refresh_plot_windows()
            rho = float(eta) * D

            for perturbation_run in range(1, seeds_per_eta + 1):
                refresh_plot_windows()
                completed += 1
                perturbation_seed = (
                    BASE_SEED
                    + 3_000_000
                    + n_vertices * 100_000
                    + eta_index * 1_000
                    + perturbation_run
                )

                start_time = time.perf_counter()

                fixed_result = evaluate_fixed_expanded_projection(
                    canonical_result=canonical_result,
                    M=M,
                    rho=rho,
                    perturbation_seed=perturbation_seed,
                    em_tolerance=EM_TOLERANCE,
                    em_max_iterations=EM_MAX_ITERATIONS,
                    aqs_max_iterations=AQS_MAX_ITERATIONS
                )

                final_success = False
                isomorphic = False
                missing_vertex_count = np.nan
                extra_vertex_count = np.nan
                missing_edge_count = np.nan
                extra_edge_count = np.nan
                edge_mismatch_count = np.nan
                pipeline_failure_stage = fixed_result['failure_stage']
                pipeline_error = fixed_result['failure_reason']

                can_attempt_nerve = (
                    fixed_result['projection_df'] is not None
                    and fixed_result['AQS_success']
                    and fixed_result['cover_memberships_valid']
                )

                if can_attempt_nerve:
                    try:
                        Y_df = generate_synthetic_dataset_Y(
                            n_Y=n_Y,
                            dim=DIM,
                            projection_df=fixed_result['projection_df'],
                            seed=perturbation_seed
                        )

                        dmapper_result = run_dmapper(
                            Y_df=Y_df,
                            p=fixed_result['p'],
                            means=fixed_result['means'],
                            sigmas=fixed_result['sigmas'],
                            vertices=vertices,
                            edges=edges,
                            levels=levels,
                            edge_candidate_mode='all_overlap'
                        )

                        comparison = compare_graphs(
                            dmapper_result=dmapper_result,
                            vertices=vertices,
                            edges=edges
                        )

                        final_success = comparison['realization_success']
                        isomorphic = comparison['isomorphic']
                        missing_vertex_count = (
                            comparison['missing_vertex_count']
                        )
                        extra_vertex_count = (
                            comparison['extra_vertex_count']
                        )
                        missing_edge_count = comparison['missing_edge_count']
                        extra_edge_count = comparison['extra_edge_count']
                        edge_mismatch_count = (
                            comparison['edge_mismatch_count']
                        )

                        if final_success:
                            pipeline_failure_stage = ''
                            pipeline_error = ''
                        else:
                            pipeline_failure_stage = 'graph_comparison'
                            pipeline_error = (
                                'Final nerve is not isomorphic to target.'
                            )

                    except Exception as error:
                        pipeline_failure_stage = (
                            'target_aware_partition_and_nerve'
                        )
                        pipeline_error = str(error)

                packet_condition_success = bool(
                    fixed_result['boundary_packets_valid']
                    and fixed_result['center_packets_exclusive']
                )

                runtime_seconds = time.perf_counter() - start_time

                rows.append(
                    {
                        '|V|': n_vertices,
                        'graph_seed': graph_seed,
                        'root': root,
                        'k': k,
                        '|E|': len(edges),
                        'n_max': graph_stats['n_max'],
                        'ell_max': graph_stats['ell_max'],
                        'm_star': graph_stats['m_star'],
                        'M': M,
                        '|Y|': n_Y,
                        'D_final': D,
                        'eta': float(eta),
                        'rho': rho,
                        'perturbation_run': perturbation_run,
                        'perturbation_seed': perturbation_seed,
                        'EM_converged': fixed_result['EM_converged'],
                        'EM_iterations': fixed_result['EM_iterations'],
                        'P_sep': fixed_result['P_sep'],
                        'P_bd': fixed_result['P_bd'],
                        'separation_margin': (
                            fixed_result['separation_margin']
                        ),
                        'AQS_success': fixed_result['AQS_success'],
                        'AQS_iterations': fixed_result['AQS_iterations'],
                        'AQS_p': fixed_result['p'],
                        'boundary_packets_valid': (
                            fixed_result['boundary_packets_valid']
                        ),
                        'center_packets_exclusive': (
                            fixed_result['center_packets_exclusive']
                        ),
                        'packet_condition_success': (
                            packet_condition_success
                        ),
                        'cover_memberships_valid': (
                            fixed_result['cover_memberships_valid']
                        ),
                        'condition_failure_stage': (
                            fixed_result['failure_stage']
                        ),
                        'condition_failure_reason': (
                            fixed_result['failure_reason']
                        ),
                        'realization_success': final_success,
                        'isomorphic': isomorphic,
                        'missing_vertex_count': missing_vertex_count,
                        'extra_vertex_count': extra_vertex_count,
                        'missing_edge_count': missing_edge_count,
                        'extra_edge_count': extra_edge_count,
                        'edge_mismatch_count': edge_mismatch_count,
                        'pipeline_failure_stage': pipeline_failure_stage,
                        'pipeline_error': pipeline_error,
                        'runtime_seconds': runtime_seconds
                    }
                )

                print(
                    f'[{completed:4d}/{total_runs}] '
                    f'|V|={n_vertices:3d} | '
                    f'eta={eta:.1e} | '
                    f'seed={perturbation_run:2d}/{seeds_per_eta} | '
                    f'margin={fixed_result["separation_margin"]:.4f} | '
                    f'packet={packet_condition_success} | '
                    f'iso={isomorphic} | '
                    f'stage={pipeline_failure_stage or "ok"}'
                )

    raw_df = pd.DataFrame(rows)

    summary_df = (
        raw_df
        .groupby(['|V|', 'eta'], dropna=False)
        .agg(
            runs=('perturbation_run', 'count'),
            gmm_convergence_rate=('EM_converged', 'mean'),
            separation_success_rate=(
                'separation_margin',
                lambda values: np.mean(
                    np.asarray(values, dtype=float) > 0
                )
            ),
            AQS_success_rate=('AQS_success', 'mean'),
            boundary_packet_rate=('boundary_packets_valid', 'mean'),
            center_exclusivity_rate=('center_packets_exclusive', 'mean'),
            packet_condition_rate=('packet_condition_success', 'mean'),
            cover_membership_rate=('cover_memberships_valid', 'mean'),
            final_isomorphism_rate=('isomorphic', 'mean'),
            mean_margin=('separation_margin', 'mean'),
            median_margin=('separation_margin', 'median'),
            margin_q1=('separation_margin', lambda x: x.quantile(0.25)),
            margin_q3=('separation_margin', lambda x: x.quantile(0.75)),
            mean_AQS_p=('AQS_p', 'mean'),
            mean_runtime_seconds=('runtime_seconds', 'mean')
        )
        .reset_index()
    )

    rate_columns = [
        'gmm_convergence_rate',
        'separation_success_rate',
        'AQS_success_rate',
        'boundary_packet_rate',
        'center_exclusivity_rate',
        'packet_condition_rate',
        'cover_membership_rate',
        'final_isomorphism_rate'
    ]
    for column in rate_columns:
        summary_df[column + '_percent'] = 100.0 * summary_df[column]

    overall_df = (
        raw_df
        .groupby('eta', dropna=False)
        .agg(
            runs=('perturbation_run', 'count'),
            packet_condition_rate=('packet_condition_success', 'mean'),
            boundary_packet_rate=('boundary_packets_valid', 'mean'),
            center_exclusivity_rate=('center_packets_exclusive', 'mean'),
            final_isomorphism_rate=('isomorphic', 'mean'),
            median_margin=('separation_margin', 'median'),
            margin_q1=('separation_margin', lambda x: x.quantile(0.25)),
            margin_q3=('separation_margin', lambda x: x.quantile(0.75)),
            mean_runtime_seconds=('runtime_seconds', 'mean')
        )
        .reset_index()
    )
    overall_df['packet_condition_rate_percent'] = (
        100.0 * overall_df['packet_condition_rate']
    )
    overall_df['final_isomorphism_rate_percent'] = (
        100.0 * overall_df['final_isomorphism_rate']
    )

    overall_df['boundary_packet_rate_percent'] = 100.0 * overall_df['boundary_packet_rate']
    overall_df['center_exclusivity_rate_percent'] = 100.0 * overall_df['center_exclusivity_rate']

    raw_df.to_csv('perturbation_robustness_raw.csv', index=False)
    summary_df.to_csv(
        'perturbation_robustness_summary.csv',
        index=False
    )
    overall_df.to_csv(
        'perturbation_robustness_overall_summary.csv',
        index=False
    )

    plot_perturbation_success_results(overall_df)
    plot_perturbation_margin_results(overall_df)

    show_dataframe(
        'PERTURBATION ROBUSTNESS SUMMARY',
        summary_df
    )

    return {
        'raw': raw_df,
        'summary': summary_df,
        'overall': overall_df
    }




def run_fixed_graph_realization(
    vertices,
    edges,
    levels,
    seed,
    M=None,
    fixed_rho=None,
    edge_candidate_mode='boundary_packet'
):
    run_start_time = time.perf_counter()
    graph_stats = compute_level_statistics(
        vertices=vertices,
        edges=edges,
        levels=levels
    )
    k = graph_stats['k']
    if M is None:
        M = graph_stats['m_star']

    result = {
        'k': k,
        '|E|': len(edges),
        'n_max': graph_stats['n_max'],
        'ell_max': graph_stats['ell_max'],
        'm_star': graph_stats['m_star'],
        'M': M,
        '|Y|': 3 * k * M,
        'D_final': np.nan,
        'CanonicalSearch_iterations': np.nan,
        'rho': np.nan,
        'eta': np.nan,
        'Expanded_P_sep': np.nan,
        'Expanded_P_bd': np.nan,
        'Expanded_margin': np.nan,
        'AQS_p': np.nan,
        'AQS_iterations': np.nan,
        'minimum_overlap_count': np.nan,
        'minimum_exclusive_count': np.nan,
        'edge_capacity_deficit': np.nan,
        'exclusive_capacity_deficit': np.nan,
        'realization_success': False,
        'isomorphic': False,
        'nerve_constructed': False,
        'failure_stage': '',
        'error': '',
        'runtime_seconds': np.nan
    }

    stage = 'canonical_search'
    try:
        canonical_result = run_canonical_search(
            k=k,
            D0=D0,
            delta_D=DELTA_D,
            max_outer_iterations=MAX_OUTER_ITERATIONS,
            em_tolerance=EM_TOLERANCE,
            em_max_iterations=EM_MAX_ITERATIONS,
            random_state=seed
        )
        result['D_final'] = canonical_result['D']
        result['CanonicalSearch_iterations'] = canonical_result['outer_iteration']

        stage = 'expanded_projection'
        if fixed_rho is None:
            expanded_result = build_feasible_expanded_projection(
                canonical_result=canonical_result,
                M=M,
                initial_rho=INITIAL_RHO,
                rho_shrink_factor=RHO_SHRINK_FACTOR,
                max_rho_attempts=MAX_RHO_ATTEMPTS,
                em_tolerance=EM_TOLERANCE,
                em_max_iterations=EM_MAX_ITERATIONS,
                aqs_max_iterations=AQS_MAX_ITERATIONS,
                random_state=seed
            )
        else:
            expanded_result = evaluate_fixed_expanded_projection(
                canonical_result=canonical_result,
                M=M,
                rho=fixed_rho,
                perturbation_seed=seed,
                em_tolerance=EM_TOLERANCE,
                em_max_iterations=EM_MAX_ITERATIONS,
                aqs_max_iterations=AQS_MAX_ITERATIONS
            )
            fixed_conditions_ok = (
                expanded_result['failure_stage'] == ''
                and expanded_result['AQS_success']
                and expanded_result['boundary_packets_valid']
                and expanded_result['center_packets_exclusive']
                and expanded_result['cover_memberships_valid']
            )
            if not fixed_conditions_ok:
                result.update(
                    {
                        'rho': expanded_result['rho'],
                        'eta': expanded_result['eta'],
                        'Expanded_P_sep': expanded_result['P_sep'],
                        'Expanded_P_bd': expanded_result['P_bd'],
                        'Expanded_margin': expanded_result['separation_margin'],
                        'AQS_p': expanded_result['p'],
                        'AQS_iterations': expanded_result['AQS_iterations'],
                        'failure_stage': expanded_result['failure_stage'],
                        'error': expanded_result['failure_reason']
                    }
                )
                result['runtime_seconds'] = (
                    time.perf_counter() - run_start_time
                )
                return result

        result.update(
            {
                'rho': expanded_result['rho'],
                'eta': expanded_result['rho'] / canonical_result['D'],
                'Expanded_P_sep': expanded_result['P_sep'],
                'Expanded_P_bd': expanded_result['P_bd'],
                'Expanded_margin': (
                    expanded_result['P_sep'] - expanded_result['P_bd']
                ),
                'AQS_p': expanded_result['p'],
                'AQS_iterations': expanded_result['AQS_iterations']
            }
        )

        stage = 'dataset_and_filter'
        Y_df = generate_synthetic_dataset_Y(
            n_Y=3 * k * M,
            dim=DIM,
            projection_df=expanded_result['projection_df'],
            seed=seed
        )

        capacity = compute_cover_capacity_statistics(
            Y_df=Y_df,
            starts=expanded_result['starts'],
            ends=expanded_result['ends'],
            vertices=vertices,
            edges=edges,
            levels=levels
        )
        result.update(
            {
                'minimum_overlap_count': capacity['minimum_overlap_count'],
                'minimum_exclusive_count': capacity['minimum_exclusive_count'],
                'edge_capacity_deficit': capacity['edge_capacity_deficit'],
                'exclusive_capacity_deficit': (
                    capacity['exclusive_capacity_deficit']
                )
            }
        )

        stage = 'target_aware_partition_and_nerve'
        dmapper_result = run_dmapper(
            Y_df=Y_df,
            p=expanded_result['p'],
            means=expanded_result['means'],
            sigmas=expanded_result['sigmas'],
            vertices=vertices,
            edges=edges,
            levels=levels,
            edge_candidate_mode=edge_candidate_mode
        )
        comparison = compare_graphs(
            dmapper_result=dmapper_result,
            vertices=vertices,
            edges=edges
        )
        result['nerve_constructed'] = True
        result['realization_success'] = comparison['realization_success']
        result['isomorphic'] = comparison['isomorphic']

    except Exception as error:
        result['failure_stage'] = stage
        result['error'] = str(error)

    result['runtime_seconds'] = time.perf_counter() - run_start_time
    return result


# Finite search behavior
def evaluate_canonical_at_fixed_D(k, D, random_state=None):
    X0 = np.array(
        [
            value
            for c in range(1, k + 1)
            for value in (c * D - 1, c * D, c * D + 1)
        ],
        dtype=float
    )
    gmm_result = fit_gmm_with_prescribed_initialization(
        data_R=X0,
        k=k,
        D=D,
        em_tolerance=EM_TOLERANCE,
        em_max_iterations=EM_MAX_ITERATIONS,
        random_state=random_state
    )
    geometry = evaluate_gmm_geometry(
        data_R=X0,
        means=gmm_result['means'],
        sigmas=gmm_result['sigmas']
    )
    return {
        'D': float(D),
        'P_sep': geometry['P_sep'],
        'P_bd': geometry['P_bd'],
        'margin': geometry['P_sep'] - geometry['P_bd'],
        'EM_converged': gmm_result['converged'],
        'EM_iterations': gmm_result['n_iter'],
        'Z_order_valid': geometry['z_order_valid']
    }


def plot_canonical_search_margin_trajectories(trajectory_df):
    if trajectory_df.empty:
        return

    figure = plt.figure(figsize=(9, 6))

    lower_limit = -2.0
    upper_limit = 2.0

    for k in sorted(trajectory_df['k'].unique()):
        subset = (
            trajectory_df[trajectory_df['k'] == k]
            .sort_values('D')
            .copy()
        )

        valid_subset = subset[subset['Z_order_valid'] == True]
        invalid_subset = subset[subset['Z_order_valid'] == False]

        if not valid_subset.empty:
            line, = plt.plot(
                valid_subset['D'],
                valid_subset['P_sep-P_bd'],
                marker='o',
                label=f'k={int(k)}'
            )
            line_color = line.get_color()
        else:
            line, = plt.plot(
                [],
                [],
                marker='o',
                label=f'k={int(k)}'
            )
            line_color = line.get_color()

        for _, row in invalid_subset.iterrows():
            actual_margin = row['P_sep-P_bd']

            plt.scatter(
                row['D'],
                lower_limit + 0.08,
                marker='v',
                s=75,
                color=line_color,
                zorder=5
            )

            plt.annotate(
                (
                    'Z-order invalid\n'
                    f'actual margin = {actual_margin:,.2f}'
                ),
                xy=(row['D'], lower_limit + 0.08),
                xytext=(10, 20),
                textcoords='offset points',
                fontsize=14,
                arrowprops=dict(
                    arrowstyle='->',
                    linewidth=1.0
                )
            )

    plt.axhline(
        0.0,
        linestyle='--',
        linewidth=1.2
    )

    plt.xlabel(
        r'Separation distance $D$',
        fontsize=14
    )

    plt.ylabel(
        r'$P_{\mathrm{sep}}-P_{\mathrm{bd}}$',
        fontsize=14
    )

    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)

    plt.ylim(lower_limit, upper_limit)

    plt.legend(fontsize=14)

    plt.tight_layout()

    plt.savefig(
        'canonical_search_D_vs_margin.png',
        dpi=300,
        bbox_inches='tight'
    )

    show_plot_nonblocking(figure)

def plot_final_D_vs_k(finite_summary_df):
    if finite_summary_df.empty:
        return

    ordered = finite_summary_df.sort_values('k')
    figure = plt.figure(figsize=(8, 6))
    plt.plot(
        ordered['k'],
        ordered['median_final_D'],
        marker='o'
    )
    plt.xlabel(r'Number of BFS levels / GMM components $k$')
    plt.ylabel(r'Median final $D$')
    plt.tight_layout()
    plt.savefig(
        'final_D_vs_k.png',
        dpi=300,
        bbox_inches='tight'
    )
    show_plot_nonblocking(figure)


def plot_margin_vs_aqs_p(success_df):
    if success_df.empty:
        return

    valid = success_df[
        np.isfinite(success_df['Expanded_margin'])
        & np.isfinite(success_df['AQS_p'])
        & (success_df['AQS_p'] > 0)
    ]
    if valid.empty:
        return

    figure = plt.figure(figsize=(8, 6))
    plt.scatter(valid['Expanded_margin'], valid['AQS_p'], alpha=0.65)
    plt.yscale('log')
    plt.xlabel(r'$P_{\mathrm{sep}}^{X}-P_{\mathrm{bd}}^{X}$')
    plt.ylabel('AQS-selected p (log scale)')
    plt.tight_layout()
    plt.savefig(
        'margin_vs_AQS_p.png',
        dpi=300,
        bbox_inches='tight'
    )
    show_plot_nonblocking(figure)


def run_finite_behavior_analysis(results_df):
    print('\n' + '=' * 90)
    print('FINITE BEHAVIOR OF THE CANONICAL SEARCH / AQS')
    print('=' * 90)

    success_df = results_df[
        (results_df['realization_success'] == True)
        & np.isfinite(results_df['k'])
    ].copy()
    if success_df.empty:
        return {
            'trajectory': pd.DataFrame(),
            'summary': pd.DataFrame(),
            'sensitivity': pd.DataFrame()
        }

    k_values = sorted(success_df['k'].astype(int).unique())

    trajectory_rows = []
    for k in k_values:
        result = run_canonical_search(
            k=k,
            D0=D0,
            delta_D=DELTA_D,
            max_outer_iterations=MAX_OUTER_ITERATIONS,
            em_tolerance=EM_TOLERANCE,
            em_max_iterations=EM_MAX_ITERATIONS,
            random_state=BASE_SEED + 5_000_000 + k
        )
        history = result['history'].copy()
        history.insert(0, 'k', k)
        trajectory_rows.append(history)

    trajectory_df = pd.concat(
        trajectory_rows,
        ignore_index=True
    ) if trajectory_rows else pd.DataFrame()

    finite_summary_df = (
        success_df
        .groupby('k')
        .agg(
            runs=('run', 'count'),
            mean_final_D=('D_final', 'mean'),
            median_final_D=('D_final', 'median'),
            q1_final_D=('D_final', lambda x: x.quantile(0.25)),
            q3_final_D=('D_final', lambda x: x.quantile(0.75)),
            mean_canonical_search_iterations=('CanonicalSearch_iterations', 'mean'),
            median_canonical_search_iterations=('CanonicalSearch_iterations', 'median'),
            median_expanded_margin=('Expanded_margin', 'median'),
            margin_q1=('Expanded_margin', lambda x: x.quantile(0.25)),
            margin_q3=('Expanded_margin', lambda x: x.quantile(0.75)),
            mean_AQS_p=('AQS_p', 'mean'),
            median_AQS_p=('AQS_p', 'median'),
            AQS_p_q1=('AQS_p', lambda x: x.quantile(0.25)),
            AQS_p_q3=('AQS_p', lambda x: x.quantile(0.75))
        )
        .reset_index()
    )

    sensitivity_rows = []
    for k in k_values:
        for d0 in D0_GRID:
            for delta_d in DELTA_D_GRID:
                sensitivity_start = time.perf_counter()
                try:
                    result = run_canonical_search(
                        k=k,
                        D0=d0,
                        delta_D=delta_d,
                        max_outer_iterations=MAX_OUTER_ITERATIONS,
                        em_tolerance=EM_TOLERANCE,
                        em_max_iterations=EM_MAX_ITERATIONS,
                        random_state=(
                            BASE_SEED
                            + 5_100_000
                            + 1000 * k
                            + int(round(100 * d0))
                            + int(round(100 * delta_d))
                        )
                    )
                    sensitivity_rows.append(
                        {
                            'k': k,
                            'D0': d0,
                            'Delta_D': delta_d,
                            'D_final': result['D'],
                            'CanonicalSearch_iterations': result['outer_iteration'],
                            'P_sep': result['P_sep'],
                            'P_bd': result['P_bd'],
                            'final_margin': result['P_sep'] - result['P_bd'],
                            'EM_iterations': result['EM_iterations'],
                            'runtime_seconds': (
                                time.perf_counter() - sensitivity_start
                            ),
                            'success': True,
                            'error': ''
                        }
                    )
                except Exception as error:
                    sensitivity_rows.append(
                        {
                            'k': k,
                            'D0': d0,
                            'Delta_D': delta_d,
                            'D_final': np.nan,
                            'CanonicalSearch_iterations': np.nan,
                            'P_sep': np.nan,
                            'P_bd': np.nan,
                            'final_margin': np.nan,
                            'EM_iterations': np.nan,
                            'runtime_seconds': (
                                time.perf_counter() - sensitivity_start
                            ),
                            'success': False,
                            'error': str(error)
                        }
                    )

    sensitivity_df = pd.DataFrame(sensitivity_rows)

    trajectory_df.to_csv(
        'canonical_search_trajectory.csv',
        index=False
    )
    finite_summary_df.to_csv(
        'finite_behavior_summary.csv',
        index=False
    )
    sensitivity_df.to_csv(
        'D0_DeltaD_sensitivity.csv',
        index=False
    )

    plot_canonical_search_margin_trajectories(trajectory_df)
    plot_final_D_vs_k(finite_summary_df)
    plot_margin_vs_aqs_p(success_df)

    show_dataframe(
        'FINITE BEHAVIOR SUMMARY',
        finite_summary_df
    )
    show_dataframe(
        'D0 / DELTA_D SENSITIVITY',
        sensitivity_df
    )

    return {
        'trajectory': trajectory_df,
        'summary': finite_summary_df,
        'sensitivity': sensitivity_df
    }


# Runtime analysis


def make_non_bipartite_same_level_edge(vertices, edges, levels):
    existing = {tuple(sorted(edge)) for edge in edges}
    level_groups = defaultdict(list)
    for vertex in vertices:
        level_groups[levels[vertex]].append(vertex)

    for level in sorted(level_groups):
        group = sorted(level_groups[level], key=vertex_sort_key)
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                edge = tuple(sorted((group[i], group[j])))
                if edge not in existing:
                    return edge
    return None


# Controlled rejection diagnostics
def run_failure_mode_analysis(
    graph_sizes=None,
    runs_per_size=None
):
    if graph_sizes is None:
        graph_sizes = FAILURE_GRAPH_SIZES
    if runs_per_size is None:
        runs_per_size = FAILURE_RUNS_PER_SIZE

    print('\n' + '=' * 90)
    print('CONTROLLED FAILURE-MODE ANALYSIS')
    print('=' * 90)

    rows = []
    large_eta = 2.5 * max(ETA_VALUES)

    for n_vertices in graph_sizes:
        for run_id in range(1, runs_per_size + 1):
            refresh_plot_windows()
            seed = (
                BASE_SEED
                + 6_000_000
                + n_vertices * 10_000
                + run_id
            )
            vertices, edges, levels, root = generate_graph_for_vertex_size(
                n_vertices=n_vertices,
                seed=seed,
                min_levels=MIN_LEVELS,
                max_levels=MAX_LEVELS,
                extra_edge_probability=EXTRA_EDGE_PROBABILITY
            )
            stats = compute_level_statistics(
                vertices=vertices,
                edges=edges,
                levels=levels
            )
            k = stats['k']
            m_star = stats['m_star']


            M_low = max(1, m_star - 1)
            low_sample = run_fixed_graph_realization(
                vertices=vertices,
                edges=edges,
                levels=levels,
                seed=seed,
                M=M_low,
                edge_candidate_mode='all_overlap'
            )
            rows.append(
                {
                    '|V|': n_vertices,
                    'run': run_id,
                    'seed': seed,
                    'failure_mode': 'M_below_m_star_all_overlap',
                    'violated_condition': 'M < m_star',
                    'condition_violated': bool(M_low < m_star),
                    'pipeline_attempted': True,
                    'pipeline_failed': bool(
                        not low_sample['realization_success']
                    ),
                    'isomorphic': low_sample['isomorphic'] if low_sample['nerve_constructed'] else np.nan,
                    'k': k,
                    'm_star': m_star,
                    'M': M_low,
                    'D': low_sample['D_final'],
                    'rho': low_sample['rho'],
                    'eta': low_sample['eta'],
                    'separation_margin': low_sample['Expanded_margin'],
                    'failure_stage': low_sample['failure_stage'],
                    'observed_consequence': (
                        low_sample['error']
                        if low_sample['error']
                        else (
                            'Realization remained successful below the '
                            'sufficient sample bound.'
                            if low_sample['realization_success']
                            else 'Realization failed below the sufficient bound.'
                        )
                    ),
                    'theoretical_explanation': (
                        'Corollary 1 is sufficient rather than necessary; '
                        'below-threshold success may still occur, while failure '
                        'does not contradict the theorem.'
                    )
                }
            )

            low_boundary = run_fixed_graph_realization(
                vertices=vertices, edges=edges, levels=levels, seed=seed,
                M=M_low, edge_candidate_mode='boundary_packet'
            )
            boundary_record = rows[-1].copy()
            boundary_record.update({
                'failure_mode': 'M_below_m_star_boundary_packet',
                'pipeline_failed': not low_boundary['realization_success'],
                'isomorphic': low_boundary['isomorphic'] if low_boundary['nerve_constructed'] else np.nan,
                'D': low_boundary['D_final'], 'rho': low_boundary['rho'],
                'eta': low_boundary['eta'], 'separation_margin': low_boundary['Expanded_margin'],
                'failure_stage': low_boundary['failure_stage'],
                'observed_consequence': low_boundary['error'] or 'Nerve constructed.',
                'theoretical_explanation': 'Designated boundary-packet witnesses are restricted to M candidates per overlap.'
            })
            rows.append(boundary_record)


            canonical_result = run_canonical_search(
                k=k,
                D0=D0,
                delta_D=DELTA_D,
                max_outer_iterations=MAX_OUTER_ITERATIONS,
                em_tolerance=EM_TOLERANCE,
                em_max_iterations=EM_MAX_ITERATIONS,
                random_state=seed
            )
            fixed_rho = large_eta * canonical_result['D']
            large_rho = run_fixed_graph_realization(
                vertices=vertices,
                edges=edges,
                levels=levels,
                seed=seed,
                M=m_star,
                fixed_rho=fixed_rho,
                edge_candidate_mode='boundary_packet'
            )
            rows.append(
                {
                    '|V|': n_vertices,
                    'run': run_id,
                    'seed': seed,
                    'failure_mode': 'rho_too_large',
                    'violated_condition': (
                        'rho not sufficiently small for local packet stability'
                    ),
                    'condition_violated': True,
                    'pipeline_attempted': True,
                    'pipeline_failed': bool(
                        not large_rho['realization_success']
                    ),
                    'isomorphic': large_rho['isomorphic'] if large_rho['nerve_constructed'] else np.nan,
                    'k': k,
                    'm_star': m_star,
                    'M': m_star,
                    'D': large_rho['D_final'],
                    'rho': fixed_rho,
                    'eta': large_eta,
                    'separation_margin': large_rho['Expanded_margin'],
                    'failure_stage': large_rho['failure_stage'],
                    'observed_consequence': (
                        large_rho['error']
                        if large_rho['error']
                        else (
                            'The construction still remained feasible at this '
                            'deliberately enlarged perturbation.'
                            if large_rho['realization_success']
                            else 'The enlarged perturbation broke the construction.'
                        )
                    ),
                    'theoretical_explanation': (
                        'Theorem 2 only guarantees preservation for '
                        'sufficiently small rho; no universal numerical '
                        'threshold is claimed.'
                    )
                }
            )


            fixed_D_result = evaluate_canonical_at_fixed_D(
                k=k,
                D=D0_GRID[0],
                random_state=seed
            )
            d_condition_failed = bool(
                not fixed_D_result['EM_converged']
                or fixed_D_result['P_sep'] <= fixed_D_result['P_bd']
                or not fixed_D_result['Z_order_valid']
            )
            rows.append(
                {
                    '|V|': n_vertices,
                    'run': run_id,
                    'seed': seed,
                    'failure_mode': 'D_not_large_enough',
                    'violated_condition': 'P_sep > P_bd',
                    'condition_violated': d_condition_failed,
                    'pipeline_attempted': False,
                    'pipeline_failed': d_condition_failed,
                    'isomorphic': np.nan,
                    'k': k,
                    'm_star': m_star,
                    'M': m_star,
                    'D': D0_GRID[0],
                    'rho': np.nan,
                    'eta': np.nan,
                    'separation_margin': fixed_D_result['margin'],
                    'failure_stage': (
                        'canonical_separation'
                        if d_condition_failed
                        else ''
                    ),
                    'observed_consequence': (
                        'P_sep <= P_bd or Z ordering invalid at the fixed D.'
                        if d_condition_failed
                        else 'The fixed D already satisfied the separation condition.'
                    ),
                    'theoretical_explanation': (
                        'Theorem 2 guarantees eventual feasibility for '
                        'sufficiently large D, not for every initial D.'
                    )
                }
            )


            baseline_expanded = build_feasible_expanded_projection(
                canonical_result=canonical_result,
                M=m_star,
                initial_rho=INITIAL_RHO,
                rho_shrink_factor=RHO_SHRINK_FACTOR,
                max_rho_attempts=MAX_RHO_ATTEMPTS,
                em_tolerance=EM_TOLERANCE,
                em_max_iterations=EM_MAX_ITERATIONS,
                aqs_max_iterations=AQS_MAX_ITERATIONS,
                random_state=seed
            )
            invalid_nY = 3 * k * m_star - 1
            nondivisible_error = ''
            try:
                generate_synthetic_dataset_Y(
                    n_Y=invalid_nY,
                    dim=DIM,
                    projection_df=baseline_expanded['projection_df'],
                    seed=seed
                )
            except Exception as error:
                nondivisible_error = str(error)

            rows.append(
                {
                    '|V|': n_vertices,
                    'run': run_id,
                    'seed': seed,
                    'failure_mode': 'sample_size_not_divisible_by_3k',
                    'violated_condition': '|Y| = 3kM for integer M',
                    'condition_violated': True,
                    'pipeline_attempted': True,
                    'pipeline_failed': bool(nondivisible_error),
                    'isomorphic': np.nan,
                    'k': k,
                    'm_star': m_star,
                    'M': np.nan,
                    'D': canonical_result['D'],
                    'rho': baseline_expanded['rho'],
                    'eta': (
                        baseline_expanded['rho'] / canonical_result['D']
                    ),
                    'separation_margin': (
                        baseline_expanded['P_sep']
                        - baseline_expanded['P_bd']
                    ),
                    'failure_stage': (
                        'dataset_and_filter' if nondivisible_error else ''
                    ),
                    'observed_consequence': (
                        nondivisible_error
                        if nondivisible_error
                        else 'No failure was triggered.'
                    ),
                    'theoretical_explanation': (
                        'The balanced three-packet implementation requires '
                        'exactly 3kM projected values to construct the bijection '
                        'between Y and X.'
                    )
                }
            )


            added_edge = make_non_bipartite_same_level_edge(
                vertices=vertices,
                edges=edges,
                levels=levels
            )
            nonbipartite_error = ''
            if added_edge is not None:
                modified_edges = sorted(
                    set(tuple(sorted(edge)) for edge in edges)
                    | {tuple(sorted(added_edge))}
                )
                try:
                    compute_level_statistics(
                        vertices=vertices,
                        edges=modified_edges,
                        levels=levels
                    )
                except Exception as error:
                    nonbipartite_error = str(error)
            else:
                modified_edges = edges
                nonbipartite_error = (
                    'No pair of same-level vertices found to create '
                    'illustrative non-bipartite target.'
                )

            rows.append(
                {
                    '|V|': n_vertices,
                    'run': run_id,
                    'seed': seed,
                    'failure_mode': 'non_bipartite_out_of_scope',
                    'violated_condition': (
                        'every target edge joins consecutive BFS levels'
                    ),
                    'condition_violated': bool(added_edge is not None),
                    'pipeline_attempted': True,
                    'pipeline_failed': bool(nonbipartite_error),
                    'isomorphic': np.nan,
                    'k': k,
                    'm_star': m_star,
                    'M': m_star,
                    'D': np.nan,
                    'rho': np.nan,
                    'eta': np.nan,
                    'separation_margin': np.nan,
                    'failure_stage': 'graph_stratification',
                    'observed_consequence': nonbipartite_error,
                    'theoretical_explanation': (
                        'This is outside the scope of the current BFS-based '
                        'strictly consecutive construction; it is not an '
                        'impossibility statement for D-Mapper in general.'
                    )
                }
            )

    raw_df = pd.DataFrame(rows)

    if raw_df.empty:
        summary_df = pd.DataFrame()
    else:
        summary_df = (
            raw_df
            .groupby(
                [
                    'failure_mode',
                    'violated_condition',
                    'theoretical_explanation'
                ],
                dropna=False
            )
            .agg(
                runs=('run', 'count'),
                nerves_constructed=('isomorphic', 'count'),
                isomorphic_nerves=('isomorphic', lambda x: int(x.dropna().sum())),
                condition_violation_rate=('condition_violated', 'mean'),
                pipeline_failure_rate=('pipeline_failed', 'mean'),
                isomorphism_rate=(
                    'isomorphic',
                    lambda x: x.dropna().mean() if x.notna().any() else np.nan
                ),
                median_margin=('separation_margin', 'median'),
                dominant_failure_stage=(
                    'failure_stage',
                    lambda x: (
                        x[x.astype(str).str.len() > 0].mode().iloc[0]
                        if not x[x.astype(str).str.len() > 0].empty
                        else ''
                    )
                )
            )
            .reset_index()
        )
        summary_df['condition_violation_rate_percent'] = (
            100.0 * summary_df['condition_violation_rate']
        )
        summary_df['pipeline_failure_rate_percent'] = (
            100.0 * summary_df['pipeline_failure_rate']
        )
        summary_df['isomorphism_rate_percent'] = (
            100.0 * summary_df['isomorphism_rate']
        )

    raw_df.groupby(['failure_mode', 'failure_stage'], dropna=False).size().rename('runs').reset_index().to_csv('failure_modes_stage_counts.csv', index=False)
    raw_df.to_csv(
        'failure_modes_raw.csv',
        index=False
    )
    summary_df.to_csv(
        'failure_modes_summary.csv',
        index=False
    )
    show_dataframe(
        'FAILURE-MODE SUMMARY',
        summary_df
    )

    return {'raw': raw_df, 'summary': summary_df}


# Paired two-part/BFS experiment
def two_part_levels(vertices, edges):
    graph = nx.Graph()
    graph.add_nodes_from(vertices)
    graph.add_edges_from(edges)
    if not nx.is_bipartite(graph):
        raise ValueError("Do thi dau vao khong phai do thi hai phia.")
    if graph.number_of_edges() == 0:
        raise ValueError("Benchmark nay chi xu ly do thi co it nhat mot canh.")
    colors = nx.bipartite.color(graph)
    first = vertices[0]
    first_color = colors[first]
    levels = {vertex: (1 if colors[vertex] == first_color else 2)
              for vertex in vertices}
    assert set(levels.values()) == {1, 2}
    assert all(abs(levels[u] - levels[v]) == 1 for u, v in edges)
    return levels


def min_budget_bfs_levels(vertices, edges):
    candidates = []
    for root in sorted(vertices, key=vertex_sort_key):
        levels = bfs_levels(vertices, edges, root)
        if len(levels) != len(vertices):
            continue
        k = max(levels.values())
        if not (MIN_LEVELS <= k <= MAX_LEVELS):
            continue
        stats = compute_level_statistics(vertices, edges, levels)
        candidates.append((3 * k * stats["m_star"], vertex_sort_key(root), root, levels))
    if not candidates:
        raise RuntimeError("Khong co root BFS thoa gioi han levels cua baseline.")
    _, _, root, levels = min(candidates, key=lambda value: (value[0], value[1]))
    return root, levels, len(candidates)


def cost_stats(vertices, edges, levels):
    stats = compute_level_statistics(vertices, edges, levels)
    return stats, 3 * stats["k"] * stats["m_star"]


def run_paired_realization(vertices, edges, levels, seed, graph_id, size, method, root):
    stats, budget = cost_stats(vertices, edges, levels)
    result = run_fixed_graph_realization(
        vertices=vertices,
        edges=edges,
        levels=levels,
        seed=seed,
        M=stats["m_star"],
        edge_candidate_mode="boundary_packet",
    )
    error = str(result.get("error", ""))
    if error:
        outcome = "pipeline_rejected"
    elif result.get("isomorphic", False):
        outcome = "realized"
    else:
        outcome = "nerve_nonisomorphic"
    return {
        "|V|": size,
        "graph_id": graph_id,
        "graph_seed": seed,
        "method": method,
        "selected_root": str(root),
        "k": stats["k"],
        "|E|": len(edges),
        "part_1_size": sum(level == 1 for level in levels.values()),
        "part_2_size": sum(level == 2 for level in levels.values()) if stats["k"] == 2 else np.nan,
        "n_max": stats["n_max"],
        "ell_max": stats["ell_max"],
        "m_star": stats["m_star"],
        "M": result["M"],
        "sample_budget_C": budget,
        "|Y|": result["|Y|"],
        "D_final": result["D_final"],
        "CanonicalSearch_iterations": result["CanonicalSearch_iterations"],
        "rho": result["rho"],
        "Expanded_margin": result["Expanded_margin"],
        "AQS_p": result["AQS_p"],
        "AQS_iterations": result["AQS_iterations"],
        "edge_capacity_deficit": result["edge_capacity_deficit"],
        "exclusive_capacity_deficit": result["exclusive_capacity_deficit"],
        "isomorphic": bool(result["isomorphic"]),
        "realization_success": bool(result["realization_success"]),
        "outcome": outcome,
        "failure_stage": result["failure_stage"],
        "error": error,
        "realization_runtime_seconds": result["runtime_seconds"],
    }


def build_paired_records(raw):
    keys = ["|V|", "graph_id", "graph_seed"]
    pairs = raw.pivot(index=keys, columns="method",
                      values=["sample_budget_C", "realization_runtime_seconds",
                              "isomorphic", "Expanded_margin", "D_final", "AQS_p"])
    pairs.columns = [f"{metric}__{method}" for metric, method in pairs.columns]
    pairs = pairs.reset_index()
    c2 = pairs["sample_budget_C__two_part"]
    cb = pairs["sample_budget_C__bfs_original"]
    cm = pairs["sample_budget_C__bfs_min_budget"]
    pairs["budget_ratio_original_over_two_part"] = cb / c2
    pairs["budget_ratio_min_bfs_over_two_part"] = cm / c2
    pairs["budget_saved_by_original_bfs"] = c2 - cb
    pairs["budget_saved_by_min_bfs"] = c2 - cm
    pairs["original_bfs_cheaper_than_two_part"] = cb < c2
    pairs["min_bfs_cheaper_than_two_part"] = cm < c2
    pairs["runtime_ratio_original_over_two_part"] = (
        pairs["realization_runtime_seconds__bfs_original"] /
        pairs["realization_runtime_seconds__two_part"]
    )
    pairs["runtime_ratio_min_bfs_over_two_part"] = (
        pairs["realization_runtime_seconds__bfs_min_budget"] /
        pairs["realization_runtime_seconds__two_part"]
    )
    return pairs


def summarize_paired_comparison(raw, paired):
    summary = (
        raw.groupby(["|V|", "method"], sort=True)
        .agg(
            trials=("graph_id", "size"),
            successes=("isomorphic", "sum"),
            success_rate=("isomorphic", "mean"),
            mean_k=("k", "mean"),
            median_k=("k", "median"),
            median_budget=("sample_budget_C", "median"),
            mean_budget=("sample_budget_C", "mean"),
            median_D=("D_final", "median"),
            median_margin=("Expanded_margin", "median"),
            median_AQS_p=("AQS_p", "median"),
            median_runtime_seconds=("realization_runtime_seconds", "median"),
            pipeline_rejections=("outcome", lambda s: int((s == "pipeline_rejected").sum())),
            wrong_nerves=("outcome", lambda s: int((s == "nerve_nonisomorphic").sum())),
        )
        .reset_index()
    )
    summary["success_rate_percent"] = 100 * summary["success_rate"]
    compare = (
        paired.groupby("|V|")
        .agg(
            graphs=("graph_id", "size"),
            median_cost_ratio_bfs_original=("budget_ratio_original_over_two_part", "median"),
            median_cost_ratio_bfs_min=("budget_ratio_min_bfs_over_two_part", "median"),
            bfs_original_cheaper_rate=("original_bfs_cheaper_than_two_part", "mean"),
            bfs_min_cheaper_rate=("min_bfs_cheaper_than_two_part", "mean"),
            median_runtime_ratio_bfs_original=("runtime_ratio_original_over_two_part", "median"),
            median_runtime_ratio_bfs_min=("runtime_ratio_min_bfs_over_two_part", "median"),
        )
        .reset_index()
    )
    compare["bfs_original_cheaper_percent"] = 100 * compare["bfs_original_cheaper_rate"]
    compare["bfs_min_cheaper_percent"] = 100 * compare["bfs_min_cheaper_rate"]
    return summary, compare


def plot_paired_comparison(paired, summary, outdir):
    if paired.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    xs = sorted(paired["|V|"].unique())
    grouped = [paired.loc[paired["|V|"] == n, "budget_ratio_original_over_two_part"].to_numpy(dtype=float)
               for n in xs]

    ax.boxplot(grouped, tick_labels=[str(n) for n in xs])
    ax.axhline(1, linestyle="--", linewidth=1)
    ax.set_xlabel("Number of target vertices |V|")
    ax.set_ylabel("Budget ratio: BFS original / two-part")
    fig.tight_layout()
    fig.savefig(outdir / "stratification_budget_ratio_boxplot.png", dpi=250, bbox_inches="tight")
    show_plot_nonblocking(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for method, group in summary.groupby("method"):
        group = group.sort_values("|V|")
        ax.plot(group["|V|"], group["median_runtime_seconds"], marker="o", label=method)
    ax.set_xlabel("Number of target vertices |V|")
    ax.set_ylabel("Median realization runtime (s)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "stratification_runtime_by_method.png", dpi=250, bbox_inches="tight")
    show_plot_nonblocking(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for method, group in summary.groupby("method"):
        group = group.sort_values("|V|")
        ax.plot(group["|V|"], group["success_rate_percent"], marker="o", label=method)
    ax.set_ylim(-2, 102)
    ax.set_xlabel("Number of target vertices |V|")
    ax.set_ylabel("Graph realization success (%)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "stratification_success_rate_by_method.png", dpi=250, bbox_inches="tight")
    show_plot_nonblocking(fig)


def run_two_part_comparison(graph_sizes=(20, 60, 100), graphs_per_size=10):
    output = Path("stratification")
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    metadata = {
        "core_file": Path(__file__).name,
        "graph_sizes": graph_sizes,
        "graphs_per_size": graphs_per_size,
        "base_seed": BASE_SEED,
        "graph_seed_formula": "BASE_SEED + 4000000 + n_vertices*10000 + graph_id ",
        "paired_target": True,
        "method_definitions": {
            "two_part": "deterministic bipartition with k=2",
            "bfs_original": "BFS root returned by original graph generator",
            "bfs_min_budget": "lowest 3*k*m_star over roots with MIN_LEVELS<=k<=MAX_LEVELS",
        },
        "sample_rule": "M=m_star for each method; N=3*k*M (datasets have different sizes)",
        "runtime_scope": "run_fixed_graph_realization(); excludes graph generation and BFS root search",
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "networkx": nx.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "matplotlib": __import__("matplotlib").__version__,
    }
    with (output / "stratification_protocol.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    start = time.perf_counter()
    for size in graph_sizes:
        for gid in range(1, graphs_per_size + 1):
            graph_seed = BASE_SEED + 4_000_000 + size * 10_000 + gid
            vertices, edges, original_levels, original_root = generate_graph_for_vertex_size(
                n_vertices=size,
                seed=graph_seed,
                min_levels=MIN_LEVELS,
                max_levels=MAX_LEVELS,
                extra_edge_probability=EXTRA_EDGE_PROBABILITY,
            )
            two_levels = two_part_levels(vertices, edges)
            best_root, best_levels, admissible_count = min_budget_bfs_levels( vertices, edges)
            methods = [
                ("two_part", two_levels, "bipartition"),
                ("bfs_original", original_levels, original_root),
                ("bfs_min_budget", best_levels, best_root),
            ]
            for method, levels, root in methods:
                row = run_paired_realization( vertices, edges, levels, graph_seed, gid, size, method, root)
                row["admissible_bfs_roots"] = admissible_count
                rows.append(row)
                print(
                    f"|V|={size:3d} graph={gid:02d}/{graphs_per_size:02d} "
                    f"method={method:14s} k={row['k']:2d} budget={row['sample_budget_C']:5d} "
                    f"margin={row['Expanded_margin']:.4g} "
                    f"success={str(row['isomorphic']):5s} "
                    f"runtime={row['realization_runtime_seconds']:.3f}s "
                    f"stage={row['failure_stage'] or 'ok'}",
                    flush=True,
                )
            refresh_plot_windows()

    raw = pd.DataFrame(rows)
    paired = build_paired_records(raw)
    summary, compare = summarize_paired_comparison(raw, paired)
    raw.to_csv(output / "stratification_paired_raw.csv", index=False)
    paired.to_csv(output / "stratification_graph_pairs.csv", index=False)
    summary.to_csv(output / "stratification_summary_by_size_method.csv", index=False)
    compare.to_csv(output / "stratification_budget_comparison_summary.csv", index=False)
    plot_paired_comparison(paired, summary, output)
    print("\n=== SUMMARY BY METHOD ===")
    print(summary[["|V|", "method", "trials", "successes", "success_rate_percent",
                   "median_budget", "median_margin", "median_runtime_seconds"]].to_string(index=False))
    print("\n=== PAIRED BUDGET RATIOS ===")
    print(compare[["|V|", "graphs", "median_cost_ratio_bfs_original",
                   "median_cost_ratio_bfs_min", "bfs_original_cheaper_percent"]].to_string(index=False))
    print(f"\nWrote results to: {output}")
    print(f"Driver runtime (including selection and plots): {time.perf_counter()-start:.2f}s")

    return summary, compare


# Reproducibility metadata
def file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def system_memory_bytes():
    if os.name == 'nt':
        import ctypes
        value = ctypes.c_ulonglong()
        if ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(value)):
            return value.value * 1024
    elif hasattr(os, 'sysconf'):
        try:
            return os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')
        except (ValueError, OSError):
            pass
    return None


def write_reproducibility_manifest(experiment, smoke=False):
    packages = {}
    for name in ('numpy', 'pandas', 'scipy', 'scikit-learn', 'networkx', 'matplotlib', 'threadpoolctl'):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    source = Path(__file__).resolve()
    paths = sorted(Path.cwd().rglob('*.csv'))
    manifest = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'experiment': experiment, 'smoke': smoke,
        'python': platform.python_version(), 'os': platform.system(),
        'os_release': platform.release(), 'architecture': platform.machine(),
        'processor': platform.processor(), 'logical_cpu_count': os.cpu_count(),
        'memory_bytes': system_memory_bytes(), 'package_versions': packages,
        'source': {'name': source.name, 'sha256': file_sha256(source)},
        'protocol': {'base_seed': BASE_SEED, 'D0': D0, 'delta_D': DELTA_D,
                     'em_tolerance': EM_TOLERANCE, 'em_max_iterations': EM_MAX_ITERATIONS,
                     'reg_covar': REG_COVAR, 'max_outer_iterations': MAX_OUTER_ITERATIONS,
                     'aqs_max_iterations': AQS_MAX_ITERATIONS, 'initial_rho': INITIAL_RHO,
                     'rho_shrink_factor': RHO_SHRINK_FACTOR, 'max_rho_attempts': MAX_RHO_ATTEMPTS,
                     'witness_policy': 'historical protocol; capacity deficits are diagnostics'},
        'files': [{'name': p.relative_to(Path.cwd()).as_posix(), 'bytes': p.stat().st_size,
                   'sha256': file_sha256(p)} for p in paths]
    }
    Path('dmapper_reproducibility_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')


# Command-line entry point
def run_disconnected_targets(graph_sizes=(20, 60, 100), graphs_per_size=10):
    """Disconnected bipartite targets: 2-3 components plus 2-4 isolated vertices (placed in L1)."""
    rows = []
    for total in graph_sizes:
        for graph_id in range(graphs_per_size):
            seed = BASE_SEED + 6_000_000 + total * 10_000 + graph_id
            rng = random.Random(seed)
            n_components = 2 + graph_id % 2
            n_isolated = rng.randint(2, 4)
            remaining = total - n_isolated
            sizes = [remaining // n_components] * n_components
            sizes[0] += remaining - sum(sizes)

            vertices, edges, levels = [], [], {}
            for component, size in enumerate(sizes):
                v, e, component_levels, _ = generate_graph_for_vertex_size(
                    size, seed=seed + component, max_levels=min(MAX_LEVELS, size)
                )
                names = {x: f'v{len(vertices) + i + 1}' for i, x in enumerate(v)}
                vertices += [names[x] for x in v]
                edges += [tuple(sorted((names[a], names[b]))) for a, b in e]
                levels.update({names[x]: component_levels[x] for x in v})
            for _ in range(n_isolated):
                isolated = f'v{len(vertices) + 1}'
                vertices.append(isolated)
                levels[isolated] = 1

            result = run_fixed_graph_realization(vertices, sorted(edges), levels, seed)
            rows.append({'|V|': total, 'graph_id': graph_id, 'graph_seed': seed,
                         'components': n_components, 'isolated_vertices': n_isolated, **result})
            print(f"|V|={total} graph={graph_id + 1}/{graphs_per_size} success={result['realization_success']}")

    records = pd.DataFrame(rows)
    records.to_csv('disconnected_targets_raw.csv', index=False)
    return records


def main():
    global RUN_IRIS_EXPERIMENT, RUN_SAMPLE_SIZE, RUN_PERTURBATION_ROBUSTNESS
    global RUN_FINITE_BEHAVIOR, RUN_FAILURE_MODE_ANALYSIS
    parser = argparse.ArgumentParser(description='D-Mapper graph realization experiments')
    parser.add_argument('--experiment', choices=['all', 'baseline', 'sample-size', 'perturbation', 'two-part', 'finite', 'iris', 'failure', 'disconnected', 'manifest'], default='all')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--baseline-csv', type=Path, help='Existing raw baseline CSV for the finite analysis')
    parser.add_argument('--headless', action='store_true', help='Save figures without opening windows')
    args = parser.parse_args()
    baseline_csv = args.baseline_csv.resolve() if args.baseline_csv else None
    suffix = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output = (args.output_dir or Path(__file__).resolve().parent / f'dmapper_results_{suffix}').resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.chdir(output)
    experiment = args.experiment
    try:
        if experiment == 'all':
            run_reference_suite()
            run_two_part_comparison()
            run_disconnected_targets()
        elif experiment == 'baseline':
            RUN_IRIS_EXPERIMENT = RUN_SAMPLE_SIZE = RUN_PERTURBATION_ROBUSTNESS = False
            RUN_FINITE_BEHAVIOR = RUN_FAILURE_MODE_ANALYSIS = False
            run_reference_suite()
        elif experiment == 'sample-size':
            run_sample_size_stress_test()
        elif experiment == 'perturbation':
            run_perturbation_robustness()
        elif experiment == 'two-part':
            run_two_part_comparison()
        elif experiment == 'finite':
            if baseline_csv is None:
                parser.error('--baseline-csv is required for the finite analysis.')
            run_finite_behavior_analysis(pd.read_csv(baseline_csv))
        elif experiment == 'disconnected':
            run_disconnected_targets()
        elif experiment == 'iris':
            run_iris_feasibility_experiment()
        elif experiment == 'failure':
            run_failure_mode_analysis()
    finally:
        write_reproducibility_manifest(experiment, False)
        print(f'Results directory: {output}')
    if PLOT_KEEP_WINDOWS_OPEN and matplotlib.get_backend().lower() != 'agg' and plt.get_fignums():
        plt.ioff()
        plt.show(block=True)


if __name__ == '__main__':
    main()

from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter

import numpy as np

from problems.tsp.objective import TOL, objective


def canonical(tour):
    """Choose one orientation and rotation for a tour [N], starting at its smallest node ID."""
    tour = np.asarray(tour)
    zero = int(np.argmin(tour))
    forward = np.roll(tour, -zero)
    return forward if forward[1] < forward[-1] else np.roll(forward[::-1], 1)


def feasible(tour):
    """Check that a tour [N] is a permutation of the N node IDs."""
    return np.array_equal(np.sort(tour), np.arange(len(tour)))


def edge_pairs(tour):
    """Return the N undirected incumbent edges [N,2], sorting IDs within each edge."""
    return np.sort(np.stack([tour, np.roll(tour, -1)], axis=1), axis=1)


def edge_set(tour):
    """Build an undirected edge set for overlap and feasibility diagnostics."""
    return set(map(tuple, edge_pairs(tour).tolist()))


def nearest_neighbor(d, start):
    """Construct an int64 tour [N] from raw distances [N,N] and a fixed starting node."""
    n = len(d)
    visited = np.zeros(n, bool)
    tour = np.empty(n, np.int64)
    tour[0] = start
    for t in range(1, n):
        visited[tour[t - 1]] = True
        tour[t] = np.argmin(np.where(visited, np.inf, d[tour[t - 1]]))
    return tour


@lru_cache(maxsize=16)
def legal_cuts(n):
    """Cache two equally long arrays of non-adjacent cyclic edge indices for exact 2-opt scans."""
    i, j = np.triu_indices(n, k=2)
    ok = (i != 0) | (j != n - 1)
    return i[ok], j[ok]


def reverse_between(tour, i, j):
    """Return the tour after reversing the segment between two legal edge cuts."""
    new = tour.copy()
    new[i + 1 : j + 1] = tour[i + 1 : j + 1][::-1]
    return new


def two_opt(tour, d, cap, *, verify=False, deadline=float("inf"), ledger=None):
    """Best improvement. A capped tour is certified only by a complete extra scan."""
    tour = tour.copy()
    i, j = legal_cuts(len(tour))
    moves = checks = 0
    certified = False
    while moves < cap or verify:
        if perf_counter() >= deadline:
            break
        successor = np.roll(tour, -1)
        # Materialize edge-to-edge deltas with contiguous rows for the NumPy backend.
        crossed = d[tour[:, None], tour] + d[successor[:, None], successor]
        old_edges = d[tour, successor]
        deltas = (crossed - old_edges[:, None] - old_edges)[i, j]
        checks += len(i)
        best = int(np.argmin(deltas))
        if perf_counter() >= deadline:
            break
        if deltas[best] >= -TOL:
            certified = True
            break
        if moves == cap:
            break
        tour = reverse_between(tour, i[best], j[best])
        moves += 1
    if ledger is not None:
        ledger.delta_checks += checks
        ledger.accepted_2opt_moves += moves
    return OptResult(
        tour,
        objective(d, tour, ledger),
        moves,
        checks,
        certified,
        perf_counter() <= deadline,
    )


@dataclass
class OptResult:
    tour: np.ndarray
    cost: float
    moves: int
    checks: int
    local_opt: bool
    completed: bool


def random_two_opt(tour, rng):
    """Uniformly sample one legal 2-opt perturbation of the parent tour [N]."""
    i, j = legal_cuts(len(tour))
    k = rng.integers(len(i))
    return reverse_between(tour, i[k], j[k])


def segments(tour, cuts):
    """Each cut index identifies the edge from that position to its successor."""
    cuts = np.sort(cuts)
    rotated = np.roll(tour, -int(cuts[0]) - 1)
    return np.split(rotated, cuts[1:] - cuts[0])


def double_bridge(tour, rng):
    """Reorder four path segments cut at disjoint edges of the parent [N]."""
    n = len(tour)
    if n < 8:
        raise ValueError("four disjoint edges require N >= 8")
    while True:
        cuts = np.sort(rng.choice(n, 4, replace=False))
        if np.min(np.diff(np.r_[cuts, cuts[0] + n])) >= 2:
            a, b, c, d = segments(tour, cuts)
            return np.concatenate((a, d, c, b))


def random_repair(tour, rng, k):
    """Join k preserved paths in random orientations and order into one feasible tour [N]."""
    parts = segments(tour, rng.choice(len(tour), k, replace=False))
    return np.concatenate(
        [parts[i][:: rng.choice([-1, 1])] for i in rng.permutation(k)]
    )

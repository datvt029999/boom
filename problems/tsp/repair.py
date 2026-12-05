from dataclasses import dataclass
from itertools import combinations

import numpy as np

from problems.tsp.feasibility import PathForest
from problems.tsp.operators import edge_pairs, edge_set


@dataclass
class RepairResult:
    tour: np.ndarray
    cuts: tuple
    added: list
    queries: int
    unique_scores: int


def local_repair(parent, parent_pairs, parent_scores, score_endpoints, k=6):
    """Cut k low-scoring parent edges and score only free endpoint pairs [P,2]; preserve uncut edges and close one tour."""
    n = len(parent)
    if not 2 <= k < n or not np.isfinite(parent_scores).all():
        raise ValueError("invalid cut size or parent scores")
    order = np.lexsort((parent_pairs[:, 1], parent_pairs[:, 0], parent_scores))
    cuts = tuple(sorted(map(tuple, parent_pairs[order[:k]].tolist())))
    retained = set(map(tuple, parent_pairs[order[k:]].tolist()))
    forest = PathForest(n)
    for i, j in retained:
        if not forest.join(i, j):
            raise RuntimeError("incumbent is not one cycle")
    free = [i for i, links in enumerate(forest.adj) if len(links) < 2]
    pairs = np.asarray([p for p in combinations(free, 2) if p not in retained])
    tour, added = forest.complete(pairs, score_endpoints(pairs))
    if not retained.issubset(edge_set(tour)):
        raise RuntimeError("lost an uncut edge")
    unique = len(set(map(tuple, pairs.tolist())).union(retained, cuts))
    return RepairResult(tour, cuts, added, n + len(pairs), unique)

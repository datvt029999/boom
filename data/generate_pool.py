from time import perf_counter

import numpy as np

from data.generate_instances import coordinates, stream
from problems.tsp.objective import distances, objective
from problems.tsp.operators import (
    canonical,
    double_bridge,
    feasible,
    nearest_neighbor,
    random_repair,
    random_two_opt,
    two_opt,
)


def make_anchor(d, slot, rng):
    """Construct a legacy quality-stratified tour [N] and report whether 2-opt certified local optimality."""
    if slot == 0:
        return rng.permutation(len(d)), False
    if slot == 1 or rng.integers(2):
        tour = nearest_neighbor(d, rng.integers(len(d)))
    else:
        tour = rng.permutation(len(d))
    if slot == 1:
        return tour, False
    result = two_opt(tour, d, (5, 20)[slot - 2] if slot < 4 else 500, verify=True)
    return result.tour, result.local_opt


def neighbor_pool(parent, d, count, rng_for_slot, deadline=float("inf"), attempts=None):
    """Return canonical tours [K,N], raw costs [K], validity [K] and operator IDs [K]."""
    n = len(parent)
    tours = np.tile(parent, (count, 1)).astype(np.int16)
    costs = np.full(count, objective(d, parent))
    valid = np.zeros(count, bool)
    kinds = np.repeat(np.arange(4, dtype=np.int8), count // 4)
    seen = {tuple(canonical(parent))}
    for j, kind in enumerate(kinds):
        rng = rng_for_slot(j)
        for _ in range(8):
            if attempts is not None:
                attempts[j] += 1
            if perf_counter() >= deadline:
                raise TimeoutError("offline pool deadline")
            if kind == 0:
                tour = random_two_opt(parent, rng)
            elif kind in (1, 2):
                tour = double_bridge(parent, rng)
            else:
                tour = random_repair(parent, rng, rng.integers(4, 7))
            if kind >= 2:
                result = two_opt(tour, d, 50, deadline=deadline)
                if not result.completed:
                    raise TimeoutError("offline refinement deadline")
                tour = result.tour
            tour = canonical(tour)
            if not feasible(tour):
                raise RuntimeError("infeasible offline neighbor")
            key = tuple(tour)
            if key not in seen:
                seen.add(key)
                tours[j], costs[j], valid[j] = tour, objective(d, tour), True
                break
    return tours, costs, valid, kinds


def instance_pool(seed, n, split, instance, deadline=float("inf"), *, smoke=False):
    """Build one independent instance with anchor [A,N] and neighbor [A,K,N] arrays."""
    p = coordinates(seed, n, split, instance)
    d = distances(p)
    anchors, flags, pools = [], [], []
    seen = set()
    slots = (0, 1, 2, 4) if smoke else range(8)
    attempts = np.zeros((len(slots), 16), dtype=np.int32)
    for row, slot in enumerate(slots):
        rng = stream(seed, n, split, instance, 1, slot)
        for _ in range(9):
            if smoke and slot >= 2:
                start = canonical(nearest_neighbor(d, rng.integers(n)))
                opt = two_opt(start, d, 10 if slot == 2 else 200, verify=True)
                tour, certified = opt.tour, opt.local_opt
            else:
                tour, certified = make_anchor(d, slot, rng)
            tour = canonical(tour)
            if tuple(tour) not in seen:
                break
        seen.add(tuple(tour))
        anchors.append(tour)
        flags.append(certified)
        pools.append(
            neighbor_pool(
                tour,
                d,
                16,
                lambda j: stream(seed, n, split, instance, 2, slot, j),
                deadline,
                attempts[row],
            )
        )
    neighbors, costs, valid, kinds = map(np.stack, zip(*pools))
    return dict(
        coords=p,
        anchors=np.asarray(anchors, np.int16),
        anchor_cost=np.asarray([objective(d, t) for t in anchors]),
        anchor_type=np.asarray(slots, dtype=np.int8),
        neighbor_attempts=attempts,
        anchor_local_opt=np.asarray(flags),
        neighbors=neighbors,
        neighbor_cost=costs,
        neighbor_valid=valid,
        neighbor_operator=kinds,
    )

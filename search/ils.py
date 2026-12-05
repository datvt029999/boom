import numpy as np

from problems.tsp.operators import double_bridge


def offspring(tour, count, seed, instance, generation):
    """All offspring perturb the same incumbent before any generation update."""
    rng = np.random.default_rng(
        np.random.SeedSequence([seed, instance, generation, 617])
    )
    return [double_bridge(tour, rng) for _ in range(count)]

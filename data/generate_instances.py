import numpy as np

SPLITS = {"train": 11, "val": 22, "test": 33}


def stream(seed, n, split, instance, *keys):
    return np.random.default_rng(
        np.random.SeedSequence([seed, n, SPLITS[split], instance, *keys])
    )


def coordinates(seed, n, split, instance):
    return stream(seed, n, split, instance, 0).random((n, 2))

import numpy as np

TOL = 1e-10


def distances(coords):
    p = np.asarray(coords, dtype=np.float64)
    return np.linalg.norm(p[..., :, None, :] - p[..., None, :, :], axis=-1)


def objective(d, tour, ledger=None):
    if ledger is not None:
        with ledger.stage("objective"):
            ledger.objective_calls += 1
            return float(d[tour, np.roll(tour, -1)].sum(dtype=np.float64))
    return float(d[tour, np.roll(tour, -1)].sum(dtype=np.float64))


def improving(candidate, incumbent):
    return candidate < incumbent - TOL

import numpy as np

TOL = 1e-10


def distances(coords):
    """Compute symmetric raw Euclidean distances [...,N,N] from float64 coordinates [...,N,2]."""
    p = np.asarray(coords, dtype=np.float64)
    return np.linalg.norm(p[..., :, None, :] - p[..., None, :, :], axis=-1)


def objective(d, tour, ledger=None):
    """Evaluate all N cyclic edges of a tour [N] against raw distances [N,N]; charge the optional ledger."""
    if ledger is not None:
        with ledger.stage("objective"):
            ledger.objective_calls += 1
            return float(d[tour, np.roll(tour, -1)].sum(dtype=np.float64))
    return float(d[tour, np.roll(tour, -1)].sum(dtype=np.float64))


def improving(candidate, incumbent):
    """Test a strict reduction in raw objective beyond the shared tolerance."""
    return candidate < incumbent - TOL

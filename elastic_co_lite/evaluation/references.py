import hashlib
import json
from pathlib import Path

import numpy as np

from problems.tsp.objective import distances, objective
from problems.tsp.operators import feasible


def verified_references(path, coords):
    """Optional frozen external reference manifest, in evaluation coordinate order."""
    rows = json.loads(Path(path).read_text())["instances"]
    if len(rows) != len(coords):
        raise ValueError("reference manifest size mismatch")
    costs = []
    for i, (r, p) in enumerate(zip(rows, coords)):
        if r.get("coords_sha256") != hashlib.sha256(p.tobytes()).hexdigest():
            raise ValueError(f"reference coordinates do not match instance {i}")
        for key in (
            "source",
            "version",
            "seed",
            "elapsed_seconds",
            "proven_optimal",
            "rounding",
        ):
            if key not in r:
                raise ValueError(f"reference {i} lacks {key}")
        tour = np.asarray(r["tour"])
        if (
            not np.issubdtype(tour.dtype, np.integer)
            or len(tour) != len(p)
            or not feasible(tour)
        ):
            raise ValueError(f"invalid reference tour {i}")
        cost = objective(distances(p), tour)
        if abs(cost - r["raw_cost"]) > 1e-9 or (r["rounding"] and r["proven_optimal"]):
            raise ValueError(f"reference objective/certificate mismatch {i}")
        costs.append(cost)
    return costs

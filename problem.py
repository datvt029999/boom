"""Euclidean TSP data, feasible 2-opt moves, initialization and exact closed-tour costs."""

from dataclasses import dataclass
import hashlib
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from utils.config import ROOT, require
from utils.logger import progress, stream

logger = logging.getLogger(__name__)


def pairs(n, device):
    """Return all n(n-3)/2 legal positional edge pairs [V,2], with no gradients."""
    # triu_indices [2,V+1] gives i<j-1. First/last edges also share a vertex.
    i, j = torch.triu_indices(n, n, offset=2, device=device)
    keep = (i != 0) | (j != n - 1)
    return torch.stack((i[keep], j[keep]), -1)


def pool(valid, batch, size, generator):
    """Draw distinct valid positional pairs independently per row, [B,M,2], discrete."""
    indices = [
        torch.randperm(len(valid), generator=generator, device=valid.device)[:size]
        for _ in range(batch)
    ]
    return valid[torch.stack(indices)]


def endpoints(tour, moves):
    """Gather node IDs a,b,c,d after cutting edges at i,j. Four integer [B,M], no gradients."""
    i, j = moves.unbind(-1)
    n = tour.size(-1)
    return tuple(tour.gather(1, index) for index in (i, (i + 1) % n, j, (j + 1) % n))


def apply_moves(tour, moves):
    """Reverse positions i+1..j from the same tour [B,n] for each [B,K,2] -> [B,K,n], discrete."""
    i, j = moves.unbind(-1)
    pos = torch.arange(tour.size(-1), device=tour.device)
    # Source position inside the reversed interval is i+1+j-pos [B,K,n].
    src = torch.where(
        (i[..., None] < pos) & (pos <= j[..., None]), i[..., None] + 1 + j[..., None] - pos, pos
    )
    return tour[:, None, :].expand_as(src).gather(-1, src)


def tour_cost(coords, tours):
    """Sum ||x[y_i]-x[y_(i+1)]|| over n. [B,n,2], [B,...,n] -> [B,...], gradients to x."""
    batch = torch.arange(len(coords), device=coords.device).view((-1,) + (1,) * (tours.ndim - 1))
    points = coords[batch, tours]  # [B,...,n,2], roll the city axis to include closure.
    return (points - points.roll(-1, -2)).norm(dim=-1).sum(-1)


def two_opt_delta_cost(coords, tour, moves):
    """Exact C(new)-C(old) = |ac|+|bd|-|ab|-|cd|. [B,n,2],[B,n],[B,M,2] -> [B,M], gradients to x."""
    batch = torch.arange(len(coords), device=coords.device)[:, None]
    a, b, c, d = (coords[batch, idx] for idx in endpoints(tour, moves))
    return (a - c).norm(dim=-1) + (b - d).norm(dim=-1) - (a - b).norm(dim=-1) - (c - d).norm(dim=-1)


def feasible(tours):
    """Check sorted city IDs equal 0..n-1, [B,...,n] -> boolean [B,...], discrete."""
    return (tours.sort(-1).values == torch.arange(tours.size(-1), device=tours.device)).all(-1)


@torch.no_grad()
def nearest(coords, start):
    """Build deterministic nearest-unvisited tours from [B,n,2] -> [B,n], ties use lowest ID."""
    b, n, _ = coords.shape
    distance = torch.cdist(coords, coords)  # [B,n,n], D[b,i,j]=||x_bi-x_bj||.
    rows = torch.arange(b, device=coords.device)
    visited = torch.zeros((b, n), dtype=torch.bool, device=coords.device)
    tour = torch.empty((b, n), dtype=torch.long, device=coords.device)
    tour[:, 0] = start
    for i in range(1, n):
        prev = tour[:, i - 1]
        visited[rows, prev] = True
        tour[:, i] = distance[rows, prev].masked_fill(visited, torch.inf).argmin(-1)
    return tour


def corrupt(base, counts, valid, generator):
    """Apply counts[b] random legal reversals per base tour [B,n] -> integer anchors [B,n]."""
    tours = base.clone()
    for step in range(int(counts.max())):
        idx = torch.randint(len(valid), (len(tours), 1), generator=generator, device=tours.device)
        proposal = apply_moves(tours, valid[idx])[:, 0]
        tours = torch.where((counts > step)[:, None], proposal, tours)
    return tours


def hashes(coords):
    """Hash the bytes of each coordinate array, independent of split labels and file metadata."""
    return [
        hashlib.sha256(row.contiguous().numpy().tobytes()).hexdigest()
        for row in coords.cpu().double()
    ]


@dataclass
class Split:
    """Coordinates [N,n,2], NN bases/anchors [N,n], stable IDs and coordinate fingerprints."""

    coords: torch.Tensor
    base: torch.Tensor
    tours: torch.Tensor
    ids: list
    fingerprints: list


def metadata(c, split):
    """Describe every setting affecting persisted coordinates and initial tours."""
    d = c.data
    return dict(
        version=2,
        split=split,
        seed=d.test_anchor_seed if split == "test" else getattr(c.experiment.seeds_data, split),
        size=getattr(d, split + "_size"),
        nodes=d.num_nodes,
        dim=d.coord_dim,
        dtype=c.experiment.dtype,
        low=d.coordinate_min,
        high=d.coordinate_max,
        start=d.nearest_neighbor_start_node,
        corruption=(
            getattr(d, split + "_corruption_counts")
            if split != "test"
            else [d.test_corruption_count]
        ),
    )


def anchors(c, split, coords):
    """Build NN and seeded corrupted tours on CPU. [N,n,2] -> two discrete [N,n] arrays."""
    spec = metadata(c, split)
    rng = stream(spec["seed"], "corruption")
    levels = torch.tensor(spec["corruption"])
    counts = levels[torch.randint(len(levels), (len(coords),), generator=rng)]
    valid = pairs(c.data.num_nodes, "cpu")
    bases = []
    for x in progress(coords.split(c.train.batch_size), c, f"{split} nearest-neighbor"):
        bases.append(nearest(x, spec["start"]))
    base = torch.cat(bases)
    return base, corrupt(base, counts, valid, rng)


def split_data(c, split, generate=False):
    """Load or create a named split. Test always reads the existing file in data/."""
    require(split in ("train", "val", "test"), "Unknown split")
    spec = metadata(c, split)
    path = (ROOT / getattr(c.data, split + "_filename")).resolve()
    if not path.exists():
        require(generate and split != "test", f"Missing {split} source {path}")
        rng = stream(spec["seed"], "coordinates")
        coords = torch.rand(spec["size"], spec["nodes"], spec["dim"], generator=rng)
        coords = spec["low"] + coords * (spec["high"] - spec["low"])
        base, tours = anchors(c, split, coords)
        ids = [f"{split}:{spec['seed']}:{i}" for i in range(len(coords))]
        path.parent.mkdir(parents=True, exist_ok=True)
        # Publish only complete files. A concurrent generator may already have won the link.
        with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            tmp = Path(temp.name)
        try:
            torch.save(dict(meta=spec, coords=coords, base=base, tours=tours, ids=ids), tmp)
            try:
                os.link(tmp, path)
            except FileExistsError:
                pass  # The shared metadata/content validation below covers the winning file.
        finally:
            tmp.unlink()
    raw = torch.load(path, map_location="cpu", weights_only=True)
    if split == "test" and torch.is_tensor(raw):
        require(raw.ndim == 3 and len(raw) >= spec["size"], "Test tensor too short or wrong rank")
        coords = raw[: spec["size"]]
        require(
            tuple(coords.shape[1:]) == (spec["nodes"], spec["dim"])
            and coords.is_floating_point()
            and coords.isfinite().all(),
            "Invalid test coordinates",
        )
        base, tours = anchors(c, split, coords)
        ids = [f"test:{path.stem}:{i}" for i in range(len(coords))]
    else:
        require(
            isinstance(raw, dict) and raw.get("meta") == spec,
            f"Incompatible split metadata at {path}",
        )
        coords, base, tours, ids = (raw[k] for k in ("coords", "base", "tours", "ids"))
    require(
        tuple(coords.shape) == (spec["size"], spec["nodes"], spec["dim"])
        and coords.isfinite().all(),
        "Invalid coordinates",
    )
    require(
        base.shape == tours.shape == coords.shape[:2]
        and feasible(base).all()
        and feasible(tours).all(),
        "Invalid tours",
    )
    fp = hashes(coords)
    require(
        len(set(fp)) == len(set(ids)) == len(coords) == len(ids), "Duplicate coordinates or IDs"
    )
    logger.info("%s: %s (%s instances)", split, path, len(coords))
    return Split(
        coords.to(c.experiment.device, dtype=getattr(torch, c.experiment.dtype)),
        base.to(c.experiment.device),
        tours.to(c.experiment.device),
        ids,
        fp,
    )


def disjoint(*fingerprints):
    """Reject coordinate overlap across any selected splits."""
    combined = [v for split in fingerprints for v in split]
    require(len(set(combined)) == len(combined), "Overlapping instance coordinates")

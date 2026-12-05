import math
import numpy as np
import torch

from problems.tsp.objective import distances


def features(coords, raw=None):
    """Prepare float32 x[...,N,3] and sqrt(N)-scaled distances [...,N,N] from float64 coordinates [...,N,2]."""
    if raw is None:
        raw = distances(coords)
    n = coords.shape[-2]
    centrality = (n - 1) / np.maximum(raw.sum(-1, keepdims=True), 1e-8)
    return (
        torch.from_numpy(np.concatenate([coords, centrality], -1).astype(np.float32)),
        torch.from_numpy((math.sqrt(n) * raw).astype(np.float32)),
    )


def relations(d, tours):
    """From int64 tours[B,T,N] produce node-indexed predecessors/successors, edge lengths, and sum/max attributes, each [B,T,N,2]."""
    b, _, n = tours.shape
    nbr = torch.stack(
        [torch.empty_like(tours).scatter_(2, tours, tours.roll(k, 2)) for k in (1, -1)],
        -1,
    )
    rd = d[
        torch.arange(b, device=d.device)[:, None, None, None],
        torch.arange(n, device=d.device)[None, None, :, None],
        nbr,
    ]
    return nbr, rd, torch.stack([rd.sum(-1), rd.amax(-1)], -1)

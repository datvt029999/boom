import torch
from torch.nn import functional as F


def upper_labels(logits, tours):
    """Gather upper-triangle logits and undirected edge labels [...,N(N-1)/2] from tours [...,N]."""
    n = tours.size(-1)
    labels = torch.zeros_like(logits, dtype=torch.bool)
    edges = tours * n + tours.roll(-1, -1)
    labels.flatten(-2).scatter_(-1, edges, True)
    i, j = torch.triu_indices(n, n, 1, device=tours.device)
    return logits[..., i, j], labels[..., i, j] | labels[..., j, i]


def balanced_edge_bce(logits, tours, valid):
    """Average positive and negative upper-edge softplus losses separately, then average over valid tours."""
    s, y = upper_labels(logits, tours)
    positive = (F.softplus(-s) * y).sum(-1) / y.sum(-1)
    negative = (F.softplus(s) * (~y)).sum(-1) / (~y).sum(-1)
    return ((positive + negative) * 0.5)[valid].mean()

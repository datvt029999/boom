import math

import torch
from torch import nn
from torch.nn import functional as F


class AttentionBlock(nn.Module):
    def __init__(self, hidden_dim=48, heads=4, ff_dim=96):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.head_dim = hidden_dim // heads
        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.out = nn.Linear(hidden_dim, hidden_dim)
        self.bias_w = nn.Parameter(torch.zeros(heads))
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, ff_dim), nn.ReLU(), nn.Linear(ff_dim, hidden_dim)
        )
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, h, d):
        """Apply post-norm attention to h[B,N,H] with learned per-head bias from scaled distances d[B,N,N]."""
        b, n, _ = h.shape
        q, k, v = (
            self.qkv(h)
            .reshape(b, n, 3, self.heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        scores = q @ k.transpose(-1, -2) / math.sqrt(self.head_dim)
        attention = (
            scores - F.softplus(self.bias_w)[None, :, None, None] * d[:, None]
        ).softmax(-1)
        heads = (attention @ v).transpose(1, 2).reshape(b, n, self.hidden_dim)
        h = self.norm1(h + self.out(heads))
        return self.norm2(h + self.ff(h))


class InstanceEncoder(nn.Module):
    context_slots = 4

    def __init__(
        self, input_dim=3, hidden_dim=48, context_dim=None, layers=2, heads=4, ff_dim=96
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.context_dim = context_dim or 2 * hidden_dim
        self.input = nn.Linear(input_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            AttentionBlock(hidden_dim, heads, ff_dim) for _ in range(layers)
        )
        self.context_key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.context_queries = nn.Parameter(torch.empty(self.context_slots, hidden_dim))
        nn.init.normal_(self.context_queries, std=hidden_dim**-0.5)
        self.context = nn.Sequential(
            nn.Linear(self.context_slots * hidden_dim, 2 * hidden_dim),
            nn.GELU(),
            nn.Linear(2 * hidden_dim, self.context_dim),
        )

    def forward(self, x, d):
        """Embed x[B,N,F] as h[B,N,H]. Four learned queries pool [B,4,H] into context [B,C]."""
        h = self.input(x)
        for block in self.blocks:
            h = block(h, d)
        scores = torch.einsum("bnh,mh->bnm", self.context_key(h), self.context_queries)
        weights = (scores / math.sqrt(self.hidden_dim)).softmax(dim=1)
        pooled = torch.einsum("bnm,bnh->bmh", weights, h)
        return h, self.context(pooled.flatten(1))

import math

import torch
from torch import nn
from torch.nn import functional as F


class Decoder(nn.Module):
    def __init__(self, hidden_dim, context_dim, latent_dim, film_hidden, score_dim):
        super().__init__()
        self.score_dim = score_dim
        self.film = nn.Sequential(
            nn.Linear(context_dim + latent_dim, film_hidden),
            nn.SiLU(),
            nn.Linear(film_hidden, 2 * hidden_dim),
        )
        self.q_proj = nn.Linear(hidden_dim, score_dim)
        self.k_proj = nn.Linear(hidden_dim, score_dim)
        self.lambda_raw = nn.Parameter(torch.zeros(()))

    def prepare(self, h, c, u):
        """Condition h[B,N,H] on c[B,C] and raw u[B,T,d]. Return q,k[B,T,N,S]."""
        c = c[:, None].expand(-1, u.size(1), -1)
        gamma, beta = self.film(torch.cat((c, u), -1)).chunk(2, -1)
        nodes = (1 + gamma[:, :, None]) * h[:, None] + beta[:, :, None]
        return self.q_proj(nodes), self.k_proj(nodes)

    def score_dense(self, q, k, d):
        """Score symmetric edges [B,T,N,N] from q,k[B,T,N,S] and scaled distance [B,N,N]."""
        dots = q @ k.transpose(-1, -2)
        return (dots + dots.transpose(-1, -2)) / (
            2 * math.sqrt(self.score_dim)
        ) - F.softplus(self.lambda_raw) * d[:, None]

    def score_pairs(self, q, k, d, pairs):
        """Score only int64 pairs[B,T,P,2], returning float logits [B,T,P] with the dense scorer weights."""
        i, j = pairs.unbind(-1)
        b = torch.arange(q.size(0), device=q.device)[:, None, None]
        t = torch.arange(q.size(1), device=q.device)[None, :, None]
        dots = (q[b, t, i] * k[b, t, j]).sum(-1) + (q[b, t, j] * k[b, t, i]).sum(-1)
        return (
            dots / (2 * math.sqrt(self.score_dim))
            - F.softplus(self.lambda_raw) * d[b, i, j]
        )

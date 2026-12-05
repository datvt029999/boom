import math

import torch
from torch import nn
from torch.nn import functional as F


class MetricNetwork(nn.Module):
    def __init__(self, context_dim, latent_dim, hidden_dim, rank, *, learn_scale=True, floor=1e-4):
        super().__init__()
        self.latent_dim = latent_dim
        self.rank = rank
        self.fc1 = nn.Linear(context_dim + latent_dim, hidden_dim)
        self.learn_scale = learn_scale
        self.floor = floor
        offset = int(learn_scale)
        self.fc2 = nn.Linear(hidden_dim, offset + latent_dim * (1 + rank))
        with torch.no_grad():
            self.fc2.weight.normal_(0, 1e-3)
            self.fc2.bias.zero_()
            self.fc2.bias[offset : offset + latent_dim].fill_(-math.log(2))

    def forward(self, c, z):
        """Map c[...,C], normalized z[...,d] to volume [...,1], a[...,d], U[...,d,r]."""
        raw = self.fc2(F.silu(self.fc1(torch.cat((c, z), -1))))
        offset = int(self.learn_scale)
        v = 0.3 * raw[..., :1].tanh() if self.learn_scale else torch.zeros_like(raw[..., :1])
        a = 0.5 + 1.5 * raw[..., offset : offset + self.latent_dim].sigmoid()
        u = raw[..., offset + self.latent_dim :].unflatten(-1, (self.latent_dim, self.rank))
        return v, a, 2 * u / (1 + u.square().sum((-2, -1), keepdim=True)).sqrt()

    def shape(self, c, z):
        """Return SPD covariance [...,d,d] with trace d in frozen normalized coordinates."""
        return self.shape_from_factors(self(c, z))

    def shape_from_factors(self, factors):
        """Turn positive a[...,d] and U[...,d,r] into a trace-normalized shape [...,d,d]."""
        _, a, u = factors
        raw = torch.diag_embed(a.square() + self.floor) + u @ u.mT
        trace = raw.diagonal(dim1=-2, dim2=-1).sum(-1)
        return raw * (self.latent_dim / trace)[..., None, None]


def logdet_a(a, u):
    small = torch.eye(u.size(-1), device=u.device, dtype=u.dtype) + u.transpose(
        -1, -2
    ) @ (u / a[..., None])
    small_chol = torch.linalg.cholesky(small)
    return a.log().sum(-1) + 2 * small_chol.diagonal(dim1=-2, dim2=-1).log().sum(-1)


def multiplier(factors, sigma_ref):
    v, a, u = factors
    return sigma_ref * (-v - logdet_a(a, u)[..., None] / (2 * a.size(-1))).exp()


def metric_covariance(factors, sigma_ref):
    _, a, u = factors
    return multiplier(factors, sigma_ref).square()[..., None] * (
        torch.diag_embed(a) + u @ u.transpose(-1, -2)
    )


def metric_trace(factors, sigma_ref):
    _, a, u = factors
    return (
        multiplier(factors, sigma_ref).square()
        * (a.sum(-1) + u.square().sum((-2, -1)))[..., None]
    )


def factor_sample(a, u, b, xi1, xi2, alpha=1.0):
    return (
        alpha
        * b.unsqueeze(-2)
        * (a.sqrt().unsqueeze(-2) * xi1 + xi2 @ u.transpose(-1, -2))
    )

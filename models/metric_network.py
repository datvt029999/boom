import math

import torch
from torch import nn
from torch.nn import functional as F


class MetricNetwork(nn.Module):
    def __init__(self, context_dim, latent_dim, hidden_dim, rank, *, learn_scale=True, floor=1e-4,
                 learn_sigma=False, sigma_init=0.4, sigma_min=0.05, sigma_max=3.0):
        super().__init__()
        self.latent_dim = latent_dim
        self.rank = rank
        self.fc1 = nn.Linear(context_dim + latent_dim, hidden_dim)
        self.learn_scale = learn_scale
        self.learn_sigma = learn_sigma
        self.floor = floor
        self.log_min, self.log_max = math.log(sigma_min), math.log(sigma_max)
        base = int(learn_scale)
        offset = base + int(learn_sigma)
        self.fc2 = nn.Linear(hidden_dim, offset + latent_dim * (1 + rank))
        with torch.no_grad():
            self.fc2.weight.normal_(0, 1e-3)
            self.fc2.bias.zero_()
            self.fc2.bias[offset : offset + latent_dim].fill_(-math.log(2))
            if learn_sigma:
                frac = (math.log(sigma_init) - self.log_min) / (self.log_max - self.log_min)
                self.fc2.bias[base] = math.log(frac / (1 - frac))
        if learn_sigma:  # gamma in [0,1]: 0 = isotropic shape, 1 = full learned shape
            self.register_buffer("gamma", torch.tensor(1.0))

    def heads(self, c, z):
        """Map c[...,C], normalized z[...,d] to (v[...,1], a[...,d], U[...,d,r], sigma[...,1])."""
        raw = self.fc2(F.silu(self.fc1(torch.cat((c, z), -1))))
        base = int(self.learn_scale)
        offset = base + int(self.learn_sigma)
        v = 0.3 * raw[..., :1].tanh() if self.learn_scale else torch.zeros_like(raw[..., :1])
        if self.learn_sigma:
            frac = raw[..., base : base + 1].sigmoid()
            sigma = (self.log_min + (self.log_max - self.log_min) * frac).exp()
        else:
            sigma = torch.ones_like(raw[..., :1])
        a = 0.5 + 1.5 * raw[..., offset : offset + self.latent_dim].sigmoid()
        u = raw[..., offset + self.latent_dim :].unflatten(-1, (self.latent_dim, self.rank))
        u = 2 * u / (1 + u.square().sum((-2, -1), keepdim=True)).sqrt()
        return v, a, u, sigma

    def forward(self, c, z):
        """Map c[...,C], normalized z[...,d] to volume [...,1], a[...,d], U[...,d,r]."""
        return self.heads(c, z)[:3]

    def covariance(self, c, z, gamma=None):
        """Sigma = sigma^2 [(1-gamma) I + gamma * trace-d shape], shape [...,d,d] in normalized coordinates."""
        v, a, u, sigma = self.heads(c, z)
        if gamma is None:
            gamma = float(self.gamma) if self.learn_sigma else 1.0
        shape = self.shape_from_factors((v, a, u))
        eye = torch.eye(self.latent_dim, dtype=shape.dtype, device=shape.device)
        return sigma.square()[..., None] * ((1 - gamma) * eye + gamma * shape)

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

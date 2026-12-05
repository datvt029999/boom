import math
from typing import NamedTuple

import torch
from torch import nn


class Snapshot(NamedTuple):
    mean: torch.Tensor
    std: torch.Tensor

    def normalize(self, u):
        """Standardize a raw [...,d] tensor using cloned location and scale [d]."""
        return (u - self.mean) / self.std

    def denormalize(self, z):
        """Invert this snapshot's affine transformation on [...,d]."""
        return self.mean + self.std * z


class Normalizer(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.latent_dim = latent_dim
        self.register_buffer("mu", torch.zeros(latent_dim, dtype=torch.float64))
        self.register_buffer("q", torch.zeros_like(self.mu))
        self.register_buffer("initialized", torch.tensor(False))

    @torch.no_grad()
    def update_and_snapshot(self, u):
        """Update float64 first and second moments from valid training latents [...,d]; evaluation only reads buffers."""
        if self.training and u.numel():
            flat = u.detach().double().reshape(-1, self.latent_dim)
            weight = 0.01 if self.initialized else 1.0
            self.mu.lerp_(flat.mean(0), weight)
            self.q.lerp_(flat.square().mean(0), weight)
            self.initialized.fill_(True)
        return self.snapshot()

    def snapshot(self):
        """Return independent float32 [d] mean and standard deviation vectors, flooring variance at 1e-6."""
        std = (self.q - self.mu.square()).clamp_min(1e-6).sqrt()
        return Snapshot(self.mu.float().clone(), std.float().clone())


class ReferenceScale(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer(
            "log_sigma", torch.tensor(math.log(0.1), dtype=torch.float64)
        )
        self.register_buffer("initialized", torch.tensor(False))

    def snapshot(self):
        return self.log_sigma.exp().float().clone()

    @torch.no_grad()
    def update_and_snapshot(self, targets):
        """Update the legacy scalar log-volume EMA from valid targets [B,d,d]."""
        if self.training and targets.numel():
            log_std = (
                torch.linalg.cholesky(targets.double())
                .diagonal(dim1=-2, dim2=-1)
                .log()
                .mean()
            )
            self.log_sigma.lerp_(log_std, 0.01 if self.initialized else 1.0).clamp_(
                min=math.log(0.001)
            )
            self.initialized.fill_(True)
        return self.snapshot()

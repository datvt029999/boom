import numpy as np
import torch

from models.metric_network import factor_sample, multiplier


def random_generator(seed, instance, generation):
    keys = np.random.SeedSequence([seed, instance, generation, 310]).generate_state(2)
    return torch.Generator().manual_seed((int(keys[0]) << 32) + int(keys[1]))


def normals(seed, instance, generation, q, latent_dim, rank):
    g = random_generator(seed, instance, generation)
    return torch.randn(1, q, latent_dim, generator=g), torch.randn(
        1, q, rank, generator=g
    )


def make_kernel(model, c, z, mode, *, global_chol=None, wrong_chol=None):
    ref = model.scale.snapshot()
    if mode == "no_noise":
        return lambda x, y: torch.zeros_like(x)
    if mode == "isotropic":
        return lambda x, y: ref * x
    v, a, u = factors = model.M(c, z)
    b = multiplier(factors, ref)
    if mode == "full_geometry":
        return lambda x, y: factor_sample(a, u, b, x, y)
    diag = b.square() * (a + u.square().sum(-1))
    rms = diag.mean(-1, keepdim=True).sqrt()
    if mode == "trace_matched":
        return lambda x, y: rms[:, None] * x
    if mode == "diagonal":
        return lambda x, y: diag.sqrt()[:, None] * x
    if mode in ("global_trace_matched", "shuffled_trace_matched"):
        chol = global_chol if mode == "global_trace_matched" else wrong_chol
        if chol is None:
            raise ValueError("missing trace-normalized shape Cholesky")
        return lambda x, y: rms[:, None] * (x @ chol.mT)
    raise ValueError(f"unknown competitive mode {mode}")

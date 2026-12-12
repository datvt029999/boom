"""Stage A objective for reconstructing local 2-opt move directions."""

import torch


def representation_loss(model, directions, dz, rng, c):
    """Use noisy unit directions [B,M,d] to reconstruct move indices, returning scalar CE and metrics.

    L_chart=-mean_bi log p(i|v_i+noise). Gradients flow through both queries and direction keys.
    """
    queries = directions + c.train.reconstruction_noise_std * torch.randn(
        directions.shape, generator=rng, device=dz.device
    )
    lp = model.decoder(queries, directions).log_softmax(-1)
    loss = -lp.diagonal(dim1=1, dim2=2).mean()  # Match query i to key i over [B,M,M].
    with torch.no_grad():
        norms = dz.norm(dim=-1)
        accuracy = (lp.argmax(-1) == torch.arange(lp.size(-1), device=dz.device)).float().mean()
        stats = dict(
            accuracy=float(accuracy),
            random_accuracy=1 / lp.size(-1),
            dz_mean=float(norms.mean()),
            dz_min=float(norms.min()),
            dz_max=float(norms.max()),
            near_zero=float((norms < c.numerics.eps).float().mean()),
        )
    return loss, stats

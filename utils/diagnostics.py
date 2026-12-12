"""Held-out validation geometry across multiple anchor tours per instance."""

import logging

import torch

from losses.geometry import covariance, logdet
from utils.logger import progress, stream, write_json
from losses.representation import representation_loss
from problem import corrupt, pairs, pool, two_opt_delta_cost

logger = logging.getLogger(__name__)


def relative_variation(a, eps):
    """RMS Frobenius deviation from mean / ||mean||_F. [J,d,d] -> scalar; diagnostic only."""
    mean = a.mean(0)
    return float((a - mean).square().sum((-2, -1)).mean().sqrt() / mean.norm().clamp_min(eps))


@torch.no_grad()
def diagnostics(model, val, c, dest):
    """Measure precision/covariance variation on [levels,N,d,d], using exact validation-only deltas."""
    device = val.coords.device
    rng = stream(c.train.val_probe_seed, "validation_diagnostics", device)
    n = min(len(val.ids), c.evaluation.geometry_diagnostics_samples)
    valid = pairs(c.data.num_nodes, device)
    levels = c.data.val_corruption_counts
    matrices, contexts, latents, sensitivities, accuracies, zeros = [], [], [], [], [], []
    for level in progress(levels, c, "Validation anchor corruptions"):
        anchors = corrupt(val.base[:n], torch.full((n,), level, device=device), valid, rng)
        for start in range(0, n, c.train.batch_size):
            sl = slice(start, min(start + c.train.batch_size, n))
            x, y = val.coords[sl], anchors[sl]
            moves = pool(valid, len(x), c.data.candidate_pool_size, rng)
            ctx, z, v, dz = model(x, y, moves)
            _, stats = representation_loss(model, v, dz, rng, c)
            matrices.append(model.metric(ctx, z))
            contexts.append(ctx)
            latents.append(z)
            sensitivities.append(
                two_opt_delta_cost(x, y, moves).abs().mean(-1)
            )  # mean |delta| over M moves -> [B].
            accuracies.append(len(x) * stats["accuracy"])
            zeros.append(len(x) * stats["near_zero"])
    g = torch.cat(matrices)
    cov = covariance(g, c.numerics)
    eig = torch.linalg.eigvalsh(g)
    scale = cov.diagonal(dim1=-2, dim2=-1).mean(-1)  # trace(Sigma)/d per anchor.
    normalized = cov / scale[:, None, None]
    # Arrange G[level,instance,i,j] to separate within-instance and between-instance variation.
    by_level = g.reshape(len(levels), n, *g.shape[-2:])
    volume = logdet(g, c.numerics) / 2
    sensitivity = torch.cat(sensitivities)
    corr = None
    if (
        volume.std(unbiased=False) > c.numerics.eps
        and sensitivity.std(unbiased=False) > c.numerics.eps
    ):
        corr = float(torch.corrcoef(torch.stack((volume, sensitivity)))[0, 1])
    stats = dict(
        anchors=len(g),
        instances=n,
        levels=levels,
        diagnostic_delta_evaluations=len(g) * c.data.candidate_pool_size,
        condition_mean=float((eig[:, -1] / eig[:, 0]).mean()),
        log_volume_mean=float(volume.mean()),
        covariance_scale_mean=float(scale.mean()),
        precision_relative_variation=relative_variation(g, c.numerics.eps),
        shape_relative_variation=relative_variation(normalized, c.numerics.eps),
        between_instance_variation=relative_variation(by_level.mean(0), c.numerics.eps),
        within_instance_variation=sum(
            relative_variation(s, c.numerics.eps) for s in by_level.unbind(1)
        )
        / n,
        eigenvalue_min=float(eig.min()),
        eigenvalue_max=float(eig.max()),
        effective_dimension=float(
            ((scale * g.size(-1)).square() / cov.square().sum((-2, -1))).mean()
        ),
        context_feature_std=torch.cat(contexts).std(0, unbiased=False).tolist(),
        latent_feature_std=torch.cat(latents).std(0, unbiased=False).tolist(),
        accuracy=sum(accuracies) / len(g),
        near_zero_fraction=sum(zeros) / len(g),
        sensitivity_log_volume_correlation=corr,
    )
    torch.save(
        dict(
            precision=by_level.cpu(),
            eigenvalues=eig.cpu(),
            sensitivity=sensitivity.cpu(),
            ids=val.ids[:n],
            levels=levels,
        ),
        dest / "geometry_samples.pt",
    )
    write_json(dest / "geometry_diagnostics.json", stats)
    logger.info("validation geometry %s", stats)
    return stats

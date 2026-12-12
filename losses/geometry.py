"""Exact small dense SPD operations and the detached cost-weighted second moment."""

import logging
import math

import torch

from problem import two_opt_delta_cost

logger = logging.getLogger(__name__)


def identity(a):
    """Identity on the final dimension of a [...,d,d] matrix, no gradients."""
    return torch.eye(a.size(-1), dtype=a.dtype, device=a.device)


def chol(a, n):
    """Return lower L [...,d,d] with LL^T=A, differentiable; bounded logged jitter on roundoff."""
    l, info = torch.linalg.cholesky_ex(a)
    for attempt in range(n.cholesky_max_retries):
        if not info.any():
            return l
        jitter = n.cholesky_jitter_initial * n.cholesky_jitter_growth**attempt
        logger.warning("Cholesky retry %d jitter %g", attempt + 1, jitter)
        # Apply the correction only to matrices that failed on the original factorization.
        if attempt == 0:
            failed = info.ne(0)[..., None, None]
        l, info = torch.linalg.cholesky_ex(a + failed * jitter * identity(a))
    if info.any():
        raise ValueError("Cholesky failed after configured retries")
    return l


def covariance(g, n):
    """Solve G Sigma=I via LL^T, [B,d,d] -> [B,d,d], differentiable."""
    return torch.cholesky_solve(identity(g).expand_as(g), chol(g, n))


def gaussian_precision(g, xi, sigma, n):
    """delta=sigma L^-T xi, [B,d,d],[B,K,d] -> [B,K,d], differentiable given fixed xi."""
    # Transpose to columns [B,d,K], solve upper-triangular L^T delta=xi, restore row-major layout.
    return sigma * torch.linalg.solve_triangular(chol(g, n).mT, xi.mT, upper=True).mT


@torch.no_grad()
def second_moment(probes, probs, delta, t):
    """S*=(1-alpha) sum_p w_p u_p u_p^T + alpha sigma0^2 I. No gradient.

    Probes u [B,P,d], decoder probabilities [B,P,M], exact cost deltas [B,M].
    Returns uncentered target [B,d,d] and normalized positive probe weights [B,P].
    """
    utility = (
        (-delta / t.utility_temperature)
        .clamp(t.utility_logit_clip_min, t.utility_logit_clip_max)
        .exp()
    )
    weights = torch.einsum("bpm,bm->bp", probs, utility)  # Sum exact move utility over m -> [B,P].
    weights = weights / weights.sum(-1, keepdim=True)
    # S[b,i,j]=sum_p w[b,p]*u[b,p,i]*u[b,p,j], around zero (proposal mean).
    s = torch.einsum("bp,bpi,bpj->bij", weights, probes, probes)
    return (1 - t.covariance_shrinkage) * (
        s + s.mT
    ) / 2 + t.covariance_shrinkage * t.geometry_reference_std**2 * identity(s), weights


def logdet(a, n):
    """log|A|=2 sum_i log L_ii for SPD [...,d,d] -> [...], differentiable."""
    return 2 * chol(a, n).diagonal(dim1=-2, dim2=-1).log().sum(-1)


def geometry_loss(g, target, c):
    """Return optimized mean (tr(GS)/sigma0^2-logdet G)/(2d) and full KL/d, scalar each.

    G,S [B,d,d]. Only precision receives gradients, target is a detached empirical moment.
    """
    s = target.detach()
    d = g.size(-1)
    var = c.train.geometry_reference_std**2
    trace = torch.einsum("bij,bji->b", g, s)  # tr(GS)=sum_ij G_ij S_ji, [B].
    loss = (trace / var - logdet(g, c.numerics)).mean() / (2 * d)
    with torch.no_grad():
        kl = loss.detach() + (d * (math.log(var) - 1) - logdet(s, c.numerics).mean()) / (2 * d)
    return loss, kl


def geometry_metrics(model, ctx, z, v, x, y, moves, rng, c):
    """Fit detached weighted second moments from [B,P,d] probes to G [B,d,d]. Only G has gradients."""
    with torch.no_grad():
        probes = c.train.geometry_reference_std * torch.randn(
            len(x),
            c.train.geometry_num_probes,
            z.size(-1),
            generator=rng,
            device=x.device,
        )
        probs = model.decoder(probes, v).softmax(-1)
        target, w = second_moment(probes, probs, two_opt_delta_cost(x, y, moves), c.train)
    g = model.metric(ctx, z)
    loss, kl = geometry_loss(g, target, c)
    with torch.no_grad():
        eig = torch.linalg.eigvalsh(g)  # [B,d], ascending spectrum of symmetric G.
        target_eig = torch.linalg.eigvalsh(target)
        # Average effective sample size 1/sum_p w_bp^2 and condition lambda_max/lambda_min.
        stats = dict(
            kl_per_dim=float(kl),
            ess=float(w.square().sum(-1).reciprocal().mean()),
            weight_std=float(w.std(-1, unbiased=False).mean()),
            target_eig_min=float(target_eig.min()),
            target_eig_max=float(target_eig.max()),
            condition=float((eig[:, -1] / eig[:, 0]).mean()),
            metric_rms_variation=float((g - g.mean(0)).square().mean().sqrt()),
        )
    return loss, stats

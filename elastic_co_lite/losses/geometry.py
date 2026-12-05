import torch


@torch.no_grad()
def build_target(anchor, neighbors, cost, neighbor_cost, available):
    delta = neighbors.double() - anchor.double().unsqueeze(-2)
    gain = cost.double().unsqueeze(-1) - neighbor_cost.double()
    if not all(torch.isfinite(x).all() for x in (delta, gain, cost)):
        raise FloatingPointError("nonfinite offline geometry data")
    rewards = torch.where(available & (gain > 1e-10), gain / cost[..., None], 0.0)
    weights = rewards / rewards.sum(-1, keepdim=True).clamp_min(1e-30)
    second = torch.einsum("...k,...ki,...kj->...ij", weights, delta, delta)
    second = 0.5 * (second + second.transpose(-1, -2))
    variance = second.diagonal(dim1=-2, dim2=-1).mean(-1)
    positive = rewards.sum(-1) > 0
    valid = positive & (variance > 1e-12)
    target = (
        0.9
        * variance.clamp_min(1e-6)[..., None, None]
        * torch.eye(delta.size(-1), dtype=delta.dtype, device=delta.device)
        + 0.1 * second
    )
    ess = torch.where(positive, 1 / weights.square().sum(-1), 0.0)
    return (
        target,
        valid,
        dict(rewards=rewards, ess=ess, positive=positive, variance=variance),
    )


def kl_gaussian(target, covariance, valid):
    if not valid.any():
        return covariance.sum() * 0
    target = target[valid].detach().to(covariance)
    cov = covariance[valid]
    lt, it = torch.linalg.cholesky_ex(target)
    lp, ip = torch.linalg.cholesky_ex(cov)
    if it.any() or ip.any():
        raise FloatingPointError(
            f"Cholesky failed for target={it.tolist()}, predicted={ip.tolist()}"
        )
    trace = torch.cholesky_solve(target, lp).diagonal(dim1=-2, dim2=-1).sum(-1)
    log_ratio = (
        lp.diagonal(dim1=-2, dim2=-1).log() - lt.diagonal(dim1=-2, dim2=-1).log()
    ).sum(-1)
    d = cov.size(-1)
    result = (0.5 * (trace - d) + log_ratio).mean() / d
    if not torch.isfinite(result) or result < -1e-5:
        raise FloatingPointError(f"invalid KL: {result.item()}")
    return result

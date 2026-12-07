import torch


@torch.no_grad()
def shape_target(anchor, neighbors, cost, neighbor_cost, available, shrinkage=.1):
    """Fit trace-d targets [B,d,d] around anchors [B,d] from masked neighbors [B,K,d].

    Float64 costs [B], [B,K] determine positive reward. Invalid padding may contain
    NaNs. Rows with no evidence are zero-filled for storage and excluded from KL.
    """
    if not all(torch.isfinite(t).all() for t in (anchor,cost,neighbors[available],neighbor_cost[available])):
        raise FloatingPointError("nonfinite valid teacher observation")
    gain = cost.double()[:,None] - neighbor_cost.double()
    rewards = torch.where(available & (gain > 1e-10), gain/cost.double()[:,None].clamp_min(1e-12), 0.)
    reward_sum = rewards.sum(-1)
    weights = rewards / torch.where(reward_sum>0, reward_sum, 1.)[:,None]
    delta = torch.where(available[...,None], neighbors-anchor[:,None], 0.).double()
    moment = (weights[...,None]*delta).mT @ delta
    trace = moment.diagonal(dim1=-2,dim2=-1).sum(-1)
    if not torch.isfinite(trace).all() or not torch.isfinite(reward_sum).all():
        raise FloatingPointError("nonfinite teacher moment")
    valid = (reward_sum>0) & (trace>1e-8)
    target = torch.zeros_like(moment)
    d = anchor.size(-1)
    target[valid] = (1-shrinkage)*moment[valid]*(d/trace[valid])[:,None,None] + shrinkage*torch.eye(d,device=anchor.device)
    return target.to(anchor), valid, dict(positive_count=(rewards>0).sum(-1),raw_trace=trace,reward_sum=reward_sum)


@torch.no_grad()
def build_target(anchor, neighbors, cost, neighbor_cost, available):
    """Build the legacy joint objective's reward-weighted covariance from anchors [...,d] and neighbors [...,K,d]."""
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
    """Compute mean forward Gaussian KL(target || prediction)/d on valid rows [...,d,d] using Cholesky solves."""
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


def onpolicy_nll(delta, weight, covariance):
    """Weighted Gaussian NLL of proposals delta[B,Q,d] under covariance[B,d,d], /d.

    weight[B,Q] >= 0 is rescaled per row; rows with no positive weight are skipped. For fixed weights the
    minimiser is Sigma = sum_q w_q delta_q delta_q^T, i.e. the same KL as kl_gaussian but on proposals
    that the decoder actually turned into improvements.
    """
    valid = weight.sum(-1) > 0
    if not valid.any():
        return covariance.sum() * 0
    cov = covariance[valid]
    delta = delta[valid].detach().to(cov)
    weight = weight[valid].detach().to(cov)
    weight = weight / weight.sum(-1, keepdim=True)
    chol, info = torch.linalg.cholesky_ex(cov)
    if info.any():
        raise FloatingPointError("Cholesky failed in onpolicy_nll")
    y = torch.linalg.solve_triangular(chol, delta.mT, upper=False)
    quad = y.square().sum(-2)
    logdet = 2 * chol.diagonal(dim1=-2, dim2=-1).log().sum(-1)
    return (0.5 * ((weight * quad).sum(-1) + logdet) / cov.size(-1)).mean()

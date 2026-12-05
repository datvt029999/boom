import numpy as np
import torch

from losses.geometry import build_target, kl_gaussian
from losses.reconstruction import balanced_edge_bce, upper_labels


def effective_rank(values):
    """Flatten sample axes of [...,d], center samples and compute exp(entropy) of covariance eigenvalue fractions."""
    x = values.detach().double().reshape(-1, values.size(-1))
    lam = torch.linalg.svdvals(x - x.mean(0)).square()
    if lam.sum() <= 1e-24:
        return 0.0
    p = lam[lam > 0] / lam.sum()
    return float((-p.dot(p.log())).exp())


def joint_losses(m, batch, chunk=16):
    """Compute the legacy joint BCE/KL for reconstruction [B,A,R,N] and offline neighbors [B,A,K,N]."""
    x, d, rec, ok = (batch[k] for k in ("x", "d", "rec", "rec_ok"))
    b, a, r, n = rec.shape
    scores, h, c, raw = m(x, d, rec.flatten(1, 2), return_encoding=True)
    u = raw.reshape(b, a, r, m.latent_dim)
    stats = m.normalizer.update_and_snapshot(u[ok])
    anchor = stats.normalize(u[:, :, 0])
    logits = scores.reshape(b, a, r, n, n)
    rec_loss = balanced_edge_bce(logits, rec, ok)
    with torch.no_grad():
        nb = batch["nb"].flatten(1, 2)
        raw_nb = torch.cat(
            [m.encode_raw(h.detach(), d, t) for t in nb.split(chunk, dim=1)], dim=1
        )
        neighbors = stats.normalize(raw_nb.reshape(b, a, -1, m.latent_dim))
        target, valid, info = build_target(
            anchor.detach(),
            neighbors,
            batch["cost"],
            batch["neighbor_cost"],
            batch["valid"],
        )
        ref = m.scale.update_and_snapshot(target[valid])
    factors = m.metric_factors(c[:, None].expand(-1, a, -1), anchor)
    cov = m.metric_covariance(factors, ref)
    geo_loss = kl_gaussian(target, cov, valid)
    with torch.no_grad():
        scores, labels = upper_labels(logits, rec)
        recall = labels.gather(-1, scores.topk(n).indices).float().mean(-1)[ok].mean()
        eig = torch.linalg.eigvalsh(target[valid]) if valid.any() else None
        pred = torch.linalg.eigvalsh(cov)
        target_std = eig.log().mean(-1).mul(0.5).exp() if eig is not None else None
        metrics = dict(
            rec=float(rec_loss),
            geo=float(geo_loss),
            top_n=float(recall),
            valid_geo=int(valid.sum()),
            anchors=valid.numel(),
            positive=int(info["positive"].sum()),
            ess=float(info["ess"][valid].mean()) if valid.any() else None,
            raw_effective_rank=effective_rank(u[ok]),
            sigma_ref=float(ref),
            floor_hits=int((stats.std <= 0.001).sum()),
            v_abs_mean=float(factors[0].abs().mean()),
            v_saturation=float((factors[0].abs() > 0.285).float().mean()),
            predicted_condition=float((pred[..., -1] / pred[..., 0]).max()),
            target_min_eig=float(eig.min()) if eig is not None else None,
            target_max_eig=float(eig.max()) if eig is not None else None,
            target_rms=float(eig.mean(-1).sqrt().mean()) if eig is not None else None,
            target_geometric_std=float(target_std.mean()) if eig is not None else None,
            target_scale_outside=(
                float(
                    (
                        (target_std < ref * np.exp(-0.3))
                        | (target_std > ref * np.exp(0.3))
                    )
                    .double()
                    .mean()
                )
                if eig is not None
                else None
            ),
        )
    return rec_loss, geo_loss, metrics


def gradient_norms(loss, model):
    params = list(model.named_parameters())
    grads = torch.autograd.grad(
        loss, [p for _, p in params], allow_unused=True, retain_graph=True
    )
    norms = {name: 0.0 for name in ("I", "E", "M", "D")}
    for (name, _), grad in zip(params, grads):
        if grad is not None:
            norms[name.split(".")[0]] += float(grad.detach().square().sum())
    return {name: value**0.5 for name, value in norms.items()}

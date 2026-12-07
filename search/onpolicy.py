"""On-policy proposal collection for Stage 2: sample latent noise, run the real decode -> repair -> 2-opt
pipeline around fixed anchors, and report which proposals produced a *new, improving* tour."""
from time import perf_counter

import numpy as np
import torch

from problems.tsp.objective import distances, improving
from problems.tsp.operators import canonical, two_opt
from search.evolution_strategy import sparse_batch
from search.ledger import BudgetLedger


@torch.inference_mode()
def run_proposals(model, h, c, d, d64, parent, parent_cost, z, noise, post_cap=5):
    """noise[Q,d] (normalized coords) around z[1,d]. Returns rewards[Q] (0 unless a new tour improves)
    and fresh[Q] (True iff the repaired tour is new: not the parent, not an earlier proposal)."""
    ledger = BudgetLedger(time_budget=1e9)
    u = model.denormalize(z[:, None] + noise[None])
    repair = sparse_batch(model, h, c, d, parent, u, ledger)
    seen = {np.ascontiguousarray(canonical(parent)).tobytes()}
    rewards = np.zeros(len(noise))
    fresh = np.zeros(len(noise), dtype=bool)
    for j in range(len(noise)):
        child = repair(j).tour
        result = two_opt(child, d64, post_cap, ledger=ledger)
        key = np.ascontiguousarray(canonical(result.tour)).tobytes()
        if key in seen:
            continue
        seen.add(key)
        fresh[j] = True
        if improving(result.cost, parent_cost):
            rewards[j] = (parent_cost - result.cost) / parent_cost
    return rewards, fresh


def isotropic(sigma):
    return lambda model, c, z, xi: sigma * xi


def learned(gamma=None):
    def sampler(model, c, z, xi):
        with torch.no_grad():
            chol = torch.linalg.cholesky(model.M.covariance(c, z, gamma))[0]
        return xi @ chol.mT
    return sampler


@torch.inference_mode()
def collect(model, data, instances, anchors, q, seed, sampler, post_cap=5, keep_rows=False):
    """Common random numbers: xi depends only on (seed, instance, anchor), never on the sampler."""
    model.eval()
    out = dict(context=[], z=[], delta=[], weight=[])
    rewards_all, fresh_all, best4 = [], [], []
    start = perf_counter()
    for i in instances:
        d64 = distances(data.arrays["coords"][i])
        d = data.d[i:i + 1]
        h, c = model.I(data.x[i:i + 1], d)
        tours = data.arrays["anchors"][i]
        costs = data.arrays["anchor_cost"][i]
        y = torch.from_numpy(tours[list(anchors)]).long()[None]
        zs = model.normalize(model.encode_raw(h, d, y)[0])
        for k, a in enumerate(anchors):
            key = np.random.SeedSequence([seed, int(i), int(a)]).generate_state(1)[0]
            g = torch.Generator().manual_seed(int(key))
            xi = torch.randn(q, model.latent_dim, generator=g)
            z = zs[k:k + 1]
            noise = sampler(model, c, z, xi)
            rewards, fresh = run_proposals(model, h, c, d, d64, canonical(tours[a]), float(costs[a]), z, noise, post_cap)
            rewards_all.append(rewards)
            fresh_all.append(fresh)
            best4.append(rewards.reshape(-1, 4).max(1))
            if keep_rows:
                out["context"].append(c[0])
                out["z"].append(z[0])
                out["delta"].append(noise)
                out["weight"].append(torch.from_numpy(rewards).float())
    seconds = perf_counter() - start
    rewards_all, fresh_all, best4 = map(np.concatenate, (rewards_all, fresh_all, best4))
    stats = dict(p_new=float(fresh_all.mean()), p_imp=float((rewards_all > 0).mean()),
                 best4=float(best4.mean()), sec_per_proposal=seconds / len(rewards_all),
                 best4_per_second=float(best4.sum() / seconds * 4))
    rows = {k: torch.stack(v) for k, v in out.items()} if keep_rows else None
    return stats, rows

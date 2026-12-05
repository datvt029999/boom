from time import perf_counter

import numpy as np
import torch

from data.generate_instances import stream
from evaluation.oracle_geometry import oracle_target
from problems.tsp.adapter import features
from problems.tsp.objective import distances, objective
from problems.tsp.operators import canonical, nearest_neighbor, two_opt
from search.evolution_strategy import sparse_batch
from search.gaussian import make_kernel, normals
from search.ledger import BudgetLedger


def anchor_bank(d, seed, n, split, instance):
    starts = stream(seed, n, split, instance, 881).permutation(n)[:4]
    anchors = []
    for start in starts:
        opt = two_opt(nearest_neighbor(d, start), d, 500, verify=True)
        anchors.append((canonical(opt.tour), opt.cost, opt.local_opt, int(start)))
    return anchors


def wrong_anchor(tours, costs, i):
    different = [j for j in range(len(tours)) if not np.array_equal(tours[i], tours[j])]
    return min(different, key=lambda j: abs(costs[i] - costs[j])) if different else None


@torch.inference_mode()
def directions(
    model,
    coords,
    run,
    lock,
    bank,
    *,
    split,
    experiment,
    pilot,
    deadline,
    seed_list=None,
    post_caps=(0, 5)
):
    model.eval()
    rows = []
    seed = lock["data_seed"]
    for i, p in enumerate(coords):
        d64 = distances(p)
        x, d = features(p[None], d64[None])
        h, c = model.I(x, d)
        anchors = anchor_bank(d64, seed, len(p), split, i)
        tours = np.stack([r[0] for r in anchors])
        y = torch.from_numpy(tours).long()[None]
        zs = model.normalize(model.encode_raw(h, d, y))
        covs = model.metric_covariance(
            model.M(c[:, None].expand(-1, 4, -1), zs), model.scale.snapshot()
        )[0]
        for slot, (parent, cost, certified, start) in enumerate(anchors):
            if perf_counter() >= deadline:
                return rows
            z = zs[:, slot]
            cov = covs[slot]
            trace = cov.trace()
            modes = ["full_geometry", "trace_matched"]
            other = wrong_anchor(tours, [a[1] for a in anchors], slot)
            wrong = (
                None
                if other is None
                else torch.linalg.cholesky(
                    covs[other] * model.latent_dim / covs[other].trace()
                )
            )
            if experiment == "oracle":
                n_nb = 64 if pilot else 128
                target, stats = oracle_target(
                    model,
                    h,
                    d,
                    parent,
                    cost,
                    z,
                    d64,
                    n_nb,
                    lambda j: stream(seed, len(p), split, i, 898, slot, j),
                    deadline,
                )
                run.csv(
                    "oracle_coverage",
                    dict(
                        instance=i,
                        anchor=slot,
                        nn_start=start,
                        local_opt=certified,
                        cost=cost,
                        requested=n_nb,
                        available=target is not None,
                        **stats
                    ),
                )
                if target is not None:
                    modes.extend(
                        ("oracle", "oracle_trace_matched", "oracle_at_learned_trace")
                    )
            else:
                modes += ["isotropic", "global_trace_matched", "no_noise", "diagonal"]
                if wrong is not None:
                    modes.append("shuffled_trace_matched")
            for search_seed in seed_list or ([42] if pilot else [42, 43, 44]):
                x1, x2 = normals(search_seed, i, slot, 32, model.latent_dim, model.rank)
                for mode in modes:
                    if perf_counter() >= deadline:
                        return rows
                    alpha = lock["alpha"][
                        "isotropic" if mode == "isotropic" else "full_geometry"
                    ]
                    began = perf_counter()
                    if mode == "oracle":
                        noise = x1 @ torch.linalg.cholesky(target).mT
                    elif mode == "oracle_trace_matched":
                        noise = x1 * (target.trace() / model.latent_dim).sqrt()
                    elif mode == "oracle_at_learned_trace":
                        noise = (
                            x1
                            @ torch.linalg.cholesky(
                                target * (trace / target.trace())
                            ).mT
                        )
                    else:
                        kernel = make_kernel(
                            model,
                            c,
                            z,
                            mode,
                            global_chol=bank["global_chol"],
                            wrong_chol=wrong,
                        )
                        noise = kernel(x1, x2)
                    noise = alpha * noise
                    ledger = BudgetLedger()
                    repair = sparse_batch(
                        model,
                        h,
                        c,
                        d,
                        parent,
                        model.denormalize(z[:, None] + noise),
                        ledger,
                    )
                    results = [repair(j) for j in range(32)]
                    raw_cost = np.array([objective(d64, r.tour) for r in results])
                    raw_time = perf_counter() - began
                    for post in post_caps:
                        began_post = perf_counter()
                        finished = (
                            [two_opt(r.tour, d64, post) for r in results]
                            if post
                            else []
                        )
                        final = (
                            np.array([r.cost for r in finished]) if post else raw_cost
                        )
                        final_tours = (
                            [canonical(r.tour) for r in finished]
                            if post
                            else [r.tour for r in results]
                        )
                        elapsed = raw_time + perf_counter() - began_post
                        gain = np.where(
                            cost - final > 1e-10, (cost - final) / cost, 0.0
                        )
                        meta = dict(
                            experiment=experiment,
                            instance=i,
                            anchor=slot,
                            nn_start=start,
                            seed=search_seed,
                            mode=mode,
                            post_cap=post,
                            alpha=alpha,
                            wrong_anchor=(
                                other if mode == "shuffled_trace_matched" else None
                            ),
                        )
                        run.log(
                            "direction_proposals",
                            dict(
                                **meta,
                                parent_cost=cost,
                                raw_cost=raw_cost.tolist(),
                                final_cost=final.tolist(),
                                norm=noise.norm(dim=-1)[0].tolist(),
                                cuts=[r.cuts for r in results],
                                raw_tours=[r.tour.tolist() for r in results],
                                cost_seconds=elapsed
                            ),
                        )
                        for q in (1, 4, 8, 16, 32):
                            row = dict(
                                **meta,
                                q=q,
                                p_imp=float((gain[:q] > 0).mean()),
                                eri=float(gain[:q].mean()),
                                best_imp=float(gain[:q].max()),
                                unique_cut_sets=len({r.cuts for r in results[:q]}),
                                unique_ratio=len({tuple(y) for y in final_tours[:q]})
                                / q,
                                same_as_parent=np.mean(
                                    [np.array_equal(t, parent) for t in final_tours[:q]]
                                ),
                                mean_norm=float(noise[:, :q].norm(dim=-1).mean()),
                                raw_p_imp=float(np.mean(raw_cost[:q] < cost - 1e-10)),
                                best_imp_per_ms=(
                                    float(gain.max() / (1000 * elapsed))
                                    if q == 32
                                    else None
                                )
                            )
                            run.csv("direction_results", row)
                            rows.append(row)
    return rows

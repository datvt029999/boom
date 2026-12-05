from time import perf_counter

import numpy as np
import torch

from problems.tsp.adapter import features
from problems.tsp.objective import distances, improving, objective
from problems.tsp.operators import canonical, edge_pairs, nearest_neighbor, two_opt
from problems.tsp.repair import local_repair
from search.gaussian import make_kernel, normals
from search.ils import offspring
from search.ledger import BudgetLedger

NEURAL_MODES = (
    "full_geometry",
    "trace_matched",
    "isotropic",
    "global_trace_matched",
    "shuffled_trace_matched",
    "no_noise",
    "diagonal",
)
ILS = "ils_double_bridge"


def encode_tour(model, h, d, tour):
    """Encode the actual incumbent int64 tour [N] into normalized z[1,d]."""
    y = torch.as_tensor(tour, dtype=torch.long)[None, None]
    return model.normalize(model.encode_raw(h, d, y)[:, 0])


def sparse_batch(model, h, c, d, parent, u, ledger):
    """Prepare scores for Q raw proposals [1,Q,d] around one parent and return a per-slot sparse repair callable."""
    with ledger.stage("film"):
        q, k = model.prepare_decoder(h, c, u)
    pairs = edge_pairs(parent)
    count = q.size(1)
    with ledger.stage("score"):
        parent_idx = torch.from_numpy(pairs).long()[None, None].expand(1, count, -1, -1)
        parent_scores = model.score_pairs(q, k, d, parent_idx)[0].numpy()
        ledger.edge_queries += count * len(parent)
        ledger.unique_edge_scores += count * len(parent)

    def repair(j):
        score_time = 0.0

        def score(p):
            nonlocal score_time
            start = perf_counter()
            values = model.score_pairs(
                q[:, j : j + 1], k[:, j : j + 1], d, torch.from_numpy(p)[None, None]
            )[0, 0].numpy()
            score_time += perf_counter() - start
            return values

        start = perf_counter()
        result = local_repair(parent, pairs, parent_scores[j], score)
        ledger.stages["repair"] = (
            ledger.stages.get("repair", 0.0) + perf_counter() - start - score_time
        )
        ledger.stages["score"] += score_time
        ledger.edge_queries += result.queries - len(parent)
        ledger.unique_edge_scores += result.unique_scores - len(parent)
        return result

    return repair


@torch.inference_mode()
def solve(
    coords,
    model,
    mode,
    *,
    instance,
    seed,
    candidate_budget=None,
    time_budget=None,
    alpha=1.0,
    post_cap=5,
    global_chol=None,
    wrong_chol=None
):
    """Run one paired (1+4)-ES on coords[N,2]. Charge initialization and each completed feasible observation to a candidate or wall-clock ledger."""
    if (candidate_budget is None) == (time_budget is None):
        raise ValueError("supply exactly one budget")
    if mode not in (*NEURAL_MODES, ILS):
        raise ValueError("unsupported competitive mode")
    ledger = BudgetLedger(candidate_budget, time_budget)
    with ledger.stage("features"):
        d64 = distances(coords)
    rng = np.random.default_rng(np.random.SeedSequence([seed, instance, 101]))
    with ledger.stage("init"):
        tour = canonical(nearest_neighbor(d64, rng.integers(len(d64))))
        cost = objective(d64, tour, ledger)
        ledger.initial_tours += 1
        ledger.record("nearest_neighbor", tour, cost)
        init = two_opt(tour, d64, 200, ledger=ledger, deadline=ledger.deadline)
        if init.completed:
            tour, cost = canonical(init.tour), init.cost
            if ledger.record("initial", tour, cost):
                ledger.events[-1].update(
                    local_opt=init.local_opt,
                    cap_hit=init.moves == 200,
                    accepted_moves=init.moves,
                    delta_checks=init.checks,
                )
    if mode != ILS and not ledger.expired():
        model.eval()
        with ledger.stage("features"):
            x, d = features(coords[None], d64[None])
        with ledger.stage("instance"):
            h, c = model.encode_instance(x, d)
            ledger.instance_encodes += 1
    generation = 0
    changed = True
    while not ledger.expired():
        count = (
            4
            if candidate_budget is None
            else min(4, candidate_budget - ledger.proposals_issued)
        )
        if count <= 0:
            break
        if mode != ILS:
            if changed:
                with ledger.stage("solution"):
                    z = encode_tour(model, h, d, tour)
                    ledger.solution_encodes += 1
                with ledger.stage("metric"):
                    kernel = make_kernel(
                        model,
                        c,
                        z,
                        mode,
                        global_chol=global_chol,
                        wrong_chol=wrong_chol,
                    )
                    ledger.metric_calls += int(mode not in ("isotropic", "no_noise") and
                                               (model.M.learn_scale or mode=="full_geometry"))
            if ledger.expired():
                break
            with ledger.stage("sample"):
                x1, x2 = normals(
                    seed, instance, generation, count, model.latent_dim, model.rank
                )
                u = model.denormalize(z[:, None] + alpha * kernel(x1, x2))
            ledger.proposals_issued += count
            repair = sparse_batch(model, h, c, d, tour, u, ledger)
        else:
            with ledger.stage("sample"):
                children = offspring(tour, count, seed, instance, generation)
            ledger.proposals_issued += count
        accepted = []
        for j in range(count):
            if ledger.expired():
                break
            ledger.proposals_started += 1
            child = children[j] if mode == ILS else repair(j).tour
            with ledger.stage("local"):
                result = two_opt(
                    child, d64, post_cap, ledger=ledger, deadline=ledger.deadline
                )
            if not result.completed:
                break
            child = canonical(result.tour)
            if not ledger.record("candidate", child, result.cost):
                break
            ledger.same_as_parent += int(np.array_equal(child, tour))
            accepted.append((result.cost, child))
        changed = False
        if accepted:
            best_cost, new_tour = min(accepted, key=lambda pair: pair[0])
            if improving(best_cost, cost):
                tour, cost = new_tour, best_cost
                changed = True
                ledger.accepted_states += 1
        ledger.events.append(
            dict(
                kind="generation",
                seconds=perf_counter() - ledger.started,
                issued=ledger.proposals_issued,
                completed=ledger.proposals_completed,
                cost=cost,
                best=ledger.best_cost,
                objective_calls=ledger.objective_calls,
                delta_checks=ledger.delta_checks,
                edge_queries=ledger.edge_queries,
                accepted=changed,
            )
        )
        generation += 1
    return ledger.finish()

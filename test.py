"""Evaluate a trained ELASTIC-CO model on the configured test file, or inspect validation geometry."""

import json
import logging
import time
from pathlib import Path

import torch

from losses.geometry import chol, covariance
from problem import apply_moves, disjoint, feasible, pairs, pool, split_data, tour_cost
from utils.checkpoint import anchor_matrices, restore
from utils.cli import digest, parser_for, run_context
from utils.config import ROOT, require
from utils.diagnostics import diagnostics
from utils.evaluation import plots, save_raw, summarize
from utils.logger import progress, stream, write_json

logger = logging.getLogger(__name__)


def policy_loss(costs, selected):
    """Sum_b mean_k (C_bk-b_bk) log p_bk. Inputs [B,K], returns scalar with gradients only to log p.

    Baseline b_bk uses the other K-1 costs from the same incumbent; minimizing favors cheaper moves.
    """
    cost = costs.detach()
    baseline = (cost.sum(-1, keepdim=True) - cost) / (cost.size(-1) - 1)
    return ((cost - baseline) * selected).mean(-1).sum()


def proposal_cov(method, model, ctx, z, global_cov, other, c):
    """Construct unit-scale proposal covariance [B,d,d] from state [B,d], differentiable if enabled."""
    if method == "global_metric":
        return global_cov.expand(len(z), -1, -1)
    if method == "shuffled_instance_metric":
        return other
    ident = torch.eye(z.size(-1), device=z.device, dtype=z.dtype)
    if method in ("isotropic", "isotropic_adapt", "validation_tuned_isotropic"):
        return ident.expand(len(z), -1, -1)
    cov = covariance(model.metric(ctx, z), c.numerics)
    # s_b=sum_i Sigma_bii/d, [B,1,1] broadcasts over both matrix dimensions.
    scale = cov.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None]
    if method == "shape_only":
        return cov / scale
    if method == "scale_matched_isotropic":
        return scale * ident
    if method in ("elastic", "elastic_adapt"):
        return cov
    raise ValueError(f"Unknown covariance method {method}")


def shuffle_bank(model, data, c, seed):
    """Derange all N instance IDs by a seeded cyclic successor and return frozen other-anchor covariances."""
    order = torch.randperm(len(data.ids), generator=stream(seed, "derangement"))
    if len(order) < 2:
        raise ValueError("Derangement requires two or more instances")
    mapping = torch.empty_like(order)
    mapping[order] = order.roll(-1)
    return covariance(anchor_matrices(model, data, c), c.numerics)[mapping], mapping.tolist()


def timestamp(device):
    """Measure completed work on the host clock, synchronizing asynchronous CUDA kernels."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def batch_search(model, x, y, ids, c, method, seed, sigma, global_cov, other):
    """Search B initial tours [B,n] for T steps, evaluating exactly K full candidates per instance/step.

    Encoder and covariance are frozen. Only independent W_b [B,d,d] on adaptation steps receive gradients.
    Returns per-instance raw records with budget-indexed traces and final feasible permutations.
    """
    device = x.device
    s = c.search
    b, n, _ = x.shape
    k, d = s.proposals_per_iteration, c.model.latent_dim
    # Separate stream per draw family. All methods restart the same streams for this ordered batch.
    rng = {key: stream(seed, f"{key}/{ids[0]}", device) for key in ("pool", "normal", "uniform")}
    rng_seeds = {key: g.initial_seed() for key, g in rng.items()}
    tic = timestamp(device)
    valid = pairs(n, device)
    rows = torch.arange(b, device=device)
    current = tour_cost(x, y)
    initial = current.clone()
    adapt = method.endswith("_adapt")
    learned = method != "random_2opt"
    if learned:
        with torch.no_grad():
            p, ctx = model.instance_encoder(x)
            bank = model.tour_encoder.edge_bank(p, ctx)
            w = model.decoder.weight.detach().expand(b, -1, -1).clone()
        if adapt:
            w.requires_grad_()
            optimizer = torch.optim.SGD(
                [w], lr=s.adaptation.learning_rate, weight_decay=s.adaptation.weight_decay
            )
    init_seconds = timestamp(device) - tic
    tic = timestamp(device)
    accepted = torch.zeros_like(current, dtype=torch.long)
    unique = torch.zeros_like(accepted)
    verified = torch.zeros_like(accepted)
    updates = 0
    entropy = torch.zeros_like(current)
    pg = torch.zeros_like(current)
    sample_sum = torch.zeros_like(current)
    model_seconds = 0.0
    trace = [initial]
    audit = set(c.evaluation.trace_budgets)
    trace_at = {0: initial} if 0 in audit else {}
    steps = progress(range(s.iterations), c, f"{method} steps", nested=True)
    for step in steps:
        moves = pool(valid, b, c.data.candidate_pool_size, rng["pool"])
        uniform = torch.rand((b, k), generator=rng["uniform"], device=device)
        update = adapt and (step + 1) % s.adaptation.update_every_iterations == 0
        if learned:
            proposal_start = timestamp(device)
            with torch.no_grad():
                z, v, _ = model.tour_encoder(p, ctx, y, moves, bank)
                cov = proposal_cov(method, model, ctx, z, global_cov, other, c)
                xi = torch.randn((b, k, d), generator=rng["normal"], device=device)
                # Row samples delta[b,k,:]=sigma*(L_cov xi_bk)^T, one sigma factor only.
                delta = sigma * (xi @ chol(cov, c.numerics).mT)
            with torch.set_grad_enabled(update):
                lp = model.decoder(delta, v, w).log_softmax(-1)
            model_seconds += timestamp(device) - proposal_start
            # Inverse CDF: first index whose cumulative probability exceeds the common uniform.
            cumulative = lp.detach().exp().cumsum(-1)
            actions = (cumulative <= uniform[..., None]).sum(-1).clamp_max(moves.size(1) - 1)
        else:
            actions = (uniform * moves.size(1)).long()
        chosen = moves[
            rows[:, None], actions
        ]  # [B,K,2] positional boundaries in the old incumbent.
        candidates = apply_moves(y, chosen)
        costs = tour_cost(x, candidates)
        if c.evaluation.verify_all_candidates:
            ok = feasible(candidates)
            if not ok.all():
                raise ValueError("Invalid sampled tour")
            verified += ok.sum(-1)
        sample_sum += costs.sum(-1)
        # Number of distinct action indices within each K-proposal batch, counting duplicates in budget.
        sorted_actions = actions.sort(-1).values
        unique += 1 + (sorted_actions[:, 1:] != sorted_actions[:, :-1]).sum(-1)
        if update:
            adaptation_start = timestamp(device)
            chosen_lp = lp.gather(-1, actions[..., None]).squeeze(
                -1
            )  # [B,K] only sampled log-probabilities.
            loss = policy_loss(costs, chosen_lp)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if s.adaptation.gradient_clip_norm is not None:
                # Frobenius-norm clipping independently on each W_b gradient [d,d].
                norms = w.grad.norm(dim=(-2, -1), keepdim=True).clamp_min(c.numerics.eps)
                w.grad.mul_((s.adaptation.gradient_clip_norm / norms).clamp_max(1))
            optimizer.step()
            model_seconds += timestamp(device) - adaptation_start
            with torch.no_grad():
                advantage = costs - (costs.sum(-1, keepdim=True) - costs) / (k - 1)
                pg += (advantage * chosen_lp).mean(-1)
                entropy -= (lp.exp() * lp).sum(-1).mean(-1)
            updates += 1
        for budget in audit:
            offset = budget - step * k
            if 0 < offset <= k:
                prefix = costs[:, :offset].amin(-1)
                trace_at[budget] = torch.where(
                    prefix < current - c.numerics.improvement_tolerance, prefix, current
                )
        best, index = costs.min(-1)
        improve = best < current - c.numerics.improvement_tolerance
        y = torch.where(improve[:, None], candidates[rows, index], y)
        current = torch.where(improve, best, current)
        trace.append(current)
        accepted += improve
        steps.set_postfix(cost=float(current.mean()), refresh=False)
        if (step + 1) % c.logging.metric_log_interval_steps == 0:
            logger.info(
                "%s batch %s budget %d mean incumbent %.*f",
                method,
                ids[0],
                (step + 1) * k,
                c.evaluation.log_float_precision,
                current.mean(),
            )
    seconds = timestamp(device) - tic
    if not feasible(y).all():
        raise ValueError("Invalid final tour")
    records = []
    for i, instance in enumerate(ids):
        records.append(
            dict(
                instance_id=instance,
                search_seed=seed,
                method=method,
                sigma=sigma,
                initial=float(initial[i]),
                final=float(current[i]),
                final_tour=y[i].tolist(),
                trace=[float(t[i]) for t in trace],
                requested_trace={j: float(t[i]) for j, t in trace_at.items()},
                accepted=int(accepted[i]),
                candidate_evaluations=s.iterations * k,
                initial_evaluations=1,
                decoded_proposals=s.iterations * k if learned else 0,
                batch_decoder_calls=s.iterations if learned else 0,
                batch_id=ids[0],
                batch_size=b,
                rng_seeds=rng_seeds,
                unique_within_steps=int(unique[i]),
                duplicates=s.iterations * k - int(unique[i]),
                feasibility_rate=(
                    float(verified[i]) / (s.iterations * k)
                    if c.evaluation.verify_all_candidates
                    else None
                ),
                mean_sample_cost=float(sample_sum[i]) / (s.iterations * k),
                init_batch_seconds=init_seconds,
                search_batch_seconds=seconds,
                model_batch_seconds=model_seconds,
                updates=updates,
                mean_pg=float(pg[i]) / updates if updates else None,
                mean_entropy=float(entropy[i]) / updates if updates else None,
                weight_change=(
                    float((w[i].detach() - model.decoder.weight.detach()).norm()) if adapt else None
                ),
            )
        )
    return records


def search(model, data, c, method, seed, sigma, global_cov, other=None):
    """Evaluate one method on all instances in stable order; each batch starts with fresh W and RNG."""
    results = []
    for i in progress(range(0, len(data.ids), c.search.batch_size), c, method):
        sl = slice(i, i + c.search.batch_size)
        results.extend(
            batch_search(
                model,
                data.coords[sl],
                data.tours[sl],
                data.ids[sl],
                c,
                method,
                seed,
                sigma,
                global_cov,
                None if other is None else other[sl],
            )
        )
    return results


def evaluate(c, path, dest):
    """Read the supplied test file, verify provenance, run paired methods, and save raw and summary data."""
    model, state = restore(c, path)
    logger.info(
        "test checkpoint %s | model seed %d | parameters %d",
        path,
        state["seed"],
        sum(p.numel() for p in model.parameters()),
    )
    test = split_data(c, "test")
    disjoint(test.fingerprints, *state["split_fingerprints"].values())
    methods = list(c.search.methods)
    if c.evaluation.include_optional_validation_tuned_isotropic:
        require("tuned_sigma" in state, "Checkpoint has no validation-selected sigma")
        methods.append("validation_tuned_isotropic")
    reference = None
    if c.evaluation.optimal_reference_filename:
        # Reference file must identify this ordered coordinate set and its exact solver/provenance.
        ref = json.loads((ROOT / c.evaluation.optimal_reference_filename).read_text())
        require(
            ref.get("provenance") and ref["fingerprints"] == test.fingerprints,
            "Unmatched reference provenance",
        )
        tours = torch.tensor(ref["optimal_tours"], device=test.coords.device)
        require(
            tours.shape == test.tours.shape and feasible(tours).all(), "Invalid reference tours"
        )
        reference = dict(zip(test.ids, tour_cost(test.coords, tours).tolist()))
    rows = []
    mappings = {}
    for seed in c.experiment.seeds_search:
        other = None
        if "shuffled_instance_metric" in methods:
            other, mapping = shuffle_bank(model, test, c, seed)
            mappings[seed] = dict(zip(test.ids, [test.ids[i] for i in mapping]))
        for method in progress(methods, c, "Test methods"):
            sigma = (
                state["tuned_sigma"] if method == "validation_tuned_isotropic" else c.search.sigma
            )
            records = search(model, test, c, method, seed, sigma, state["global_covariance"], other)
            for r in records:
                r["model_seed"] = state["seed"]
                if reference is not None:
                    optimal = reference[r["instance_id"]]
                    r["optimality_gap_percent"] = 100 * (r["final"] - optimal) / optimal
            rows.extend(records)
    # Audit after timing. Evaluate the persisted tour order by instance, outside the candidate budget.
    index = {name: i for i, name in enumerate(test.ids)}
    for i in range(0, len(rows), c.search.batch_size):
        batch = rows[i : i + c.search.batch_size]
        loc = [index[r["instance_id"]] for r in batch]
        tours = torch.tensor([r["final_tour"] for r in batch], device=test.coords.device)
        expected = test.coords.new_tensor([r["final"] for r in batch])
        require(
            feasible(tours).all()
            and torch.allclose(
                tour_cost(test.coords[loc], tours),
                expected,
                atol=c.numerics.feasibility_tolerance,
                rtol=0,
            ),
            "Final tour audit failed",
        )
    write_json(
        dest / "provenance.json",
        dict(
            post_search_audit_evaluations=len(rows),
            checkpoint=str(path),
            checkpoint_sha256=digest(path),
            train_val_fingerprints=state["split_fingerprints"],
            test_file=str(ROOT / c.data.test_filename),
            test_ids=test.ids,
            test_fingerprints=test.fingerprints,
            donor_ids=mappings,
        ),
    )
    save_raw(rows, c, dest)
    summarize(rows, c, dest)
    plots(dest, c)
    return rows


def main(argv=None):
    """Run held-out evaluation, or validation diagnostics for a saved checkpoint."""
    parser = parser_for(__doc__, ("evaluate", "diagnostics"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args(argv)
    with run_context(args) as (c, _, dest):
        checkpoint = args.checkpoint.resolve()
        if args.mode == "evaluate":
            evaluate(c, checkpoint, dest)
        else:
            model, state = restore(c, checkpoint)
            val = split_data(c, "val")
            require(
                val.fingerprints == state["split_fingerprints"]["val"],
                "Validation provenance differs",
            )
            diagnostics(model, val, c, dest)
            plots(dest, c)
    return dest


if __name__ == "__main__":
    main()

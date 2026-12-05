import numpy as np
import torch
from tqdm import tqdm

from losses.reconstruction import balanced_edge_bce, upper_labels
from problems.tsp.feasibility import global_decode
from problems.tsp.objective import distances, objective
from problems.tsp.operators import edge_set
from search.evolution_strategy import sparse_batch
from search.ledger import BudgetLedger
from training import effective_rank


@torch.inference_mode()
def representation(model, data, run, epoch, *, perturb=True, limit=None):
    model.eval()
    raw_codes, summary, paired = [], {}, []
    shape_only = not model.M.learn_scale
    for i in tqdm(range(min(len(data), limit or len(data))), desc="Representation", disable=None):
        d = data.d[i : i + 1]
        h, c = model.I(data.x[i : i + 1], d)
        y = torch.from_numpy(data.arrays["anchors"][i : i + 1]).long()
        if shape_only:
            _, distinct = np.unique(y[0].numpy(), axis=0, return_index=True)
            if len(distinct) < 2:
                continue
            y = y[:, np.sort(distinct)]
        u = model.encode_raw(h, d, y)
        raw_codes.append(u)
        # Tier-matched derangement for the four local optima and the two partial anchors.
        shuffled = u.roll(1, 1) if shape_only else u[:, [1, 0, 3, 2, 5, 6, 7, 4]]
        metrics = {}
        for label, code in (
            ("clean", u),
            ("shuffled", shuffled),
            ("zero_normalized", model.denormalize(torch.zeros_like(u))),
        ):
            logits = model.score_dense(*model.prepare_decoder(h, c, code), d)
            scores, edges = upper_labels(logits, y)
            n = y.size(-1)
            indices = scores.argsort(dim=-1, descending=True, stable=True)[...,:n]
            recall = float(edges.gather(-1, indices).float().mean())
            hard = [global_decode(s.numpy()) for s in logits[0]]
            overlap = np.mean(
                [len(edge_set(p) & edge_set(t.numpy())) / n for p, t in zip(hard, y[0])]
            )
            row = dict(
                epoch=epoch,
                instance=i,
                mode=label,
                top_n=recall,
                overlap=overlap,
                bce=float(
                    balanced_edge_bce(
                        logits, y, torch.ones_like(y[..., 0], dtype=torch.bool)
                    )
                ),
            )
            run.csv("representation", row)
            metrics[label] = row
            summary.setdefault(label, []).append(recall)
        paired.append(dict(instance=i, f1=metrics["clean"]["top_n"]-metrics["shuffled"]["top_n"],
                           bce=metrics["shuffled"]["bce"]-metrics["clean"]["bce"]))
        if perturb:
            rng = torch.Generator().manual_seed(101 + i)
            xi = torch.randn(1, 4, model.latent_dim, generator=rng)
            raw_d = distances(data.arrays["coords"][i])
            for slot, parent in enumerate(y[0].numpy()):
                z = model.normalize(u[:, slot : slot + 1])
                clean_logits = model.score_dense(
                    *model.prepare_decoder(h, c, u[:, slot : slot + 1]), d
                )
                clean_edges = edge_set(global_decode(clean_logits[0, 0].numpy()))
                for alpha in (0.0, 0.25, 0.5, 1.0, 2.0):
                    code = model.denormalize(z + alpha * model.scale.snapshot() * xi)
                    logits = model.score_dense(*model.prepare_decoder(h, c, code), d)
                    glob = [edge_set(global_decode(s.numpy())) for s in logits[0]]
                    repair = sparse_batch(model, h, c, d, parent, code, BudgetLedger())
                    results = [repair(j) for j in range(4)]
                    run.csv(
                        "perturbation",
                        dict(
                            epoch=epoch,
                            instance=i,
                            slot=slot,
                            alpha=alpha,
                            unique_cuts=len({r.cuts for r in results}),
                            unique_repaired=len({tuple(r.tour) for r in results}),
                            parent_overlap=np.mean(
                                [
                                    len(edge_set(parent) & edge_set(r.tour)) / n
                                    for r in results
                                ]
                            ),
                            global_overlap=np.mean(
                                [len(clean_edges & e) / n for e in glob]
                            ),
                            improving=np.mean(
                                [
                                    objective(raw_d, r.tour)
                                    < objective(raw_d, parent) - 1e-10
                                    for r in results
                                ]
                            ),
                        ),
                    )
            nb = torch.from_numpy(data.arrays["neighbors"][i]).long()
            codes = torch.cat(
                [model.encode_raw(h, d, t) for t in nb.view(1, -1, n).split(16, 1)], 1
            ).view(8, 16, model.latent_dim)
            disp = (model.normalize(codes) - model.normalize(u[0])[:, None]).norm(
                dim=-1
            )
            ok = torch.from_numpy(data.arrays["neighbor_valid"][i])
            for j in range(4):
                mask = ok[:, 4 * j : 4 * j + 4]
                values = disp[:, 4 * j : 4 * j + 4][mask]
                run.csv(
                    "latent_displacements",
                    dict(
                        epoch=epoch,
                        instance=i,
                        operator=j,
                        valid=len(values),
                        mean_norm=float(values.mean()) if len(values) else None,
                    ),
                )
    if shape_only:
        raw = torch.cat([u.flatten(0,1) for u in raw_codes]) if raw_codes else torch.empty(0, model.latent_dim)
        norm = model.normalize(raw)
        rank = effective_rank(norm) if len(raw) else 0.
        f1 = float(np.mean([r["f1"] for r in paired])) if paired else 0.
        bce = float(np.mean([r["bce"] for r in paired])) if paired else 0.
        result = dict(status="passed" if f1>0 and bce>0 and rank>0 else "representation_failed",
                      mean_f1_delta=f1, mean_bce_reduction=bce, weak_f1=f1<.02, paired=paired,
                      samples=len(raw), normalized_rank=rank,
                      variance=norm.var(0, unbiased=False).tolist() if len(raw) else [])
        run.json("representation_gate", result)
        return result
    raw = torch.cat(raw_codes)
    norm = model.normalize(raw)
    run.log(
        "latent_diagnostics",
        dict(
            epoch=epoch,
            instances=len(raw),
            raw_std=raw.flatten(0, 1).std(0, unbiased=False).tolist(),
            normalized_std=norm.flatten(0, 1).std(0, unbiased=False).tolist(),
            floor_hits=int((model.normalizer.snapshot().std <= 0.001).sum()),
            raw_rank=effective_rank(raw),
            normalized_rank=effective_rank(norm),
            within_raw_rank=effective_rank(raw - raw.mean(1, keepdim=True)),
            across_raw_rank=effective_rank(raw.mean(1)),
            within_normalized_rank=effective_rank(norm - norm.mean(1, keepdim=True)),
        ),
    )
    return {k: float(np.mean(v)) for k, v in summary.items()}

"""Train a chart and metric, prepare data, or orchestrate a controlled experiment."""

import csv
import json
import logging
from pathlib import Path
import shutil
import time

import torch

from losses.geometry import covariance, geometry_metrics
from losses.representation import representation_loss
from model import Model
from problem import disjoint, pairs, pool, split_data
from test import evaluate, search
from utils.checkpoint import anchor_matrices, restore
from utils.cli import digest, parser_for, run_context
from utils.config import ROOT, require
from utils.diagnostics import diagnostics
from utils.evaluation import plots, save_raw, summarize
from utils.logger import progress, setup, start, stream, write_csv, write_json

logger = logging.getLogger(__name__)


def epoch(model, data, c, stage, number, seed, optimizer):
    """Run one training/validation pass, weighting batch metrics by actual instance counts."""
    training = optimizer is not None
    device = data.coords.device
    name = "train" if training else "val"
    epoch_key = number if training else "fixed"
    order_rng = stream(seed, f"order/{stage}/{epoch_key}", device)
    order = (
        torch.randperm(len(data.ids), generator=order_rng, device=device)
        if training
        else torch.arange(len(data.ids), device=device)
    )
    rng = stream(seed, f"probes/{stage}/{epoch_key}", device)
    pool_rng = stream(
        seed,
        f"pool/{epoch_key if c.data.refresh_train_pool_each_epoch else 'fixed'}",
        device,
    )
    # Generate in stable instance order, independent of training shuffle and minibatch boundaries.
    moves_all = pool(
        pairs(c.data.num_nodes, device),
        len(order),
        c.data.candidate_pool_size,
        pool_rng,
    )
    totals = {}
    batches = progress(order.split(c.train.batch_size), c, f"{name} {stage} batches", nested=True)
    for ids in batches:
        x, y, moves = data.coords[ids], data.tours[ids], moves_all[ids]
        with torch.set_grad_enabled(training and stage == "chart"):
            ctx, z, v, dz = model(x, y, moves)
        with torch.set_grad_enabled(training):
            if stage == "chart":
                loss, stats = representation_loss(model, v, dz, rng, c)
            else:
                loss, stats = geometry_metrics(model, ctx, z, v, x, y, moves, rng, c)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        stats["loss"] = float(loss.detach())
        for key, value in stats.items():
            totals[key] = totals.get(key, 0) + len(ids) * value
        batches.set_postfix(loss=stats["loss"], refresh=False)
    return {f"{name}_{k}": v / len(order) for k, v in totals.items()}


def train(c, seed, train_data, val, dest):
    """Train both objectives, save stage checkpoints, history and train-only mean covariance."""
    disjoint(train_data.fingerprints, val.fingerprints)
    model = Model(c).to(c.experiment.device)
    nparams = sum(p.numel() for p in model.parameters())
    eigen = torch.linalg.eigvalsh(anchor_matrices(model, val, c))
    logger.info(
        "model %s params %d initial precision eigenvalue range %g..%g",
        model,
        nparams,
        eigen.min(),
        eigen.max(),
    )
    history = []
    ckpt = dest / c.train.checkpoint_dirname
    ckpt.mkdir(exist_ok=True)
    cfg = c.as_dict()
    for stage, count, lr in (
        ("chart", c.train.chart_epochs, c.train.chart_lr),
        ("geometry", c.train.geometry_epochs, c.train.geometry_lr),
    ):
        model.requires_grad_(stage == "chart")
        model.metric.requires_grad_(stage == "geometry")
        active = [p for p in model.parameters() if p.requires_grad]
        size = sum(p.numel() for p in active)
        logger.info("stage %s trainable %d frozen %d", stage, size, nparams - size)
        opt = torch.optim.Adam(active, lr=lr, weight_decay=c.train.weight_decay)
        for number in progress(range(1, count + 1), c, f"{stage} epochs"):
            tic = time.perf_counter()
            model.train(stage == "chart")
            model.metric.train(stage == "geometry")
            record = dict(stage=stage, stage_epoch=number, epoch=len(history) + 1)
            record.update(epoch(model, train_data, c, stage, number, seed, opt))
            if number % c.train.validate_every_epochs == 0 or number == count:
                model.eval()
                record.update(epoch(model, val, c, stage, number, c.train.val_probe_seed, None))
            record["seconds"] = time.perf_counter() - tic
            history.append(record)

            if number % 10 == 0:
                logger.info("epoch %s", record)
                write_csv(dest / "training_history.csv", history)
        payload = dict(
            version=2,
            stage=stage,
            seed=seed,
            config=cfg,
            weights=model.state_dict(),
            optimizer=opt.state_dict(),
            rng=torch.get_rng_state(),
            epoch=len(history),
            split_fingerprints=dict(train=train_data.fingerprints, val=val.fingerprints),
        )
        if stage == "geometry":
            model.eval()
            # Average covariance matrices over train anchors [N,d,d] -> [d,d], never average precisions.
            global_cov = covariance(anchor_matrices(model, train_data, c), c.numerics).mean(0)
            payload.update(global_covariance=global_cov, global_ids=train_data.ids)
            torch.save(
                dict(covariance=global_cov, ids=train_data.ids),
                dest / "global_covariance.pt",
            )
        filename = ckpt / ("chart.pt" if stage == "chart" else "final.pt")
        torch.save(payload, filename)
        logger.info("selected last %s epoch checkpoint %s", stage, filename)
    return filename


def fit(c, seed, dest):
    """Train on train/val only, save validation diagnostics and lock any tuned sigma before testing."""
    tr, val = (split_data(c, s, generate=True) for s in ("train", "val"))
    path = train(c, seed, tr, val, dest)
    model, state = restore(c, path)
    diagnostics(model, val, c, dest)
    if c.evaluation.include_optional_validation_tuned_isotropic:
        scores = {}
        for sigma in progress(c.search.sigma_grid, c, "Validation sigma"):
            values = [
                r["final"]
                for seed_search in c.experiment.seeds_search
                for r in search(
                    model, val, c, "isotropic", seed_search, sigma, state["global_covariance"]
                )
            ]
            scores[sigma] = sum(values) / len(values)
        # Grid order resolves validation ties deterministically.
        state["tuned_sigma"] = min(scores, key=scores.get)
        state["validation_grid_costs"] = scores
        torch.save(state, path)
        logger.info("validation sigma scores %s selected %s", scores, state["tuned_sigma"])
    plots(dest, c)
    return path


def experiment(c, path, dest, resume=False):
    """Run seeds independently; reuse a completed seed only after checking configuration, data and artifacts."""
    rows = []
    split_paths = [ROOT / getattr(c.data, s + "_filename") for s in ("train", "val", "test")]
    for seed in progress(c.experiment.seeds, c, "Experiment seeds"):
        folder = dest / f"seed-{seed}"
        setup(c, seed)
        start(c, path, folder)
        done = folder / "complete.json"
        checkpoint = folder / c.train.checkpoint_dirname / "final.pt"
        try:
            if resume and done.exists():
                info = json.loads(done.read_text())
                require(
                    info["config"] == c.as_dict()
                    and info["checkpoint"] == digest(checkpoint)
                    and info["raw"] == digest(folder / "raw_results.json")
                    and info["splits"] == [digest(p) for p in split_paths],
                    "Resume identity mismatch",
                )
                records = json.loads((folder / "raw_results.json").read_text())
            else:
                checkpoint = fit(c, seed, folder)
                records = evaluate(c, checkpoint, folder)
                write_json(
                    done,
                    dict(
                        config=c.as_dict(),
                        checkpoint=digest(checkpoint),
                        raw=digest(folder / "raw_results.json"),
                        splits=[digest(p) for p in split_paths],
                    ),
                )
            rows.extend(records)
            logger.info("seed %d complete %s", seed, folder)
        except Exception:
            logger.exception("seed %d failed", seed)
            raise
    start(c, path, dest)
    save_raw(rows, c, dest)
    summarize(rows, c, dest)
    plots(dest, c)
    return rows


def export_smoke(c, checkpoint, dest, rows, out):
    """Export the legacy one-seed JSON report and its associated v2 checkpoint."""
    # Preserve the prototype export keys while including the complete v2 records.
    legacy = dict(
        random_2opt="random",
        isotropic="iso",
        scale_matched_isotropic="scale",
        shape_only="shape",
        isotropic_adapt="iso_adapt",
    )
    results, times = {}, {}
    for method in dict.fromkeys(r["method"] for r in rows):
        subset = [r for r in rows if r["method"] == method]
        key = legacy.get(method, method)
        results[key] = dict(
            start=[r["initial"] for r in subset],
            end=[r["final"] for r in subset],
            curves=[r["trace"] for r in subset],
        )
        times[key] = sum(
            (r["search_batch_seconds"] + r["init_batch_seconds"]) / r["batch_size"] for r in subset
        )

    with (dest / "training_history.csv").open() as f:
        history = list(csv.DictReader(f))
    params = sum(p.numel() for p in restore(c, checkpoint)[0].parameters())
    write_json(
        out,
        dict(
            config=c.as_dict(),
            params=params,
            hist=history,
            results=results,
            times=times,
            train_s=sum(float(r["seconds"]) for r in history),
            records=rows,
        ),
    )
    shutil.copyfile(checkpoint, str(out) + ".pt")


def main(argv=None):
    """Run training by default; additional modes prepare data or execute end-to-end experiments."""
    parser = parser_for(__doc__, ("train", "generate", "experiment", "smoke"))
    parser.add_argument("--resume", type=Path, help="Completed or interrupted experiment directory")
    parser.add_argument("--out", type=Path, help="Legacy JSON export in smoke mode")
    parser.add_argument("--train", type=int, help="Train split size in smoke mode")
    parser.add_argument("--test", type=int, help="Test split size in smoke mode")
    args = parser.parse_args(argv)
    if args.resume and args.mode != "experiment":
        parser.error("--resume requires experiment mode")
    if args.mode != "smoke" and any(v is not None for v in (args.out, args.train, args.test)):
        parser.error("--out, --train and --test require smoke mode")
    for split in ("train", "test"):
        size = getattr(args, split)
        if size is not None:
            args.overrides.append(f"data.{split}_size={size}")
    with run_context(args) as (c, seed, dest):
        if args.mode == "generate":
            tr, val = (split_data(c, s, generate=True) for s in ("train", "val"))
            disjoint(tr.fingerprints, val.fingerprints)
        elif args.mode == "experiment":
            experiment(c, args.config, dest, bool(args.resume))
        else:
            checkpoint = fit(c, seed, dest)
            if args.mode == "smoke":
                rows = evaluate(c, checkpoint, dest)
                if args.out:
                    export_smoke(c, checkpoint, dest, rows, args.out)
    return dest


if __name__ == "__main__":
    main()

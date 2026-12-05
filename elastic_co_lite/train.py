import argparse
import json
import logging
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from tqdm import tqdm

from artifacts import Run, configure, file_hash, read_config
from data.dataset import Dataset, generate
from models.model import ElasticCO
from training import gradient_norms, joint_losses


def load_datasets(manifest):
    data = {}
    for split, meta in manifest["splits"].items():
        if file_hash(meta["path"]) != meta["sha256"]:
            raise ValueError("offline pool fingerprint mismatch")
        with np.load(meta["path"]) as arrays:
            data[split] = Dataset(dict(arrays))
    return data


def train(cfg, run, data, manifest, deadline, *, resume=None, epoch_callback=None):
    logger = logging.getLogger(__name__)
    tc = cfg["training"]
    seed = cfg["experiment"]["seed"]
    m = ElasticCO(cfg["model"])
    opt = torch.optim.AdamW(
        m.parameters(),
        lr=tc["lr"],
        betas=tuple(tc["betas"]),
        eps=tc["eps"],
        weight_decay=tc["weight_decay"],
    )
    epoch = batch_index = step = 0
    best = None
    if resume:
        state = torch.load(resume, map_location="cpu", weights_only=False)
        if state["config"] != cfg or state["dataset_manifest"] != manifest:
            raise ValueError("resume requires original config and dataset")
        m.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        epoch, batch_index, step, best = (
            state[k] for k in ("epoch", "batch_index", "step", "best_score")
        )
        torch.set_rng_state(state["torch_rng"])
        np.random.set_state(state["numpy_rng"])
        random.setstate(state["python_rng"])

    def checkpoint(name):
        run.checkpoint(
            name,
            dict(
                config=cfg,
                model=m.state_dict(),
                optimizer=opt.state_dict(),
                epoch=epoch,
                batch_index=batch_index,
                step=step,
                best_score=best,
                anchor_schedule="deterministic keyed cycle/offset, seed and cursor stored",
                torch_rng=torch.get_rng_state(),
                numpy_rng=np.random.get_state(),
                python_rng=random.getstate(),
                dataset_manifest=manifest,
            ),
        )
        stats = m.normalizer.snapshot()
        run.json(
            "normalizer_stats",
            dict(
                step=step,
                mean=stats.mean.tolist(),
                std=stats.std.tolist(),
                floor_hits=int((stats.std <= 0.001).sum()),
                sigma_ref=float(m.scale.snapshot()),
                scale_initialized=bool(m.scale.initialized),
            ),
        )

    started = perf_counter()
    logger.info(
        "Training started: epochs=%d max_updates=%d", tc["epochs"], tc["max_updates"]
    )
    checkpoint("last")
    status = "interrupted"
    try:
        while epoch < tc["epochs"]:
            m.train()
            batches = (len(data["train"]) + tc["batch_size"] - 1) // tc["batch_size"]
            for j, batch in enumerate(
                tqdm(
                    data["train"].batches(seed, epoch, tc["batch_size"], True),
                    total=batches,
                    desc=f"Epoch {epoch + 1}/{tc['epochs']}",
                    unit="batch",
                )
            ):
                if j < batch_index:
                    continue
                if perf_counter() >= deadline:
                    break
                t = perf_counter()
                opt.zero_grad(set_to_none=True)
                rec, geo, log = joint_losses(m, batch, tc["neighbor_chunk_size"])
                if step % tc["grad_diagnostic_interval"] == 0:
                    log.update(
                        step=step,
                        rec_grad=gradient_norms(rec, m),
                        weighted_geo_grad=gradient_norms(0.1 * geo, m),
                    )
                loss = rec + 0.1 * geo
                if not torch.isfinite(loss):
                    raise FloatingPointError("nonfinite joint loss")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    m.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                step += 1
                batch_index = j + 1
                run.log(
                    "train",
                    dict(
                        epoch=epoch + 1,
                        batch=j,
                        grad_norm=float(norm),
                        seconds=perf_counter() - t,
                        **log,
                    ),
                )
            if batch_index < batches:
                break
            epoch += 1
            batch_index = 0
            m.eval()
            with torch.inference_mode():
                for j, batch in enumerate(
                    data["val"].batches(seed, 0, tc["batch_size"], False)
                ):
                    if perf_counter() >= deadline:
                        break
                    _, _, log = joint_losses(m, batch)
                    run.csv("val", dict(epoch=epoch, batch=j, **log))
            logger.info("Completed epoch %d at step %d", epoch, step)
            checkpoint("last")
            if epoch_callback and perf_counter() < deadline:
                score = epoch_callback(m, epoch, step)
                if score is not None and (best is None or score > best):
                    best = score
                    checkpoint("best_val")
        status = (
            "completed"
            if epoch == tc["epochs"] or step == tc["max_updates"]
            else "deadline"
        )
    except BaseException as error:
        status = (
            "interrupted"
            if isinstance(error, (KeyboardInterrupt, TimeoutError))
            else "failed"
        )
        logger.exception("Training %s", status)
        raise
    finally:
        checkpoint("last")
        run.json(
            "training_progress",
            dict(
                epochs=epoch,
                steps=step,
                next_batch=batch_index,
                best_score=best,
                elapsed_s=perf_counter() - started,
            ),
        )
        logger.info(
            "Training %s: epochs=%d steps=%d elapsed=%.2fs",
            status,
            epoch,
            step,
            perf_counter() - started,
        )
    return m.eval(), status


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/smoke_tsp100.yaml")
    parser.add_argument("--resume")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--max-hours", type=float, default=4.0)
    args = parser.parse_args()
    cfg = read_config(args.config)
    if args.seed is not None:
        cfg["experiment"]["seed"] = args.seed
    if args.threads:
        cfg["experiment"]["num_threads"] = args.threads
    configure(cfg["experiment"]["seed"], cfg["experiment"]["num_threads"])
    if not 0 < args.max_hours <= 4:
        parser.error("training pilot cap is four hours")
    deadline = perf_counter() + args.max_hours * 3600
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        cfg["experiment"]["pilot_walltime_hours"] = state["config"]["experiment"][
            "pilot_walltime_hours"
        ]
        if cfg != state["config"]:
            raise ValueError("resume configuration differs from the checkpoint")
    run = Run.create(cfg, "train")
    if args.resume:
        manifest = state["dataset_manifest"]
        data = load_datasets(manifest)
        run.json("dataset_manifest", manifest)
        source_best = Run(Path(args.resume).parent).file("best_val", "pt")
        if source_best.is_file() and state["best_score"] is not None:
            best = torch.load(source_best, map_location="cpu", weights_only=False)
            if (
                best["step"] <= state["step"]
                and best["best_score"] == state["best_score"]
            ):
                run.checkpoint("best_val", best)
    else:
        data, manifest = generate(cfg, run, deadline)

    def monitor(model, epoch, step):
        if cfg["problem"]["size"] == 100:
            if epoch % 5 == 0 and perf_counter() < deadline:
                from evaluation.representation import representation

                representation(model, data["val"], run, epoch, limit=16)
            if epoch % 10 == 0 and perf_counter() < deadline:
                from evaluation.fixed_budget import selection_score

                return selection_score(model, data["val"], run, epoch, deadline)
        return None

    train(
        cfg, run, data, manifest, deadline, resume=args.resume, epoch_callback=monitor
    )
    print(run.path)


if __name__ == "__main__":
    main()

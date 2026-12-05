import argparse
import json
import traceback
from time import perf_counter

import numpy as np
import torch

from elastic_co_lite.artifacts import Run, configure, read_config
from elastic_co_lite.data.dataset import generate
from elastic_co_lite.evaluation.profiling import profile100
from elastic_co_lite.evaluation.representation import representation
from elastic_co_lite.models.model import ElasticCO
from elastic_co_lite.search.evolution_strategy import solve
from elastic_co_lite.train import train


def execute(cfg, run, start, deadline, pilot):
    data, manifest = generate(cfg, run, min(deadline, perf_counter() + 25 * 60))
    debug = cfg["problem"]["size"] == 20

    def monitor(m, epoch, step):
        if debug:
            return None
        if epoch % 5 == 0 and perf_counter() < deadline:
            representation(m, data["val"], run, epoch, limit=16)
        if epoch % 10 == 0 and perf_counter() < deadline:
            from elastic_co_lite.evaluation.fixed_budget import selection_score

            return selection_score(m, data["val"], run, epoch, deadline)
        return None

    model, status = train(
        cfg,
        run,
        data,
        manifest,
        min(deadline, perf_counter() + 110 * 60),
        epoch_callback=monitor,
    )
    progress = json.loads(run.file("training_progress", "json").read_text())
    if debug:
        before = model.state_dict()
        reloaded = ElasticCO(cfg["model"])
        reloaded.load_state_dict(
            torch.load(run.file("last", "pt"), weights_only=False)["model"]
        )
        assert all(torch.equal(before[k], v) for k, v in reloaded.state_dict().items())
        train_signal = representation(
            reloaded, data["train"], run, "train_final", perturb=False
        )
        val_signal = representation(reloaded, data["val"], run, "val_final")
        rows = [
            json.loads(line)
            for line in run.file("train", "jsonl").read_text().splitlines()
        ]
        run.json(
            "debug_result",
            dict(
                train=train_signal,
                val=val_signal,
                rec_first20=float(np.mean([r["rec"] for r in rows[:20]])),
                rec_last20=float(np.mean([r["rec"] for r in rows[-20:]])),
                checkpoint_reload=True,
            ),
        )
        for mode in (
            "isotropic",
            "trace_matched",
            "full_geometry",
            "ils_double_bridge",
        ):
            trace = solve(
                data["val"].arrays["coords"][0],
                reloaded,
                mode,
                instance=0,
                seed=42,
                candidate_budget=5,
            )
            run.log("debug_search", dict(mode=mode, **trace))
        profile100(cfg, run, deadline)
        detail = f"Training recall {train_signal}. Validation recall {val_signal}."
    else:
        from elastic_co_lite.evaluate import pilot_evaluation

        detail = pilot_evaluation(cfg, run, data, model, deadline, progress)
    elapsed = perf_counter() - start
    run.json("status", dict(status=status, elapsed_seconds=elapsed, **progress))
    report = (
        f"# ELASTIC-CO Lite TSP{cfg['problem']['size']}\n\n"
        f"Run {run.path.name}. CPU execution took {elapsed:.2f} seconds. "
        f"Completed {progress['steps']} updates and {progress['epochs']} epochs.\n\n"
        f"The three-feature adapter yields {sum(model.counts().values()):,} trainable parameters.\n\n{detail}\n"
    )
    run.file("REPORT", "md").write_text(report, encoding="utf-8")
    (run.path / "REPORT.md").write_text(report, encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--split", choices=["val"], default="val")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--max-hours", type=float, default=4.0)
    p.add_argument("--seed", type=int)
    p.add_argument("--threads", type=int)
    args = p.parse_args()
    if not 0 < args.max_hours <= 4:
        p.error("pilot time cap must be in (0,4] hours")
    cfg = read_config(args.config)
    if args.seed is not None:
        cfg["experiment"]["seed"] = args.seed
    if args.threads:
        cfg["experiment"]["num_threads"] = args.threads
    cfg["experiment"]["pilot_walltime_hours"] = args.max_hours
    start = perf_counter()
    configure(cfg["experiment"]["seed"], cfg["experiment"]["num_threads"])
    run = Run.create(cfg, cfg["experiment"]["name"])
    print(run.path, flush=True)
    try:
        execute(cfg, run, start, start + 3600 * args.max_hours, args.pilot)
    except BaseException as err:
        elapsed = perf_counter() - start
        run.json(
            "status",
            dict(
                status=(
                    "interrupted"
                    if isinstance(err, (KeyboardInterrupt, TimeoutError))
                    else "failed"
                ),
                elapsed_seconds=elapsed,
                error=repr(err),
                traceback=traceback.format_exc(),
            ),
        )
        run.file("REPORT", "md").write_text(
            f"# Interrupted experiment\n\nElapsed {elapsed:.2f} seconds.\n\n"
            + traceback.format_exc(),
            encoding="utf-8",
        )
        raise


if __name__ == "__main__":
    main()

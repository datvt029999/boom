import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import yaml

from artifacts import Run, configure, file_hash
from data.generate_instances import coordinates
from evaluation.direction_test import directions
from evaluation.fixed_budget import (
    benchmark,
    calibrate,
    selection_score,
    summarize,
)
from evaluation.plots import plots
from evaluation.representation import representation
from evaluation.references import verified_references
from evaluation.statistics import paired_interval
from models.model import ElasticCO
from search.controls import shape_bank
from search.evolution_strategy import ILS, NEURAL_MODES
from train import load_datasets


def initial_lock(cfg, checkpoint, bank_path):
    return dict(
        checkpoint=str(checkpoint),
        checkpoint_sha256=file_hash(checkpoint),
        bank_path=str(bank_path),
        bank_sha256=file_hash(bank_path),
        data_seed=cfg["experiment"]["seed"],
        alpha={"full_geometry": 1.0, "isotropic": 1.0},
        alpha_tuned=False,
        targets_pct=[0.5, 1.0, 2.0],
        primary_target_pct=1.0,
        target_basis="relative_improvement",
        target_selection="1% relative to post-init cost, fixed before viewing test",
        split_used_for_calibration="val",
        policy="local_repair",
        q=4,
        k_cut=6,
        post_cap=5,
        shuffle_solver="train anchor",
        shuffle_fixed_anchor="distinct within-instance anchor, closest cost",
        tuning_score="mean relative gain after 128 issued proposals; ties prefer alpha=1 then smaller multiplier",
        reference_manifest=None,
    )


def check_lock(lock, checkpoint):
    if (
        lock["checkpoint_sha256"] != file_hash(checkpoint)
        or lock["bank_sha256"] != file_hash(lock["bank_path"])
        or lock["split_used_for_calibration"] != "val"
        or lock["policy"] != "local_repair"
        or (lock["q"], lock["k_cut"]) != (4, 6)
    ):
        raise ValueError("locked evaluation metadata mismatch")
    if not all(a in (0.5, 1.0, 2.0) for a in lock["alpha"].values()):
        raise ValueError("invalid calibrated multiplier")
    if lock.get("reference_manifest") and file_hash(
        lock["reference_manifest"]
    ) != lock.get("reference_sha256"):
        raise ValueError("reference manifest fingerprint mismatch")


def load_test_coordinates(path, size):
    coords = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(coords, torch.Tensor):
        raise ValueError("test coordinates must be a torch.Tensor")
    coords = coords.numpy()
    if coords.ndim != 3 or coords.shape[1:] != (size, 2) or len(coords) == 0:
        raise ValueError(
            f"expected nonempty test coordinates with shape [M, {size}, 2]"
        )
    if not np.isfinite(coords).all():
        raise ValueError("test coordinates contain nonfinite values")
    return coords


def summarize_directions(run, rows):
    output = []
    for exp in ("oracle", "direction"):
        for post in (0, 5):
            for q in (1, 4, 8, 16, 32):
                selected = [
                    r
                    for r in rows
                    if (r["experiment"], r["post_cap"], r["q"]) == (exp, post, q)
                ]
                for full, base in (
                    [
                        ("oracle", "oracle_trace_matched"),
                        ("oracle_at_learned_trace", "full_geometry"),
                        ("full_geometry", "trace_matched"),
                    ]
                    if exp == "oracle"
                    else [
                        ("full_geometry", k)
                        for k in (
                            "trace_matched",
                            "global_trace_matched",
                            "shuffled_trace_matched",
                            "isotropic",
                        )
                    ]
                ):
                    for metric in ("p_imp", "eri", "best_imp"):
                        stats = paired_interval(selected, metric, base, full)
                        if not stats["instances"]:
                            continue
                        row = dict(
                            experiment=exp,
                            post_cap=post,
                            q=q,
                            full=full,
                            baseline=base,
                            metric=metric,
                            **stats,
                        )
                        run.csv("direction_summary", row)
                        output.append(row)
    return output


def pilot_report(
    cfg, run, progress, rep, directions_summary, summary, lock, selected, times
):
    rows = [json.loads(r) for r in run.file("train", "jsonl").read_text().splitlines()]
    counts = json.loads(run.file("param_counts", "json").read_text())
    model_cfg = cfg["model"]
    text = [
        "## Research question",
        "",
        "Does state-dependent covariance reduce proposals and inclusive CPU time to a fixed tour quality?",
        "",
        f"The model uses I/E/M/D counts of {counts['I']:,} / {counts['E']:,} / {counts['M']:,} / {counts['D']:,} "
        f"({counts['total']:,} total). Hidden/context/latent widths are {model_cfg['hidden_dim']}/"
        f"{model_cfg['context_dim']}/{model_cfg['latent_dim']}; metric rank is {model_cfg['metric']['rank']}. "
        f"All {progress['steps']} updates used balanced reconstruction BCE plus 0.1 times forward Gaussian KL. "
        f"The first and last batch BCE were {rows[0]['rec']:.5f} and {rows[-1]['rec']:.5f}. "
        f"The corresponding KL values were {rows[0]['geo']:.5f} and {rows[-1]['geo']:.5f}.",
        "",
        f"Evaluation used {selected.name}. The selection score was mean validation improvement averaged over "
        "the full and trace controls after 128 proposals. Ties retained the earlier epoch.",
        "",
        f"The validation edge recalls on all 50 instances were {rep}. All global and repaired tours passed the cycle checks.",
        "",
        f"Validation multipliers were {lock['alpha']}. Grid completed: {lock['alpha_tuned']}. "
        "E1 and E2 used a common pre-calibration multiplier of 1.0. "
        "Oracle cases require at least one positive, nonzero-displacement independent neighbor. "
        "The direction comparisons use paired instance-cluster bootstrap intervals (2,000 resamples).",
        "",
        "## Fixed-parent effects",
        "",
        "Mean paired absolute differences in BestImp@4, in relative-improvement units.",
        "",
        "| Comparison | 2-opt cap | Instances | Difference | 95% CI |",
        "|---|---:|---:|---:|---|",
    ]
    for r in directions_summary:
        if (
            r["q"] == 4
            and r["metric"] == "best_imp"
            and (r["experiment"] == "direction" or r["full"] == "oracle")
        ):
            text.append(
                f"| {r['full']} vs {r['baseline']} | {r['post_cap']} | {r['instances']} | "
                f"{r['estimate']:.6g} | [{r['low']:.6g}, {r['high']:.6g}] |"
            )
    text += [
        "",
        "## Matched validation search",
        "",
        "Independent 128-proposal and 1-second runs include features, initialization, encoding, sparse repair and bounded 2-opt. "
        "The ILS row uses double-bridge offspring. All methods use four proposals per generation and strict improvement. "
        "A negative cost change denotes a better tour. No reference tours were supplied. All targets use the actual post-initialization cost.",
        "",
        "| Mode | Mean cost change at 128 (%) | 1% hits at 1 s | Mean capped seconds | Median time to 1% |",
        "|---|---:|---:|---:|---|",
    ]
    for h in summary:
        if (h["metric"], h["post_cap"], h["budget_kind"], h["level"]) != (
            "capped_effort",
            5,
            "time",
            1.0,
        ):
            continue
        e = next(
            (
                r
                for r in summary
                if (r["metric"], r["post_cap"], r["budget_kind"], r["level"], r["mode"])
                == ("quality_pct", 5, "candidate", 128, h["mode"])
            ),
            None,
        )
        text.append(
            f"| {h['mode']} | {e['mean'] if e else 'missing'} | {h['hit_rate']:.3f} | "
            f"{h['mean']:.4f} | {h['median_to_target'] if h['median_to_target'] is not None else 'not reached'} |"
        )
    text += [
        "",
        "## Scope and decision",
        "",
        "These are validation pilot observations from a single search seed. The held-out 100-instance, three-seed protocol "
        "has a separate compute budget. Reference-gap benchmarking is unavailable. "
        "The iterative shuffled control uses an independent training state. The fixed-parent shuffle uses a distinct tour of the same instance.",
        "",
        f"Measured evaluation-stage seconds: {times}. The NumPy 2-opt kernel forms a dense delta workspace and "
        "ranks the legal pairs. Delta checks count legal comparisons. Objective calls include exact recomputations inside 2-opt. "
        "The local stage includes those recomputations. Timings are end-to-end wall-clock observations on this host.",
    ]
    return "\n".join(text)


def pilot_evaluation(cfg, run, data, model, deadline, progress):
    times = {}
    started = perf_counter()
    best = run.file("best_val", "pt")
    last = run.file("last", "pt")
    if progress["epochs"] not in (10, 20, 30) and perf_counter() < deadline:
        score = selection_score(model, data["val"], run, "final_partial", deadline)
        if score is not None and (
            progress["best_score"] is None or score > progress["best_score"]
        ):
            state = torch.load(last, weights_only=False)
            state["best_score"] = score
            run.checkpoint("best_val", state)
    checkpoint = best if best.exists() else last
    model.load_state_dict(torch.load(checkpoint, weights_only=False)["model"])
    model.eval()
    bank = shape_bank(model, data["train"], run, file_hash(checkpoint))
    lock = initial_lock(cfg, checkpoint, run.file("shape_bank", "pt"))
    run.json(
        "references",
        dict(
            source=None,
            proven_optimal=False,
            available=False,
            target_basis=lock["target_basis"],
            reason="no independent raw-distance reference supplied",
        ),
    )
    coords = data["val"].arrays["coords"][:16]
    times["setup_and_shape_bank"] = perf_counter() - started
    started = perf_counter()
    rep = representation(model, data["val"], run, "selected", perturb=False)
    times["E0"] = perf_counter() - started
    rows = []
    for exp in ("oracle", "direction"):
        started = perf_counter()
        rows.extend(
            directions(
                model,
                coords,
                run,
                lock,
                bank,
                split="val",
                experiment=exp,
                pilot=True,
                deadline=deadline,
            )
        )
        times[exp] = perf_counter() - started
    ds = summarize_directions(run, rows)
    t = perf_counter()
    lock["alpha"], lock["alpha_tuned"] = calibrate(
        model, coords, run, deadline, cfg["experiment"]["seed"]
    )
    run.yaml("eval_locked", lock)
    times["calibration"] = perf_counter() - t
    t = perf_counter()
    fixed, hits, profiles = benchmark(
        model, coords, run, lock, bank, pilot=True, deadline=deadline
    )
    summary = summarize(run, fixed, hits)
    times["E3_E4_E5"] = perf_counter() - t
    plots(run, fixed, hits, profiles, rows, lock["primary_target_pct"])
    run.json("evaluation_times", times)
    return pilot_report(cfg, run, progress, rep, ds, summary, lock, checkpoint, times)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument(
        "--experiment",
        required=True,
        choices=("representation", "oracle", "direction", "calibrate", "benchmark"),
    )
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--test-coords", type=Path)
    p.add_argument("--locked-config", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--max-hours", type=float, default=None)
    p.add_argument("--threads", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--candidate-budget", type=int)
    p.add_argument("--time-budget", type=float)
    p.add_argument("--post-2opt-cap", type=int)
    p.add_argument("--modes", nargs="+", choices=(*NEURAL_MODES, ILS))
    args = p.parse_args()
    if args.test_coords and args.split != "test":
        p.error("--test-coords requires --split test")
    if args.split == "test" and (
        args.experiment == "calibrate" or not args.locked_config
    ):
        p.error("test requires a validation lock; calibration is validation-only")
    if args.experiment == "calibrate" and args.locked_config:
        p.error("calibration produces a new lock")
    if args.split == "test" and args.experiment == "representation":
        p.error("E0 uses validation reconstruction pools")
    if args.post_2opt_cap is not None and args.post_2opt_cap < 0:
        p.error("postprocessing cap must be nonnegative")
    if args.experiment != "benchmark" and any(
        v is not None for v in (args.modes, args.candidate_budget, args.time_budget)
    ):
        p.error("mode and search-budget overrides apply to iterative benchmarks")
    if args.max_hours is not None and (
        args.max_hours <= 0 or (args.pilot and args.max_hours > 4)
    ):
        p.error("expected a positive time cap, at most four hours for a pilot")
    start = perf_counter()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = state["config"]
    configure(
        args.seed if args.seed is not None else cfg["experiment"]["seed"],
        args.threads or cfg["experiment"]["num_threads"],
    )
    data = load_datasets(state["dataset_manifest"])
    model = ElasticCO(cfg["model"]).eval()
    model.load_state_dict(state["model"])
    run = Run.create(cfg, f"{args.split}_{args.experiment}")
    run.json(
        "evaluation_options",
        {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    )
    if cfg["training"].get("protocol") == "two_stage":
        from evaluation.controlled import evaluate_profile

        if any(
            v is not None
            for v in (
                args.threads,
                args.seed,
                args.modes,
                args.candidate_budget,
                args.time_budget,
                args.post_2opt_cap,
            )
        ):
            p.error(
                "controlled evaluations take scientific settings from the resolved training config and validation lock"
            )
        if args.split == "test" and args.pilot:
            p.error("the locked test split uses all predeclared instances")
        test_coords = (
            load_test_coordinates(args.test_coords, cfg["problem"]["size"])
            if args.test_coords
            else None
        )
        deadline = start + min(args.max_hours or 4.0, 4.0) * 3600
        try:
            evaluate_profile(
                cfg,
                model,
                data,
                run,
                args.checkpoint,
                state,
                deadline,
                args.experiment,
                args.split,
                args.pilot,
                args.locked_config,
                test_coords=test_coords,
            )
        except BaseException as exc:
            run.record("failed", error=repr(exc))
            raise
        run.record("completed", elapsed_seconds=perf_counter() - start)
        return
    if args.locked_config:
        lock = yaml.safe_load(args.locked_config.read_text())
        check_lock(lock, args.checkpoint)
        bank = torch.load(lock["bank_path"], weights_only=False)
    else:
        bank = shape_bank(model, data["train"], run, file_hash(args.checkpoint))
        lock = initial_lock(cfg, args.checkpoint, run.file("shape_bank", "pt"))
    if args.split == "val":
        coords = data["val"].arrays["coords"]
    elif args.test_coords:
        coords = load_test_coordinates(args.test_coords, cfg["problem"]["size"])
    else:
        coords = np.stack(
            [
                coordinates(lock["data_seed"], cfg["problem"]["size"], "test", i)
                for i in range(cfg["data"]["test_instances"])
            ]
        )
    if args.pilot:
        coords = coords[:16]
    references = None
    if lock.get("reference_manifest"):
        if args.split != lock["reference_split"]:
            p.error("reference manifest and evaluation split disagree")
        references = verified_references(lock["reference_manifest"], coords)
    deadline = start + (
        args.max_hours * 3600
        if args.max_hours is not None
        else (4 * 3600 if args.pilot else float("inf"))
    )
    seeds = [args.seed] if args.seed is not None else None
    setup_time = perf_counter() - start
    if args.experiment == "representation":
        representation(model, data["val"], run, "standalone", limit=len(coords))
    elif args.experiment == "calibrate":
        lock["alpha"], lock["alpha_tuned"] = calibrate(model, coords, run, deadline)
        run.yaml("eval_locked", lock)
    elif args.experiment == "benchmark":
        fixed, hits, profiles = benchmark(
            model,
            coords,
            run,
            lock,
            bank,
            pilot=args.pilot,
            deadline=deadline,
            modes=args.modes,
            seed_list=seeds,
            candidate_budget=args.candidate_budget,
            time_budget=args.time_budget,
            post_cap=args.post_2opt_cap,
            references=references,
        )
        summarize(run, fixed, hits)
        plots(run, fixed, hits, profiles, [], lock["primary_target_pct"])
    else:
        rows = directions(
            model,
            coords,
            run,
            lock,
            bank,
            split=args.split,
            experiment=args.experiment,
            pilot=args.pilot,
            deadline=deadline,
            seed_list=seeds,
            post_caps=(0, 5) if args.post_2opt_cap is None else (args.post_2opt_cap,),
        )
        summarize_directions(run, rows)
        plots(run, [], [], [], rows, lock["primary_target_pct"])
    run.json(
        "status",
        dict(
            elapsed_s=perf_counter() - start,
            setup_s=setup_time,
            status="deadline" if perf_counter() >= deadline else "completed",
        ),
    )
    print(run.path)


if __name__ == "__main__":
    main()

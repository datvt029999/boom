"""Score frozen blind validation traces against independent offline routing references."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml

from artifacts import Run, configure, file_hash
from evaluation.fixed_budget import summarize
from evaluation.plots import plots
from evaluation.references import verified_references
from evaluation.time_to_target import budget_rows
from problems.tsp.objective import distances, objective
from problems.tsp.operators import canonical, feasible


def heuristic_reference(coords, seed, seconds):
    from ortools import __version__
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2

    started = perf_counter()
    raw = distances(coords)
    depot = int(np.random.default_rng(seed).integers(len(coords)))
    manager = pywrapcp.RoutingIndexManager(len(coords), 1, depot)
    routing = pywrapcp.RoutingModel(manager)
    routing.solver().ReSeed(seed)
    # Integer costs are private to the independent reference solver.
    routing.SetArcCostEvaluatorOfAllVehicles(
        routing.RegisterTransitMatrix(np.rint(1e8 * raw).astype(np.int64).tolist())
    )
    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    )
    params.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    params.time_limit.FromMilliseconds(round(1000 * seconds))
    answer = routing.SolveWithParameters(params)
    if answer is None:
        raise RuntimeError(
            "independent reference solver exhausted its budget without a tour"
        )
    idx, tour = routing.Start(0), []
    while not routing.IsEnd(idx):
        tour.append(manager.IndexToNode(idx))
        idx = answer.Value(routing.NextVar(idx))
    tour = canonical(tour)
    if len(tour) != len(coords) or not feasible(tour):
        raise RuntimeError("invalid reference tour")
    return dict(
        source="OR-Tools Routing, PATH_CHEAPEST_ARC then GUIDED_LOCAL_SEARCH",
        version=__version__,
        seed=seed,
        depot=depot,
        elapsed_seconds=perf_counter() - started,
        solver_cap_seconds=seconds,
        rounding="rounded nearest integer after 1e8 scaling inside reference solver only",
        raw_cost=objective(raw, tour),
        tour=tour.tolist(),
        proven_optimal=False,
        coords_sha256=hashlib.sha256(coords.tobytes()).hexdigest(),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-run", required=True, type=Path)
    parser.add_argument(
        "--benchmark-run",
        type=Path,
        help="Completed continuation containing the blind traces",
    )
    parser.add_argument(
        "--reference-manifest",
        type=Path,
        help="Reuse frozen reference tours after verifying coordinates and costs",
    )
    parser.add_argument("--seconds-per-reference", type=float, default=15.0)
    args = parser.parse_args()
    if not 0 < args.seconds_per_reference <= 60:
        parser.error(
            "expected a positive reference budget of at most one minute per instance"
        )
    original = Run(args.pilot_run)
    cfg = yaml.safe_load(original.file("resolved_config", "yaml").read_text())
    configure(cfg["experiment"]["seed"], cfg["experiment"]["num_threads"])
    run = Run.create(cfg, "tsp100_val_reference_gap")
    print(run.path, flush=True)
    start = perf_counter()
    protocol = dict(
        split="val",
        primary_target_gap_pct=1.0,
        targets_pct=[2.0, 1.0, 0.5, 0.1],
        seconds_per_reference=args.seconds_per_reference,
        seed=cfg["experiment"]["seed"],
        source_run=str(original.path),
        reference_solver="OR-Tools Guided Local Search",
        analysis="Offline scoring of stored blind traces with fixed checkpoint and multipliers",
        checkpoint_and_alpha_selected_with="relative improvement on validation",
    )
    run.json("protocol", protocol)
    with np.load(original.file("val_pool", "npz")) as arrays:
        coords = arrays["coords"][:16]
    if args.reference_manifest:
        verified_references(args.reference_manifest, coords)
        refs = json.loads(args.reference_manifest.read_text())["instances"]
        run.json(
            "references",
            dict(
                instances=refs,
                source=str(args.reference_manifest),
                source_sha256=file_hash(args.reference_manifest),
            ),
        )
    else:
        refs = []
        for i, p in enumerate(coords):
            refs.append(
                heuristic_reference(p, protocol["seed"] + i, args.seconds_per_reference)
            )
            run.json("references", dict(instances=refs, source_run=str(original.path)))
    ref_path = run.file("references", "json")
    costs = verified_references(ref_path, coords)
    lock = yaml.safe_load(original.file("eval_locked", "yaml").read_text())
    lock.update(
        targets_pct=protocol["targets_pct"],
        primary_target_pct=1.0,
        target_basis="reference_gap",
        target_selection="predeclared 1% raw-cost heuristic reference gap",
        reference_manifest=str(ref_path),
        reference_sha256=file_hash(ref_path),
        reference_split="val",
    )
    run.yaml("eval_locked", lock)
    fixed, hits, profiles = [], [], []
    trace_run = Run(args.benchmark_run) if args.benchmark_run else original
    trace_path = trace_run.file("search_trace", "jsonl")
    for line in trace_path.read_text().splitlines():
        tr = json.loads(line)
        meta = {
            k: tr[k] for k in ("instance", "seed", "mode", "post_cap", "budget_kind")
        }
        kind = tr["budget_kind"]
        caps = [
            v
            for v in ([32, 64, 128] if kind == "candidate" else [0.1, 0.5, 1.0])
            if v <= tr["cap"]
        ]
        f, h = budget_rows(tr, kind, caps, lock["targets_pct"], costs[tr["instance"]])
        for name, source, target in (
            ("fixed_budget", f, fixed),
            ("time_to_target", h, hits),
        ):
            for row in source:
                row.update(meta)
                run.csv(name, row)
                target.append(row)
        profiles.append(dict(**meta, stages=tr["stages"]))
    stats = summarize(run, fixed, hits)
    plots(run, fixed, hits, profiles, [], 1.0)
    elapsed = perf_counter() - start
    run.json(
        "status",
        dict(
            status="completed",
            elapsed_s=elapsed,
            instances=len(refs),
            source_trace_sha256=file_hash(trace_path),
        ),
    )
    lines = [
        "# Validation TSP100 reference-gap analysis",
        "",
        f"Sixteen independent OR-Tools heuristic references, {args.seconds_per_reference:g} solver seconds each. "
        f"All tours were verified and evaluated with unrounded distances. The full offline analysis took {elapsed:.1f} seconds. "
        "The blind online timings and candidate counts come directly from the original validation trace. "
        "The original pilot selected its checkpoint and multipliers using relative-to-initial improvement. "
        "The reference solver's internal distance scaling and wall-clock stopping rule are recorded for each instance.",
        "",
        "| Mode | Mean reference gap at 128 proposals (%) | 1% target hit rate at 1 s | Initial hits | Mean capped seconds |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in stats:
        if (r["metric"], r["post_cap"], r["budget_kind"], r["level"]) == (
            "capped_effort",
            5,
            "time",
            1.0,
        ):
            gap = next(
                v
                for v in stats
                if (v["mode"], v["metric"], v["post_cap"], v["budget_kind"], v["level"])
                == (r["mode"], "quality_pct", 5, "candidate", 128)
            )
            lines.append(
                f"| {r['mode']} | {gap['mean']:.4f} | {r['hit_rate']:.3f} | {r['initial_hits']} | {r['mean']:.4f} |"
            )
    lines.extend(
        [
            "",
            "Confidence intervals are paired by instance. The time-to-target CSV includes initial discoveries and "
            "right-censored trials. Negative heuristic gaps are retained. The full held-out protocol requires its own references.",
        ]
    )
    report = "\n".join(lines) + "\n"
    run.file("REPORT", "md").write_text(report, encoding="utf-8")
    (run.path / "REPORT.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()

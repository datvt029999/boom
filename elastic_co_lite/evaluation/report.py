"""Assemble a validation pilot report from measured artifacts, including a resumed benchmark."""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
import yaml

from artifacts import Run, file_hash
from evaluation.audit import audit_pools, audit_traces
from evaluation.plots import plots


def csv_rows(run, name):
    with run.file(name, "csv").open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_json(run, name):
    return json.loads(run.file(name, "json").read_text())


def write_report(
    debug, training, bench, reference, verification, previous_benchmark=None
):
    def link(path, label):
        return f"[{label}]({os.path.relpath(path,bench.path).replace(os.sep,'/')})"

    def average(rows, key):
        return float(np.mean([float(row[key]) for row in rows]))

    manifest = read_json(training, "dataset_manifest")
    dg = read_json(debug, "debug_result")
    progress = read_json(training, "training_progress")
    lock = yaml.safe_load(training.file("eval_locked", "yaml").read_text())
    selected = torch.load(lock["checkpoint"], map_location="cpu", weights_only=False)
    counts = read_json(training, "param_counts")
    model_cfg = selected["config"]["model"]
    assert selected["step"] <= progress["steps"]
    profile = read_json(debug, "profile_tsp100")
    with np.load(manifest["splits"]["val"]["path"]) as arrays:
        trace_audit = audit_traces(bench, arrays["coords"])
    assert trace_audit["counts"] == {
        "candidate_post5": 96,
        "time_post5": 96,
        "candidate_post0": 96,
    }
    bench.json(
        "audit",
        dict(
            pools=audit_pools(manifest),
            traces=trace_audit,
            checkpoint_sha256=file_hash(lock["checkpoint"]),
        ),
    )
    reps = [r for r in csv_rows(training, "representation") if r["epoch"] == "selected"]
    direction = csv_rows(training, "direction_results")
    for r in direction:
        r.update(
            q=int(r["q"]), post_cap=int(r["post_cap"]), best_imp=float(r["best_imp"])
        )
    plots(bench, [], [], [], direction, 1.0)
    effects = csv_rows(training, "direction_summary")
    coverage = csv_rows(training, "oracle_coverage")
    stats = csv_rows(bench, "summary")
    ref_stats = csv_rows(reference, "summary")
    trace_rows = [
        json.loads(line)
        for line in bench.file("search_trace", "jsonl").read_text().splitlines()
    ]
    stored = [
        json.loads(line)
        for line in training.file("train", "jsonl").read_text().splitlines()
    ]
    latent = [
        json.loads(line)
        for line in training.file("latent_diagnostics", "jsonl")
        .read_text()
        .splitlines()
    ][-1]
    debug_s = read_json(debug, "status")["elapsed_seconds"]
    initial = read_json(training, "status")
    bench_s = read_json(bench, "status")["elapsed_s"]
    ref_s = read_json(reference, "status")["elapsed_s"]
    warm = read_json(bench, "warmup") if bench.file("warmup", "json").exists() else None
    ref_meta = read_json(reference, "references")
    source_ref_s = (
        read_json(Run(Path(ref_meta["source"]).parent), "status")["elapsed_s"]
        if "source" in ref_meta
        else 0.0
    )
    previous_s = (
        read_json(previous_benchmark, "status")["elapsed_s"]
        if previous_benchmark
        else 0.0
    )
    all_runs_s = (
        debug_s
        + initial["elapsed_seconds"]
        + bench_s
        + ref_s
        + source_ref_s
        + previous_s
    )

    def pick(rows, mode, metric, kind, level):
        return next(
            r
            for r in rows
            if r["mode"] == mode
            and r["metric"] == metric
            and r["budget_kind"] == kind
            and r["post_cap"] == "5"
            and float(r["level"]) == level
        )

    test_result = verification.read_text(
        encoding=(
            "utf-16" if verification.read_bytes()[:2] == b"\xff\xfe" else "utf-8-sig"
        )
    )
    tested = [line.strip() for line in test_result.splitlines() if "passed" in line][-1]
    lines = [
        "# ELASTIC-CO Lite validation pilot",
        "",
        "The experiment asks whether learning a state-dependent proposal covariance saves evaluations and inclusive CPU time "
        "to reach a fixed tour quality. The comparison uses identical initialization, sparse repair, bounded local search and "
        "four proposals per generation for the neural methods. ILS uses double-bridge perturbations and the same 2-opt cap.",
        "",
        "## Implementation and verification",
        "",
        f"The confirmed input is raw x, raw y and closeness. I/E/M/D have {counts['I']:,} / {counts['E']:,} / "
        f"{counts['M']:,} / {counts['D']:,} parameters, {counts['total']:,} total. Hidden, context and latent widths "
        f"are {model_cfg['hidden_dim']}, {model_cfg['context_dim']} and {model_cfg['latent_dim']}; metric rank is "
        f"{model_cfg['metric']['rank']}. "
        "Training used one AdamW update per batch and the joint objective BCE + 0.1 × normalized forward Gaussian KL.",
        "",
        f"{tested}. The offline audit rechecked costs and feasibility for all train and validation slots and "
        f"matched all 16 initial states across methods. It verified the final tour of each of {trace_audit['records']} timed or "
        "candidate-budget solves. "
        + link(verification, "Test log")
        + " · "
        + link(bench.file("audit", "json"), "Audit"),
        "",
        f"TSP20 completed 200 updates. Mean BCE over the first and last 20 updates was {dg['rec_first20']:.4f} and "
        f"{dg['rec_last20']:.4f}. Validation top-20 recall was {dg['val']['clean']:.4f} clean, "
        f"{dg['val']['shuffled']:.4f} shuffled, and {dg['val']['zero_normalized']:.4f} at zero normalized latent. "
        f"A separate TSP100 profile measured {profile['training_batch_seconds']:.4f} s for a batch of four, and "
        f"{profile['search']['elapsed']:.4f} s for one inclusive four-proposal solve.",
        "",
        "## Training and representation",
        "",
        f"The pools comprise 200 training and 50 validation instances, eight anchors each and sixteen neighbor slots per anchor. "
        f"Training masked {manifest['splits']['train']['invalid_fraction']:.2%} of neighbor slots. "
        f"The average valid positive-anchor ESS was {manifest['splits']['train']['mean_positive_ess']:.2f}. "
        f"Training completed {progress['epochs']} epochs and {progress['steps']} updates in {progress['elapsed_s']:.1f} s, "
        "including the validation callbacks. The data manifest records per-tier quality, verified local optima and reward coverage.",
        "",
        f"Checkpoint selection used fixed 128-proposal, alpha-1 runs on 16 validation instances at epochs 10, 20 and 30. "
        f"Epoch {selected['epoch']} won on mean relative improvement across full and trace-matched search. "
        f"The validation grid selected alpha {lock['alpha']['full_geometry']:g} for full and {lock['alpha']['isotropic']:g} for isotropic. "
        "Fixed-parent diagnostics used the pre-calibration multiplier of one.",
        "",
        "| Selected checkpoint, 50 validation instances | Top-100 recall | Hard edge overlap | BCE |",
        "|---|---:|---:|---:|",
    ]
    for name in ("clean", "shuffled", "zero_normalized"):
        group = [r for r in reps if r["mode"] == name]
        lines.append(
            f"| {name} | {average(group,'top_n'):.4f} | {average(group,'overlap'):.4f} | {average(group,'bce'):.4f} |"
        )
    lines += [
        "",
        f"Raw held-out latent effective rank was {latent['raw_rank']:.2f}, and within-instance effective rank was "
        f"{latent['within_raw_rank']:.2f}. Clean recall exceeded the shuffled control, while the zero-normalized latent "
        "had higher recall than clean. This limits attribution to tour-specific information. "
        f"Across training batches the mean fraction of targets outside the predicted determinant-scale range was "
        f"{average([r for r in stored if r['target_scale_outside'] is not None],'target_scale_outside'):.1%}.",
        "",
        "## Oracle and learned geometry",
        "",
        f"The empirical oracle was available for {sum(r['available']=='True' for r in coverage)} of {len(coverage)} anchors. "
        "Independent 64-neighbor oracle pools supplied the target. Each mode drew 32 new proposals per fixed anchor. "
        "Intervals are paired bootstrap intervals clustered by validation instance (2,000 resamples). "
        "The following differences in mean BestImp@4 are percentage points of incumbent cost.",
        "",
        "| Full method | Control | Post 2-opt cap | Paired anchors | Difference (pp) | 95% CI (pp) |",
        "|---|---|---:|---:|---:|---|",
    ]
    for r in effects:
        if (
            r["q"] == "4"
            and r["metric"] == "best_imp"
            and (r["experiment"] == "direction" or r["full"] == "oracle")
        ):
            lines.append(
                f"| {r['full']} | {r['baseline']} | {r['post_cap']} | {r['pairs']} | "
                f"{100*float(r['estimate']):.4f} | [{100*float(r['low']):.4f}, {100*float(r['high']):.4f}] |"
            )
    learned = [
        r
        for r in direction
        if r["experiment"] == "direction"
        and r["mode"] == "full_geometry"
        and r["q"] == 32
        and r["post_cap"] == 0
    ]
    lines += [
        "",
        f"Before 2-opt, full geometry produced a mean of {32*average(learned,'unique_ratio'):.2f} distinct tours "
        f"and {average(learned,'unique_cut_sets'):.2f} distinct cut sets per 32 proposals. "
        "This is a direct measure of decoder sensitivity. The oracle and learned fixed-anchor effects do not consistently "
        "favor directional sampling under both refinement caps. The iterative shuffle uses a training anchor. "
        "The diagnostic shuffle uses a distinct same-instance tour of similar cost.",
        "",
        "## Fixed-budget and time-to-target results",
        "",
        "All six methods ran sequentially in seeded randomized order within each instance. Sixteen validation instances "
        "and one search seed contributed 96 solves to each of three conditions. The main two conditions use cap-five 2-opt "
        "with either 128 issued proposals or a one-second deadline. The third condition uses 128 proposals and zero postprocessing. "
        "The primary target below is a 1% reduction from the refined initialization. Capped means include failures. "
        "Target evaluation counts charge the entire issued generation.",
        "",
        "| Mode | Gain at 128 (%) | Hit by 128 | Mean capped proposals | Hit by 1 s | Mean capped s | Median hit s |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    modes = (
        "full_geometry",
        "trace_matched",
        "isotropic",
        "global_trace_matched",
        "shuffled_trace_matched",
        "ils_double_bridge",
    )
    for mode in modes:
        gap = pick(stats, mode, "quality_pct", "candidate", 128)
        ets = pick(stats, mode, "capped_effort", "candidate", 1)
        tts = pick(stats, mode, "capped_effort", "time", 1)
        median = (
            f"{float(tts['median_to_target']):.4f}"
            if tts["median_to_target"]
            else "not reached"
        )
        lines.append(
            f"| {mode} | {-float(gap['mean']):.3f} | {float(ets['hit_rate']):.1%} | {float(ets['mean']):.1f} "
            f"| {float(tts['hit_rate']):.1%} | {float(tts['mean']):.4f} | {median} |"
        )
    base = pick(stats, "trace_matched", "capped_effort", "time", 1)
    full = pick(stats, "full_geometry", "capped_effort", "time", 1)
    classical = pick(stats, "ils_double_bridge", "capped_effort", "time", 1)
    lines += [
        "",
        f"Learned minus trace-matched capped time was {1000*float(base['full_minus_mode']):.2f} ms "
        f"(95% CI {1000*float(base['ci_low']):.2f} to {1000*float(base['ci_high']):.2f} ms). "
        f"ILS reached the target on {float(classical['hit_rate']):.1%} of instances, compared with "
        f"{float(full['hit_rate']):.1%} for full geometry. The validation pilot does not establish a state-dependent wall-clock speedup.",
        "",
        "## Independent heuristic reference",
        "",
        "OR-Tools Routing used a separately timed 15-second guided local search for each validation instance. "
        "The stored tours were rescored with unrounded float64 distances. A wall-time-limited heuristic has no optimality certificate. "
        "These references supplement the original relative-target protocol. Reference generation was independent of the solvers. "
        "All methods share the reference for an instance. The reference target is a 1% raw-cost gap.",
        "",
        "| Mode | Reference gap at 128 (%) | Hit by 1 s | Initial hits | Mean capped seconds |",
        "|---|---:|---:|---:|---:|",
    ]
    for mode in modes:
        gap = pick(ref_stats, mode, "quality_pct", "candidate", 128)
        tts = pick(ref_stats, mode, "capped_effort", "time", 1)
        lines.append(
            f"| {mode} | {float(gap['mean']):.3f} | {float(tts['hit_rate']):.1%} | {tts['initial_hits']} | {float(tts['mean']):.4f} |"
        )
    lines += [
        "",
        "## Runtime, failure and scope",
        "",
        f"The TSP20 run took {debug_s:.1f} s. The original TSP100 process took {initial['elapsed_seconds']:.1f} s. "
        f"Training, checkpoint selection and calibration completed before its first benchmark logging failure. "
        f"The profiler had used the same dictionary key for an instance ID and encoder timing. The original traceback is preserved. "
        f"The reported benchmark took {bench_s:.1f} s, including setup. Reference generation and scoring processes took {ref_s+source_ref_s:.1f} s. "
        f"Earlier completed benchmark execution took {previous_s:.1f} s. These measured run durations sum to "
        f"{all_runs_s/60:.1f} minutes, excluding code authoring and the test suite. "
        "The continuation separates objective timing from local-search timing. Earlier profiles include exact recomputation inside local search. "
        "Candidate-bound and time-bound traces are independent. Initialization, duplicated proposals and deadline overruns are charged. "
        "The final executable uses NumPy for shared discrete operators. CPU model, RAM, thread settings and dependency versions are in environment.json.",
        "",
        f"Maximum observed overrun among time-bound solves was {1000*max(r['deadline_overrun'] for r in trace_rows):.2f} ms. "
        "The audit excluded late candidate completions from fixed-time quality. Training-time tests shared the host for part of training. "
        f"An earlier fresh-process benchmark lacked an explicit warm-up. The reported repeat warmed all six modes on an independent "
        f"synthetic fixture before measurement ({sum(warm['seconds_by_mode'].values()):.4f} s total). All trial-local setup remained inside each timer. "
        "Checkpoint, seeds, alpha and target stayed frozen. The same independent references were available before this repeat. "
        "The user reserved the held-out split. Only validation evidence is reported. The next research decision is whether the "
        "small number of distinct repairs per fixed parent supports further geometry experiments.",
        "",
        "## Artifacts",
        "",
    ]
    for path, label in [
        (training.file("best_val", "pt"), "Selected checkpoint"),
        (training.file("last", "pt"), "Last training checkpoint"),
        (training.file("resolved_config", "yaml"), "Resolved training configuration"),
        (training.file("eval_locked", "yaml"), "Locked calibration"),
        (training.file("dataset_manifest", "json"), "Pool manifest"),
        (training.file("train", "jsonl"), "Optimization log"),
        (training.file("oracle_coverage", "csv"), "Oracle coverage"),
        (training.file("direction_summary", "csv"), "Paired direction intervals"),
        (bench.file("summary", "csv"), "Paired budget and target summaries"),
        (bench.file("search_trace", "jsonl"), "Blind search traces"),
        (reference.file("references", "json"), "Frozen reference tours"),
        (reference.file("REPORT", "md"), "Reference-gap analysis"),
        (bench.file("best_imp_vs_q", "png"), "Fixed-parent improvement plot"),
        (bench.file("target_hit_ecdf", "png"), "Target hit ECDF"),
        (bench.file("gap_vs_evals", "png"), "Cost versus proposals"),
        (bench.file("gap_vs_time", "png"), "Cost versus time"),
        (bench.file("runtime_breakdown", "png"), "Runtime breakdown"),
        (training.file("status", "json"), "Original failure record"),
    ]:
        assert Path(path).exists()
        lines.append("- " + link(path, label))
    report = "\n".join(lines) + "\n"
    bench.file("REPORT", "md").write_text(report, encoding="utf-8")
    (bench.path / "REPORT.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("debug", "training", "benchmark", "reference", "verification"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--previous-benchmark", type=Path)
    a = parser.parse_args()
    write_report(
        Run(a.debug),
        Run(a.training),
        Run(a.benchmark),
        Run(a.reference),
        a.verification,
        Run(a.previous_benchmark) if a.previous_benchmark else None,
    )

"""Paired statistics, cluster bootstrap over IDs and figures from persisted raw measurements."""

import csv
import json
import logging
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from utils.logger import write_csv, write_json

logger = logging.getLogger(__name__)


def distribution(values):
    """Summarize a 1-D sample by mean, population SD, median and interquartile range."""
    a = np.asarray(values)
    return dict(
        mean=float(a.mean()),
        std=float(a.std()),
        median=float(np.median(a)),
        q25=float(np.quantile(a, 0.25)),
        q75=float(np.quantile(a, 0.75)),
    )


def paired(records, reference, c):
    """D=(C_ref-C_method)/C_ref. Bootstrap paired instance means, keeping all seeds of each ID together."""
    by_id = defaultdict(list)
    by_seed = defaultdict(list)
    signs = []
    equal_curves = []
    for r in records:
        ref = reference[r["model_seed"], r["search_seed"], r["instance_id"]]
        diff = ref["final"] - r["final"]
        rel = diff / ref["final"]
        by_id[r["instance_id"]].append(rel)
        by_seed[r["model_seed"]].append(rel)
        signs.append(diff)
        equal_curves.append(
            np.allclose(r["trace"], ref["trace"], rtol=0, atol=c.numerics.improvement_tolerance)
        )
    centers = np.array([np.mean(by_id[i]) for i in sorted(by_id)])
    rng = np.random.default_rng(c.experiment.seed_bootstrap)
    reps = [
        rng.choice(centers, len(centers), replace=True).mean()
        for _ in range(c.evaluation.bootstrap_replicates)
    ]
    tail = (1 - c.evaluation.confidence_level) / 2
    signs = np.array(signs)
    tol = c.numerics.improvement_tolerance
    effects = [float(np.mean(v)) for v in by_seed.values()]
    return dict(
        **distribution([d for ds in by_id.values() for d in ds]),
        ci_low=float(np.quantile(reps, tail)),
        ci_high=float(np.quantile(reps, 1 - tail)),
        wins=int((signs > tol).sum()),
        ties=int((np.abs(signs) <= tol).sum()),
        losses=int((signs < -tol).sum()),
        identical_trace_fraction=float(np.mean(equal_curves)),
        per_model_seed={str(k): float(np.mean(v)) for k, v in by_seed.items()},
        across_model_seed_sd=float(np.std(effects, ddof=1)) if len(effects) > 1 else None,
    )


def summarize(rows, c, dest):
    """Write method distributions and matched controls for exactly the supplied runs."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["method"]].append(r)
    comparisons = {}
    summaries = []
    for name, records in groups.items():
        stats = dict(
            method=name,
            runs=len(records),
            unique_instances=len({r["instance_id"] for r in records}),
        )
        for label, values in (
            ("final", [r["final"] for r in records]),
            ("relative_improvement", [(r["initial"] - r["final"]) / r["initial"] for r in records]),
        ):
            stats.update({label + "_" + k: v for k, v in distribution(values).items()})
        stats.update(
            initial_mean=float(np.mean([r["initial"] for r in records])),
            candidate_evaluations=records[0]["candidate_evaluations"],
            decoded_proposals=records[0]["decoded_proposals"],
            unique_within_steps_mean=float(np.mean([r["unique_within_steps"] for r in records])),
            feasibility_rate=(
                float(np.mean([r["feasibility_rate"] for r in records]))
                if c.evaluation.verify_all_candidates
                else None
            ),
        )
        # Timings/calls are shared across the actual batch: account for each invocation exactly once.
        batched = {(r["model_seed"], r["search_seed"], r["batch_id"]): r for r in records}
        stats.update(
            init_seconds=sum(r["init_batch_seconds"] for r in batched.values()),
            search_seconds=sum(r["search_batch_seconds"] for r in batched.values()),
            model_seconds=(
                sum(r["model_batch_seconds"] for r in batched.values())
                if all("model_batch_seconds" in r for r in batched.values())
                else None
            ),
            batch_decoder_calls=sum(r["batch_decoder_calls"] for r in batched.values()),
        )
        if any(r["updates"] for r in records):
            for key in ("mean_pg", "mean_entropy", "weight_change", "mean_sample_cost"):
                stats[key] = float(np.mean([r[key] for r in records if r[key] is not None]))
        if "optimality_gap_percent" in records[0]:
            stats["optimality_gap_percent_mean"] = float(
                np.mean([r["optimality_gap_percent"] for r in records])
            )
        controls = ["isotropic"]
        if name == "elastic":
            controls += ["global_metric", "shuffled_instance_metric", "scale_matched_isotropic"]
        if name == "elastic_adapt":
            controls += ["isotropic_adapt", "elastic"]
        for control in controls:
            if control not in groups:
                continue
            ref = {
                (r["model_seed"], r["search_seed"], r["instance_id"]): r for r in groups[control]
            }
            result = paired(records, ref, c)
            comparisons[f"{name} vs {control}"] = result
            if control == "isotropic":
                stats.update(
                    {
                        f"paired_{k}": result[k]
                        for k in ("mean", "ci_low", "ci_high", "wins", "ties", "losses")
                    }
                )
        summaries.append(stats)
        logger.info("summary %s", stats)
    write_json(
        dest / "summary.json",
        dict(
            methods=summaries,
            paired=comparisons,
            uncertainty="paired instance bootstrap conditional on trained seeds",
        ),
    )
    write_csv(dest / "summary.csv", summaries)
    return summaries


def save_raw(rows, c, dest):
    """Persist full per-instance tours/traces and iteration-budget curves with joinable run keys."""
    write_json(dest / "raw_results.json", rows)
    if c.evaluation.save_per_instance:
        write_csv(
            dest / "per_instance_results.csv",
            [
                {k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in r.items()}
                for r in rows
            ],
        )
    if c.evaluation.save_search_curves:
        curves = []
        for r in rows:
            for step, cost in enumerate(r["trace"]):
                curves.append(
                    dict(
                        instance_id=r["instance_id"],
                        model_seed=r["model_seed"],
                        search_seed=r["search_seed"],
                        method=r["method"],
                        budget=step * c.search.proposals_per_iteration,
                        cost=cost,
                    )
                )
        write_csv(dest / "search_curves.csv", curves)


def plots(dest, c):
    """Render available training, geometry, search and paired-effect plots from saved files."""
    out = dest / "plots"
    out.mkdir(exist_ok=True)

    def save(name, x, y):
        """Label the axes, persist the current figure and release its resources."""
        plt.xlabel(x)
        plt.ylabel(y)
        plt.tight_layout()
        plt.savefig(out / (name + ".png"))
        plt.close()

    if (dest / "training_history.csv").exists():
        with (dest / "training_history.csv").open(encoding="utf-8") as f:
            history = list(csv.DictReader(f))
        for stage in ("chart", "geometry"):
            for split in ("train", "val"):
                rs = [r for r in history if r["stage"] == stage and r[f"{split}_loss"]]
                plt.plot(
                    [int(r["epoch"]) for r in rs],
                    [float(r[f"{split}_loss"]) for r in rs],
                    label=f"{stage} {split}",
                )
        plt.legend()
        save("training", "Epoch", "Stage objective")
    if (dest / "geometry_diagnostics.json").exists():
        g = json.loads((dest / "geometry_diagnostics.json").read_text())
        keys = [
            "precision_relative_variation",
            "shape_relative_variation",
            "between_instance_variation",
            "within_instance_variation",
        ]
        plt.bar(["precision", "shape", "between", "within"], [g[k] for k in keys])
        save("geometry_variation", "Validation anchors", "Relative RMS variation")
    if not (dest / "raw_results.json").exists():
        return
    rows = json.loads((dest / "raw_results.json").read_text())
    methods = sorted({r["method"] for r in rows})
    for m in methods:
        curves = [r["trace"] for r in rows if r["method"] == m]
        mean = np.mean(curves, axis=0)
        plt.plot(np.arange(len(mean)) * c.search.proposals_per_iteration, mean, label=m)
    plt.legend(fontsize="x-small")
    save("search_cost_vs_budget", "True candidate evaluations per instance", "Mean incumbent cost")
    stats = json.loads((dest / "summary.json").read_text())["methods"]
    for s in stats:
        plt.plot([100 * s["paired_ci_low"], 100 * s["paired_ci_high"]], [s["method"]] * 2)
        plt.scatter(100 * s["paired_mean"], s["method"])
    plt.axvline(0, color="gray")
    save("paired_improvement", "Paired difference vs isotropic (%)", "Method")

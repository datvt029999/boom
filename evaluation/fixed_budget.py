from time import perf_counter

import numpy as np
from tqdm import tqdm

from evaluation.statistics import paired_interval
from evaluation.time_to_target import budget_rows
from data.generate_instances import coordinates
from search.controls import control_args
from search.evolution_strategy import ILS, solve


def init_cost(trace):
    return next(r["cost"] for r in trace["events"] if r["kind"] == "initial")


def selection_score(model, data, run, epoch, deadline):
    values = []
    for i, p in enumerate(data.arrays["coords"][:16]):
        for mode in ("trace_matched", "full_geometry"):
            if perf_counter() >= deadline:
                return None
            trace = solve(p, model, mode, instance=i, seed=42, candidate_budget=128)
            gain = 1 - trace["best_cost"] / init_cost(trace)
            run.csv(
                "checkpoint_selection",
                dict(epoch=epoch, instance=i, mode=mode, alpha=1.0, relative_gain=gain),
            )
            values.append(gain)
    return float(np.mean(values))


def calibrate(model, coords, run, deadline, seed=42):
    chosen = {}
    for mode in ("full_geometry", "isotropic"):
        scores = []
        for alpha in (0.5, 1.0, 2.0):
            gains = []
            for i, p in enumerate(coords[:16]):
                if perf_counter() >= deadline:
                    return {"full_geometry": 1.0, "isotropic": 1.0}, False
                tr = solve(
                    p,
                    model,
                    mode,
                    instance=i,
                    seed=seed,
                    candidate_budget=128,
                    alpha=alpha,
                )
                gain = 1 - tr["best_cost"] / init_cost(tr)
                gains.append(gain)
                run.csv(
                    "calibration",
                    dict(
                        mode=mode,
                        alpha=alpha,
                        instance=i,
                        seed=seed,
                        issued=128,
                        relative_gain=gain,
                        elapsed=tr["elapsed"],
                    ),
                )
            scores.append(np.mean(gains))
        # Predeclared tie-break: prefer the default multiplier, then smaller multiplier.
        chosen[mode] = max(
            zip(scores, (0.5, 1.0, 2.0)), key=lambda p: (p[0], -abs(p[1] - 1), -p[1])
        )[1]
    return chosen, True


def benchmark(
    model,
    coords,
    run,
    lock,
    bank,
    *,
    pilot,
    deadline,
    modes=None,
    seed_list=None,
    candidate_budget=None,
    time_budget=None,
    post_cap=None,
    references=None
):
    modes = modes or [
        "full_geometry",
        "trace_matched",
        "isotropic",
        "global_trace_matched",
        "shuffled_trace_matched",
        ILS,
    ]
    seeds = seed_list or ([42] if pilot else [42, 43, 44])
    max_e = (
        candidate_budget if candidate_budget is not None else (128 if pilot else 512)
    )
    max_t = time_budget if time_budget is not None else (1.0 if pilot else 5.0)
    if max_e < 1 or max_t <= 0:
        raise ValueError("positive benchmark caps required")
    fixed, hits, profiles = [], [], []
    post_caps = [post_cap] if post_cap is not None else ([5, 0] if pilot else [5])
    shape_only = not model.M.learn_scale
    # Cold process setup uses a separate synthetic fixture of the same size.
    # Each real solve still builds all per-instance features, tours and caches.
    warm_coords = coordinates(0, len(coords[0]), "train", 0)
    warm_times = {}
    for mode in modes:
        warm = solve(
            warm_coords,
            None if mode == ILS else model,
            mode,
            instance=0,
            seed=0,
            candidate_budget=4,
            post_cap=post_caps[0],
            **({} if shape_only else control_args(bank, 0, 0))
        )
        warm_times[mode] = warm["elapsed"]
    run.json(
        "warmup",
        dict(
            backend="NumPy / CPU PyTorch",
            jit_compile_s=0,
            fixture_seed=0,
            candidate_budget=4,
            seconds_by_mode=warm_times,
        ),
    )
    for post in post_caps:
        for i, p in enumerate(tqdm(coords, desc="Benchmark instances", disable=None)):
            for seed in seeds:
                rng = np.random.default_rng([seed, i, post, 818])
                order = (modes if i%2==0 else modes[::-1]) if shape_only else rng.permutation(modes).tolist()
                for mode in order:
                    for kind in (("candidate", "time") if post else ("candidate",)):
                        if perf_counter() >= deadline:
                            return fixed, hits, profiles
                        alpha = lock["alpha"][
                            "isotropic" if mode == "isotropic" else "full_geometry"
                        ]
                        caps = (
                            sorted(
                                {x for x in (32, 64, 128, 256, 512) if x < max_e}
                                | {max_e}
                            )
                            if kind == "candidate"
                            else (
                                sorted(
                                    {x for x in (0.1, 0.5, 1.0, 2.0, 5.0) if x < max_t}
                                    | {max_t}
                                )
                            )
                        )
                        args = (
                            {"candidate_budget": max_e}
                            if kind == "candidate"
                            else {"time_budget": max_t}
                        )
                        if shape_only:
                            caps = [v for v in lock["candidate_budgets" if kind=="candidate" else "time_budgets_s"]
                                    if v < max(caps)] + [max(caps)]
                            if perf_counter() + (max_t if kind=="time" else 0.) >= deadline:
                                return fixed,hits,profiles
                        tr = solve(
                            p,
                            None if mode == ILS else model,
                            mode,
                            instance=i,
                            seed=seed,
                            post_cap=post,
                            alpha=alpha,
                            **args,
                            **({} if shape_only else control_args(bank, i, seed))
                        )
                        wrong_idx = None if shape_only else (i * 137 + seed) % len(bank["train_chols"])
                        meta = dict(instance=i, seed=seed, mode=mode, post_cap=post)
                        if shape_only:
                            meta["semantic_mode"] = "learned_shape" if mode=="full_geometry" else "isotropic"
                        run.log(
                            "search_trace",
                            dict(
                                **meta,
                                alpha=alpha,
                                budget_kind=kind,
                                cap=max(caps),
                                wrong_train_anchor=(
                                    wrong_idx
                                    if mode == "shuffled_trace_matched"
                                    else None
                                ),
                                **tr
                            ),
                        )
                        f, h = budget_rows(
                            tr,
                            kind,
                            caps,
                            lock["targets_pct"],
                            references[i] if references is not None else None,
                            candidate_axis="started" if shape_only else "issued",
                        )
                        for rows, target, name in (
                            (f, fixed, "fixed_budget"),
                            (h, hits, "time_to_target"),
                        ):
                            for row in rows:
                                row.update(meta)
                                run.csv(name, row)
                                target.append(row)
                        profiles.append(
                            dict(**meta, budget_kind=kind, stages=tr["stages"])
                        )
    return fixed, hits, profiles


def summarize(run, fixed, hits):
    summary = []
    for rows, key, metric in [
        (fixed, "cap", "quality_pct"),
        (hits, "target_pct", "capped_effort"),
    ]:
        groups = sorted({(r["post_cap"], r["budget_kind"], r[key]) for r in rows})
        for post, kind, value in groups:
            subset = [
                r
                for r in rows
                if (r["post_cap"], r["budget_kind"], r[key]) == (post, kind, value)
            ]
            for mode in sorted({r["mode"] for r in subset}):
                sample = [r for r in subset if r["mode"] == mode]
                vals = [r[metric] for r in sample if r[metric] is not None]
                paired = paired_interval(subset, metric, mode)
                ratio = (
                    paired_interval(subset, metric, mode, ratio=True)
                    if metric == "capped_effort"
                    else {}
                )
                success = sum(r.get("hit", False) for r in sample)
                first_hits = sum(r.get("initial_hit", False) for r in sample)
                observed = sorted(r["hit_at"] for r in sample if r.get("hit"))
                row = dict(
                    metric=metric,
                    post_cap=post,
                    budget_kind=kind,
                    level=value,
                    mode=mode,
                    units=len(sample),
                    available=len(vals),
                    mean=float(np.mean(vals)) if vals else None,
                    median=float(np.median(vals)) if vals else None,
                    q25=float(np.quantile(vals, 0.25)) if vals else None,
                    q75=float(np.quantile(vals, 0.75)) if vals else None,
                    hit_rate=(
                        success / len(sample)
                        if observed or metric == "capped_effort"
                        else None
                    ),
                    initial_hits=first_hits if metric == "capped_effort" else None,
                    conditional_hit_rate=(
                        (success - first_hits) / (len(sample) - first_hits)
                        if metric == "capped_effort" and first_hits < len(sample)
                        else None
                    ),
                    median_to_target=(
                        observed[(len(sample) - 1) // 2]
                        if observed and 2 * success >= len(sample)
                        else None
                    ),
                    paired_instances=paired["instances"],
                    paired_units=paired["pairs"],
                    full_minus_mode=paired["estimate"],
                    ci_low=paired["low"],
                    ci_high=paired["high"],
                    baseline_over_full=ratio.get("estimate"),
                    ratio_low=ratio.get("low"),
                    ratio_high=ratio.get("high"),
                    effort_reduction=(
                        1 - 1 / ratio["estimate"]
                        if kind == "candidate" and ratio.get("estimate")
                        else None
                    ),
                )
                run.csv("summary", row)
                summary.append(row)
    return summary

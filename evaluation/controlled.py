"""TSP50 protocol adapters for the existing fixed-parent evaluator and Gaussian ES."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import yaml

from artifacts import file_hash
from data.generate_instances import coordinates
from evaluation.direction_test import anchor_bank, directions
from evaluation.fixed_budget import benchmark, summarize
from evaluation.plots import plots
from evaluation.representation import representation
from evaluation.statistics import paired_interval
from problems.tsp.adapter import features
from problems.tsp.objective import distances
from two_stage import weights_hash


def config_hash(cfg):
    """Hash resolved scientific settings independent of YAML key order."""
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def paired(rows, metric, control="isotropic", method="full_geometry"):
    """Pair by instance/anchor/seed, then bootstrap instance means (2,000 draws)."""
    ci = paired_interval(rows, metric, control, method)
    pairs = {}
    for row in rows:
        if row[metric] is not None:
            key = (row["instance"], row.get("anchor"), row.get("seed"))
            pairs.setdefault(key, {})[row["mode"]] = row[metric]
    differences = {}
    for (i, _, _), p in pairs.items():
        if method in p and control in p:
            differences.setdefault(i, []).append(p[method] - p[control])
    x = np.array([np.mean(d) for d in differences.values()])
    return dict(
        **ci,
        median=float(np.median(x)) if x.size else None,
        wins=int((x > 1e-10).sum()),
        losses=int((x < -1e-10).sum()),
        ties=int((np.abs(x) <= 1e-10).sum()),
        tie_tol=1e-10,
    )


@torch.inference_mode()
def donor_bank(model, coords, cfg):
    """Factor all validation anchor shapes once: [instances,anchors,d,d]."""
    result = []
    for i, p in enumerate(coords):
        raw = distances(p)
        anchors = anchor_bank(
            raw, cfg["experiment"]["seed"], len(p), "val", i, init_cap=200
        )
        tours = torch.from_numpy(np.stack([a[0] for a in anchors]))[None].long()
        x, d = features(p[None], raw[None])
        h, c = model.I(x, d)
        z = model.normalize(model.encode_raw(h, d, tours))
        result.append(
            torch.linalg.cholesky(
                model.M.shape(c[:, None].expand(-1, z.size(1), -1), z)
            )[0]
        )
    return torch.stack(result)


def fixed_parent(
    model, coords, cfg, run, experiment, sigma, deadline, *, split="val", bank=None
):
    """Score the same Q paired standard normals per parent for every requested shape."""
    ev = cfg["evaluation"]
    lock = dict(
        data_seed=cfg["experiment"]["seed"],
        alpha=dict(isotropic=sigma, full_geometry=sigma),
    )
    rows = directions(
        model,
        coords,
        run,
        lock,
        bank,
        split=split,
        experiment=experiment,
        pilot=True,
        deadline=deadline,
        seed_list=ev["search_seeds"],
        post_caps=[cfg["search"]["post_2opt_max_moves"]],
        num_proposals=ev["proposals_per_anchor"],
    )
    if perf_counter() >= deadline:
        raise TimeoutError(f"incomplete {experiment} diagnostic")
    return [r for r in rows if r["q"] == ev["proposals_per_anchor"]]


def oracle_diagnostic(model, coords, cfg, run, deadline):
    """Use independent teachers only on validation; log each grid point against its own iso."""
    for sigma in cfg["search"]["sigma_grid"]:
        rows = fixed_parent(model, coords, cfg, run, "oracle", sigma, deadline)
        run.csv(
            "oracle_effect",
            dict(sigma=sigma, **paired(rows, "eri", "isotropic", "oracle")),
        )


def selection_lock(model, coords, cfg, run, checkpoint, state, deadline):
    """Select one sigma by validation isotropic utility, with smaller sigma winning exact ties."""
    means = {}
    for sigma in cfg["search"]["sigma_grid"]:
        rows = fixed_parent(model, coords, cfg, run, "calibrate", sigma, deadline)
        per_instance = [
            np.mean([r["eri"] for r in rows if r["instance"] == i])
            for i in range(len(coords))
        ]
        means[sigma] = float(np.mean(per_instance))
        run.csv(
            "calibration",
            dict(sigma=sigma, iso_mean_utility=means[sigma], instances=len(coords)),
        )
    sigma = min(means, key=lambda s: (-means[s], s))
    ev = cfg["evaluation"]
    lock = dict(
        protocol="trace-d-v1",
        checkpoint_sha256=file_hash(checkpoint),
        representation_sha256=state["representation_sha256"],
        normalizer=weights_hash(model, {"normalizer"}),
        config_sha256=config_hash(cfg),
        sigma=sigma,
        alpha=dict(isotropic=sigma, full_geometry=sigma),
        selection="maximum mean isotropic validation utility; tie smaller sigma",
        degenerate=max(means.values()) == 0,
        data_seed=cfg["experiment"]["seed"],
        validation_coords_sha256=hashlib.sha256(coords.tobytes()).hexdigest(),
        validation_instances=list(range(len(coords))),
        test_ids=list(range(cfg["data"]["test_instances"])),
        split_stream_ids={"val": 22, "test": 33},
        pool_hashes={
            k: v["sha256"] for k, v in state["dataset_manifest"]["splits"].items()
        },
        target_rule="post-init cost * 0.99",
        targets_pct=ev["relative_targets_pct"],
        primary_target_pct=1.0,
        candidate_budgets=ev["candidate_budgets"],
        time_budgets_s=ev["time_budgets_s"],
        primary_candidate=ev["primary_candidate"],
        primary_time=ev["primary_time_s"],
        seeds=ev["search_seeds"],
        modes=ev["primary_modes"],
        search=cfg["search"],
        threads=cfg["experiment"]["num_threads"],
    )
    run.yaml("eval_locked", lock)
    run.json("lock_fingerprint", {"sha256": file_hash(run.file("eval_locked", "yaml"))})
    return lock


def read_lock(path, checkpoint, cfg, model, state):
    """Reject a modified lock, mismatched checkpoint, representation or normalizer before search."""
    path = Path(path)
    fingerprint = path.with_name(
        path.name.replace("eval_locked", "lock_fingerprint")
    ).with_suffix(".json")
    lock = yaml.safe_load(path.read_text())
    if (
        file_hash(path) != json.loads(fingerprint.read_text())["sha256"]
        or lock["checkpoint_sha256"] != file_hash(checkpoint)
        or lock["config_sha256"] != config_hash(cfg)
        or lock["representation_sha256"] != state["representation_sha256"]
        or lock["normalizer"] != weights_hash(model, {"normalizer"})
    ):
        raise ValueError("validation lock fingerprint mismatch")
    return lock


def evaluate_profile(
    cfg,
    model,
    data,
    run,
    checkpoint,
    state,
    deadline,
    experiment="all",
    split="val",
    pilot=True,
    locked=None,
    test_coords=None,
):
    """Run only the requested experiment, pairing both arms under the same locked settings."""
    ev = cfg["evaluation"]
    if split == "test" and (not locked or experiment not in ("direction", "benchmark")):
        raise ValueError(
            "test requires a frozen validation lock and a teacher-free experiment"
        )
    if split == "val":
        coords = data["val"].arrays["coords"]
    elif test_coords is not None:
        coords = np.asarray(test_coords)
        expected = (cfg["problem"]["size"], 2)
        if coords.ndim != 3 or coords.shape[1:] != expected or len(coords) == 0:
            raise ValueError(
                f"expected nonempty test coordinates with shape [M, {expected[0]}, 2]"
            )
        if not np.isfinite(coords).all():
            raise ValueError("test coordinates contain nonfinite values")
    else:
        coords = np.stack(
            [
                coordinates(cfg["experiment"]["seed"], cfg["problem"]["size"], split, i)
                for i in range(cfg["data"]["test_instances"])
            ]
        )
    if pilot:
        coords = coords[: ev["pilot_instances"]]
    if experiment == "representation":
        gate = representation(model, data["val"], run, "selected", perturb=False)
        gate["checkpoint_sha256"] = file_hash(checkpoint)
        run.json("representation_gate", gate)
        return gate
    if experiment == "oracle":
        oracle_diagnostic(model, coords, cfg, run, deadline)
        return {}
    if locked:
        lock = read_lock(locked, checkpoint, cfg, model, state)
    elif experiment in ("all", "calibrate"):
        lock = selection_lock(model, coords, cfg, run, checkpoint, state, deadline)
    elif experiment == "direction":
        lock = dict(sigma=ev["direction_sigma"])
    else:
        raise ValueError("benchmark requires --locked-config")
    summary = dict(split=split, instances=len(coords), sigma=lock["sigma"])
    if split == "test":
        summary["test_coordinates"] = dict(
            source="provided" if test_coords is not None else "generated",
            instances=len(coords),
            sha256=hashlib.sha256(np.ascontiguousarray(coords).tobytes()).hexdigest(),
        )
    if experiment in ("all", "direction"):
        bank = donor_bank(model, coords, cfg) if split == "val" else None
        rows = fixed_parent(
            model,
            coords,
            cfg,
            run,
            "direction",
            lock["sigma"],
            deadline,
            split=split,
            bank=bank,
        )
        summary["H1_utility_difference"] = paired(rows, "eri")
        if bank is not None:
            summary["H4_shuffled_difference"] = paired(
                rows, "eri", "shuffled_trace_matched"
            )
    if experiment in ("all", "benchmark"):
        fixed, hits, profiles = benchmark(
            model,
            coords,
            run,
            lock,
            None,
            pilot=pilot,
            deadline=deadline,
            modes=lock["modes"],
            seed_list=lock["seeds"],
            candidate_budget=max(lock["candidate_budgets"]),
            time_budget=max(lock["time_budgets_s"]),
            post_cap=cfg["search"]["post_2opt_max_moves"],
        )
        expected = len(coords) * len(lock["modes"]) * len(lock["seeds"]) * 2
        if len(profiles) != expected:
            raise TimeoutError(
                f"benchmark completed {len(profiles)} of {expected} solves"
            )
        for row in fixed:
            row["RI"] = -row["quality_pct"] if row["quality_pct"] is not None else None
        for kind, key, caps in (
            ("candidate", "H2", lock["candidate_budgets"]),
            ("time", "H3", lock["time_budgets_s"]),
        ):
            for cap in caps:
                units = [
                    r for r in fixed if r["budget_kind"] == kind and r["cap"] == cap
                ]
                effect = paired(units, "RI")
                run.csv("paired_budgets", dict(kind=kind, cap=cap, **effect))
                if cap == (
                    lock["primary_candidate"]
                    if kind == "candidate"
                    else lock["primary_time"]
                ):
                    summary[key + "_RI_difference_pp"] = effect
            target = [r for r in hits if r["budget_kind"] == kind]
            summary[kind + "_capped_cost_difference"] = paired(target, "capped_effort")
            for mode in lock["modes"]:
                arm = [r for r in target if r["mode"] == mode]
                observed = [r["hit_at"] for r in arm if r["hit"]]
                summary[kind + "_" + mode] = dict(
                    hit_rate=len(observed) / len(arm),
                    runs=len(arm),
                    mean_capped_cost=float(np.mean([r["capped_effort"] for r in arm])),
                    mean_cost_among_hits=float(np.mean(observed)) if observed else None,
                )
        summarize(run, fixed, hits)
        plots(
            run,
            fixed,
            hits,
            profiles,
            [],
            1.0,
            post_cap=cfg["search"]["post_2opt_max_moves"],
            effort_label="Started proposals",
        )
    run.json("controlled_summary", summary)
    return summary

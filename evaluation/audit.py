"""Independently audit cached permutations, costs, slot masks and recorded search events."""

import json
from collections import defaultdict

import numpy as np

from artifacts import file_hash
from data.generate_instances import coordinates
from problems.tsp.objective import distances, objective
from problems.tsp.operators import feasible


def audit_pools(manifest):
    summary = {}
    split_hashes = set()
    for split, spec in manifest["splits"].items():
        if file_hash(spec["path"]) != spec["sha256"]:
            raise AssertionError("offline cache hash mismatch")
        with np.load(spec["path"]) as a:
            m, n = spec["count"], manifest["size"]
            anchor_count = len(spec["coverage_by_anchor_slot"])
            assert a["anchors"].shape == (m, anchor_count, n) and a["neighbors"].shape == (
                m,
                anchor_count,
                16,
                n,
            )
            # Decompress each member once.
            arrays = dict(a)
        assert arrays["anchors"].dtype == arrays["neighbors"].dtype == np.int16
        assert arrays["coords"].dtype == arrays["neighbor_cost"].dtype == np.float64
        valid_count = 0
        max_err = 0.0
        for i, coords in enumerate(arrays["coords"]):
            assert np.array_equal(coords, coordinates(manifest["seed"], n, split, i))
            assert coords.tobytes() not in split_hashes
            split_hashes.add(coords.tobytes())
            d = distances(coords)
            anchors, tours = arrays["anchors"][i], arrays["neighbors"][i]
            mask = arrays["neighbor_valid"][i]
            assert np.all(np.sort(anchors, axis=-1) == np.arange(n))
            assert np.all(np.sort(tours, axis=-1) == np.arange(n))
            assert np.all((tours == anchors[:, None]).all(-1) == ~mask)
            for slot in range(anchor_count):
                assert len({tuple(t) for t in tours[slot, mask[slot]]}) == int(
                    mask[slot].sum()
                )
            for tour, cost in (
                (anchors, arrays["anchor_cost"][i]),
                (tours, arrays["neighbor_cost"][i]),
            ):
                measured = d[tour, np.roll(tour, -1, axis=-1)].sum(-1)
                max_err = max(max_err, float(np.abs(measured - cost).max()))
            valid_count += int(mask.sum())
        assert max_err < 1e-10
        summary[split] = dict(
            instances=m,
            anchor_slots=m * anchor_count,
            neighbor_slots=m * anchor_count * 16,
            valid_neighbors=valid_count,
            max_abs_cost_error=max_err,
        )
    return summary


def audit_traces(run, coords):
    paths = run.file("search_trace", "jsonl")
    initials, seen = defaultdict(set), set()
    counts = defaultdict(int)
    for line in paths.read_text().splitlines():
        tr = json.loads(line)
        key = tuple(
            tr[k] for k in ("instance", "mode", "seed", "budget_kind", "post_cap")
        )
        assert key not in seen
        seen.add(key)
        prices = [r["best"] for r in tr["events"] if r["best"] is not None]
        assert np.all(np.diff(prices) <= 1e-10)
        init = next(r for r in tr["events"] if r["kind"] == "initial")
        initials[tr["instance"], tr["seed"]].add(init["cost"])
        events = [r for r in tr["events"] if r["kind"] == "candidate"]
        assert len(events) == tr["proposals_completed"] <= tr["proposals_issued"]
        if "proposals_started" in tr:
            assert len(events)<=tr["proposals_started"]<=tr["proposals_issued"]
        if tr["mode"]=="isotropic":
            assert tr["metric_calls"]==0
        if tr["budget_kind"] == "time":
            assert all(r["seconds"] <= tr["cap"] for r in events)
        else:
            assert tr["proposals_issued"] == tr["proposals_completed"] == tr["cap"]
        y = np.asarray(tr["best_tour"])
        assert feasible(y)
        assert (
            abs(objective(distances(coords[tr["instance"]]), y) - tr["best_cost"])
            < 1e-10
        )
        counts[f"{tr['budget_kind']}_post{tr['post_cap']}"] += 1
    assert all(len(s) == 1 for s in initials.values())
    return dict(
        records=len(seen),
        paired_initial_states=len(initials),
        counts=dict(counts),
        sha256=file_hash(paths),
    )

"""Exercise update limits, per-run logging, stage resume and validation-only locks."""

import json
import logging
import re

import numpy as np
import pytest
import torch

import artifacts
import two_stage
from artifacts import ROOT, Run, configure, file_hash, read_config
from data.dataset import Dataset
from data.generate_pool import instance_pool
from evaluation.controlled import evaluate_profile, read_lock, selection_lock
from models.model import ElasticCO
from train import train


def dataset(split):
    """A real independent tiny TSP pool using the smoke anchor classes."""
    rows = [instance_pool(42, 12, split, i, smoke=True) for i in range(2)]
    return Dataset({k: np.stack([r[k] for r in rows]) for k in rows[0]})


def test_two_stage_resume_and_cache_integrity(tmp_path, monkeypatch):
    cfg = read_config(ROOT / "configs/geometry_smoke.yaml")
    cfg["training"].update(
        representation_updates=2,
        geometry_updates=4,
        batch_size=2,
        geometry_batch_size=1,
    )
    data = {split: dataset(split) for split in ("train", "val")}
    manifest = dict(splits={split: dict(sha256=split + " fixture") for split in data})
    # Isolate resume behavior from the statistical result of a two-update representation gate.
    monkeypatch.setattr(
        two_stage,
        "representation",
        lambda *a, **kw: dict(
            status="passed", mean_f1_delta=0.01, mean_bce_reduction=0.02
        ),
    )

    def new_run(name):
        path = tmp_path / name
        path.mkdir()
        return Run(path)

    full = new_run("full")
    configure(42, 2)
    model, status = two_stage.fit(cfg, full, data, manifest, float("inf"))
    assert status == "completed"
    broken = new_run("broken")
    log = broken.log

    def interrupt(name, row):
        log(name, row)
        if row["stage"] == "geometry" and row["step"] == 1:
            raise TimeoutError("fixture interruption")

    monkeypatch.setattr(broken, "log", interrupt)
    configure(42, 2)
    with pytest.raises(TimeoutError):
        two_stage.fit(cfg, broken, data, manifest, float("inf"))
    state = torch.load(broken.file("last", "pt"), weights_only=False)
    assert state["geo_steps"] == 1 and state["stage"] == "geometry"
    restored, status = two_stage.fit(
        cfg, new_run("resumed"), data, manifest, float("inf"), state=state
    )
    assert status == "completed"
    for name, value in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], value, atol=0, rtol=0)
    state["cache_files"]["train"] = (state["cache_files"]["train"][0], "stale")
    with pytest.raises(ValueError, match="cache fingerprint"):
        two_stage.fit(cfg, new_run("stale"), data, manifest, float("inf"), state=state)


def test_logger_and_legacy_step_limit(tmp_path, monkeypatch):
    cfg = read_config(ROOT / "configs/smoke_tsp100.yaml")
    cfg["training"].update(batch_size=1, max_updates=1, epochs=5)
    configure(42, 2)
    monkeypatch.setattr(artifacts, "ROOT", tmp_path)
    run = Run.create(cfg, "legacy_fixture")
    data = {k: dataset(k) for k in ("train", "val")}
    _, status = train(cfg, run, data, {}, float("inf"))
    assert status == "completed"
    rows = [json.loads(s) for s in run.file("train", "jsonl").read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["step"] == 1
    text = (run.path / "log.txt").read_text(encoding="utf-8")
    assert re.search(
        r"\[\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\] artifacts.py\(\d+\) : Run directory:", text
    )
    assert "Configuration:" in text and "Training completed:" in text
    assert (
        json.loads((run.path.parent / "run_history.jsonl").read_text().splitlines()[0])[
            "run"
        ]
        == run.path.name
    )
    for handler in logging.getLogger().handlers[:]:
        if getattr(handler, "_elastic_run", False):
            logging.getLogger().removeHandler(handler)
            handler.close()


def test_sigma_selection_ties_and_test_lock(tmp_path, monkeypatch):
    cfg = read_config(ROOT / "configs/geometry_smoke.yaml")
    model = ElasticCO(cfg["model"]).eval()
    run = Run(tmp_path)
    checkpoint = run.file("best_val", "pt")
    state = dict(
        representation_sha256="unit-representation", dataset_manifest={"splits": {}}
    )
    torch.save(model.state_dict(), checkpoint)
    seen = []

    def iso_only(model, coords, cfg, run, experiment, sigma, deadline):
        assert experiment == "calibrate"
        seen.append(sigma)
        return [dict(instance=0, eri=0.0)]

    monkeypatch.setattr("evaluation.controlled.fixed_parent", iso_only)
    lock = selection_lock(
        model, np.zeros((1, 12, 2)), cfg, run, checkpoint, state, float("inf")
    )
    assert (
        seen == [0.05, 0.1, 0.2, 0.4]
        and lock["degenerate"]
        and set(lock["alpha"].values()) == {0.05}
    )
    path = run.file("eval_locked", "yaml")
    assert read_lock(path, checkpoint, cfg, model, state) == lock
    path.write_text(path.read_text() + "\n# changed\n")
    with pytest.raises(ValueError, match="fingerprint"):
        read_lock(path, checkpoint, cfg, model, state)


def test_locked_test_evaluation_uses_provided_coordinates(tmp_path, monkeypatch):
    cfg = read_config(ROOT / "configs/geometry_smoke.yaml")
    coords = np.random.default_rng(1235).random((3, 100, 2), dtype=np.float32)
    seen = {}
    monkeypatch.setattr("evaluation.controlled.read_lock", lambda *args: {"sigma": 0.4})

    def fixed_parent(model, received, run, cfg, experiment, sigma, deadline, **kwargs):
        seen["coords"] = received
        return []

    monkeypatch.setattr("evaluation.controlled.fixed_parent", fixed_parent)
    monkeypatch.setattr("evaluation.controlled.paired", lambda *args: {"estimate": 0.0})
    run = Run(tmp_path)
    result = evaluate_profile(
        cfg,
        object(),
        {},
        run,
        tmp_path / "checkpoint.pt",
        {},
        float("inf"),
        experiment="direction",
        split="test",
        pilot=False,
        locked=tmp_path / "eval_locked.yaml",
        test_coords=coords,
    )
    np.testing.assert_array_equal(seen["coords"], coords)
    assert result["test_coordinates"]["source"] == "provided"
    assert result["test_coordinates"]["instances"] == 3


def test_dynamic_width_and_reject_invalid_config(tmp_path):
    import yaml

    cfg = read_config(ROOT / "configs/geometry_smoke.yaml")
    cfg["model"].update(hidden_dim=24, context_dim=40, latent_dim=11)
    cfg["model"]["metric"].update(rank=2, hidden_dim=17)
    path = tmp_path / "small.yaml"
    path.write_text(yaml.safe_dump(cfg))
    model = ElasticCO(read_config(path)["model"])
    c, z = torch.randn(2, 40), torch.randn(2, 11)
    factors = model.M(c, z)
    torch.testing.assert_close(
        model.metric_covariance(factors, 99.0), model.M.shape(c, z)
    )
    torch.testing.assert_close(
        model.metric_trace(factors, 0.001), torch.full((2, 1), 11.0)
    )
    cfg["model"]["metric"]["learn_scale"] = True
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError):
        read_config(path)

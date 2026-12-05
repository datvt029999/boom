"""All persisted experiment files include the run's UTC+07 timestamp."""

import csv
import hashlib
import json
import logging
import os
import platform
import random
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from importlib import metadata
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent
PACKAGE_TZ = timezone(timedelta(hours=7))


def configure_logger(path):
    """Append timestamped source locations to UTF-8 log.txt and mirror to stdout."""
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "[%(asctime)s] %(filename)s(%(lineno)d) : %(message)s",
        "%Y-%m-%d %H:%M:%S",
    )
    formatter.converter = lambda stamp: datetime.fromtimestamp(stamp, PACKAGE_TZ).timetuple()
    for handler in root_logger.handlers[:]:
        if getattr(handler, "_elastic_run", False):
            root_logger.removeHandler(handler)
            handler.close()

    file_handler = logging.FileHandler(path, mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    file_handler._elastic_run = True
    root_logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    console_handler._elastic_run = True
    root_logger.addHandler(console_handler)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def configure(seed, threads):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def read_config(path):
    """Validate the on-disk training profile before generating pools or allocating the model."""
    cfg = yaml.safe_load(Path(path).read_text())
    if cfg["training"].get("protocol") == "two_stage":
        defaults = yaml.safe_load((ROOT/"configs/geometry_smoke.yaml").read_text())
        if set(cfg) != set(defaults):
            raise ValueError("unexpected or missing configuration section")
        model = cfg["model"]
        if (model["input_dim"]!=3 or model["instance_encoder"]["heads"]<1
                or model["hidden_dim"] % model["instance_encoder"]["heads"]):
            raise ValueError("expected x/y/closeness adapter width 3 and integral head width")
        if model["metric"].get("learn_scale") is not False or model["metric"].get("trace_normalize") is not True:
            raise ValueError("controlled protocol requires unit-trace shape without learned volume")
        if min(model["hidden_dim"],model["context_dim"],model["latent_dim"],model["metric"]["rank"])<=0:
            raise ValueError("model dimensions must be positive")
        variable = {"experiment": {"name","seed","num_threads","pilot_walltime_hours"},
                    "problem": {"size"}, "data": {"train_instances","val_instances","test_instances"},
                    "training": {"representation_updates","geometry_updates","batch_size","geometry_batch_size","lr","geometry_lr"},
                    "evaluation": {"pilot_instances","proposals_per_anchor","search_seeds"}}
        for section, values in defaults.items():
            if set(cfg[section]) != set(values):
                raise ValueError(f"invalid two-stage schema in {section}")
            for key,value in values.items():
                if section=="model":
                    dimension_keys = {"instance_encoder":{"layers","heads","ff_dim"},
                                      "solution_encoder":{"readout_hidden"},
                                      "decoder":{"film_hidden","score_dim"},
                                      "metric":{"rank","hidden_dim","covariance_floor"}}
                    if key in {"hidden_dim","context_dim","latent_dim"}:
                        continue
                    if key in dimension_keys:
                        actual = cfg[section][key]
                        if set(actual)!=set(value) or any(actual[k]!=value[k] for k in value.keys()-dimension_keys[key]):
                            raise ValueError(f"unsupported {key} architecture")
                        if any(not 0 < actual[k] < float("inf") for k in dimension_keys[key]):
                            raise ValueError(f"nonpositive {key} dimensions or scale")
                        continue
                if key not in variable.get(section, ()) and cfg[section][key] != value:
                    raise ValueError(f"unsupported setting {section}.{key}")
        if not 0 < cfg["experiment"]["pilot_walltime_hours"] <= 4 or cfg["problem"]["size"] < 8:
            raise ValueError("invalid deadline or TSP size")
        for section, keys in variable.items():
            for key in keys - {"name","seed","search_seeds"}:
                if not 0 < cfg[section][key] < float("inf"):
                    raise ValueError(f"expected positive finite {section}.{key}")
        if (not cfg["evaluation"]["search_seeds"] or
            len(set(cfg["evaluation"]["search_seeds"]))!=len(cfg["evaluation"]["search_seeds"])):
            raise ValueError("expected a nonempty, distinct list of search seeds")
        if cfg["evaluation"]["proposals_per_anchor"] % cfg["search"]["offspring"]:
            raise ValueError("direction proposals must form complete best-of-four groups")
        return cfg
    template = yaml.safe_load((ROOT / "configs/smoke_tsp100.yaml").read_text())
    # Explicitly reject unimplemented architecture, operator or objective overrides.
    for group, keys in {
        "model": set(template["model"]),
        "problem": {"name", "objective_dtype", "distance_rounding", "improve_tol"},
        "data": set(template["data"])
        - {"train_instances", "val_instances", "test_instances"},
        "training": set(template["training"])
        - {"lr", "epochs", "max_updates", "batch_size", "grad_diagnostic_interval"},
        "search": set(template["search"]) - {"post_2opt_max_moves"},
        "experiment": {"device", "dtype", "interop_threads"},
    }.items():
        for k in keys:
            if cfg[group][k] != template[group][k]:
                raise ValueError(f"unsupported v1 setting {group}.{k}")
    if cfg["problem"]["size"] < 8 or any(
        cfg["data"][s + "_instances"] < 1 for s in ("train", "val", "test")
    ):
        raise ValueError("require N >= 8 and nonempty splits")
    model = cfg["model"]

    if cfg["experiment"]["num_threads"] < 1 or not 0 < cfg["training"]["lr"] < float(
        "inf"
    ):
        raise ValueError("invalid thread count or learning rate")
    if (
        cfg["search"]["repair_cut_size"] >= cfg["problem"]["size"]
        or cfg["search"]["post_2opt_max_moves"] < 0
    ):
        raise ValueError("invalid repair or refinement cap")
    if not 0 < cfg["experiment"]["pilot_walltime_hours"] <= 4:
        raise ValueError("pilot cap must be in (0,4] hours")
    return cfg


class Run:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.stamp = self.path.name.split("__", 1)[0]

    @classmethod
    def create(cls, cfg, kind):
        """Create an isolated UTC+07 experiment directory and record configuration, environment, source hashes and start event."""
        stamp = datetime.now(PACKAGE_TZ).strftime("%Y-%m-%d_%H-%M-%S-%f_UTC+07")
        run = cls(ROOT / "runs" / (stamp + "__" + kind))
        run.path.mkdir(parents=True, exist_ok=False)
        configure_logger(run.path / "log.txt")
        logging.info("Run directory: %s", run.path)
        logging.info("Configuration: %s", cfg)
        run.record("started", kind=kind, seed=cfg["experiment"]["seed"])
        run.yaml("resolved_config", cfg)
        versions = {}
        for key in (
            "torch",
            "numpy",
            "numba",
            "matplotlib",
            "PyYAML",
            "pytest",
            "scipy",
        ):
            try:
                versions[key] = metadata.version(key)
            except metadata.PackageNotFoundError:
                versions[key] = None
        git = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
        )
        files = sorted(
            p
            for p in ROOT.rglob("*")
            if "runs" not in p.relative_to(ROOT).parts and p.suffix in {".py", ".yaml"}
        )
        ram_bytes = None
        if os.name == "nt":
            import ctypes

            class Memory(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                    (name, ctypes.c_ulonglong)
                    for name in (
                        "total",
                        "avail",
                        "page",
                        "availpage",
                        "virt",
                        "availvirt",
                        "ext",
                    )
                ]

            memory = Memory()
            memory.length = ctypes.sizeof(memory)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
                ram_bytes = memory.total
        run.json(
            "environment",
            dict(
                python=sys.version,
                executable=sys.executable,
                platform=platform.platform(),
                cpu=platform.processor(),
                logical_cpus=os.cpu_count(),
                ram_bytes=ram_bytes,
                versions=versions,
                backend="NumPy",
                torch_threads=torch.get_num_threads(),
                interop=torch.get_num_interop_threads(),
                blas_env={
                    k: os.getenv(k)
                    for k in (
                        "OMP_NUM_THREADS",
                        "MKL_NUM_THREADS",
                        "OPENBLAS_NUM_THREADS",
                    )
                },
                git_commit=git.stdout.strip() or None,
                source_sha256={str(p.relative_to(ROOT)): file_hash(p) for p in files},
            ),
        )
        return run

    def record(self, status, **details):
        """Append an event to the experiment history without opening an old run for writing."""
        event = dict(run=self.path.name, time=datetime.now(PACKAGE_TZ).isoformat(),
                     status=status, **details)
        with (self.path.parent/"run_history.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, allow_nan=False)+"\n")

    def file(self, name, ext):
        return self.path / f"{name}_{self.stamp}.{ext}"

    def json(self, name, data):
        self.file(name, "json").write_text(
            json.dumps(data, indent=2, allow_nan=False), encoding="utf-8"
        )

    def yaml(self, name, data):
        self.file(name, "yaml").write_text(
            yaml.safe_dump(data, sort_keys=False), encoding="utf-8"
        )

    def log(self, name, row):
        with self.file(name, "jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")

    def csv(self, name, row):
        path = self.file(name, "csv")
        fresh = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=row.keys())
            if fresh:
                w.writeheader()
            w.writerow(row)

    def checkpoint(self, name, payload):
        path = self.file(name, "pt")
        temp = path.with_suffix(".tmp")
        torch.save(payload, temp)
        temp.replace(path)

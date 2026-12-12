"""Runtime setup, named random streams, UTF-8 logging and reproducible artifacts."""

import csv
import hashlib
import json
import logging
import platform
import random
import sys
from importlib.metadata import version
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
from uuid import uuid4

import numpy as np
import torch
import yaml
from tqdm import tqdm

from utils.config import ROOT

logger = logging.getLogger(__name__)


def stream(seed, name, device="cpu"):
    """Derive a stable independent torch.Generator from a master seed and stream name."""
    key = hashlib.sha256(f"{seed}/{name}".encode()).digest()
    return torch.Generator(device=device).manual_seed(int.from_bytes(key[:8], "little"))


def setup(c, seed):
    """Set device-independent model seed, deterministic kernels, precision and CPU threads."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_default_dtype(getattr(torch, c.experiment.dtype))
    torch.use_deterministic_algorithms(c.experiment.deterministic)
    torch.set_num_threads(c.experiment.cpu_threads)
    if torch.get_num_interop_threads() != c.experiment.interop_threads:
        torch.set_num_interop_threads(c.experiment.interop_threads)


def progress(items, c, label, nested=False):
    """Use the configured live progress policy, including for redirected terminals."""
    t = c.logging.tqdm
    return tqdm(
        items,
        desc=label,
        disable=not t.enabled or (nested and (not t.nested or not sys.stderr.isatty())),
        leave=t.leave,
        mininterval=t.mininterval,
        dynamic_ncols=sys.stderr.isatty(),
    )


def write_json(path, data):
    """Persist strict JSON, rejecting nonfinite metrics instead of emitting invalid JSON."""
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(path, rows):
    """Write heterogeneous metric records with a stable union of their column names."""
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=dict.fromkeys(k for row in rows for k in row))
        writer.writeheader()
        writer.writerows(rows)


class Console(logging.Handler):
    """Use tqdm's synchronized terminal writer to preserve active progress bars."""

    def emit(self, record):
        """Format one actual source record and write it above live progress bars."""
        tqdm.write(self.format(record), file=sys.stderr)


class LocalTime(logging.Formatter):
    """Render the record timestamp in the configured IANA timezone."""

    def formatTime(self, record, datefmt=None):
        """Format the actual event time, including timezone conversion."""
        return datetime.fromtimestamp(record.created, self.zone).strftime(datefmt)


def start(c, config_path, dest=None):
    """Create a run directory and configure console/file logging without duplicate handlers."""
    dest = dest or ROOT / c.experiment.output_root / c.experiment.desc / (
        datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:8]
    )
    dest.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    for handler in list(root.handlers):
        if getattr(handler, "elastic_handler", False):
            root.removeHandler(handler)
            handler.close()
    fmt = LocalTime(c.logging.format, c.logging.datefmt)
    fmt.zone = ZoneInfo(c.logging.timezone)
    for handler in (Console(), logging.FileHandler(dest / c.logging.filename, encoding="utf-8")):
        handler.elastic_handler = True
        handler.setFormatter(fmt)
        root.addHandler(handler)
    root.setLevel(c.logging.level)
    env = dict(
        python=platform.python_version(),
        torch=str(torch.__version__),
        device=c.experiment.device,
        cpu_threads=torch.get_num_threads(),
        interop_threads=torch.get_num_interop_threads(),
    )
    env["packages"] = {
        name: version(name)
        for name in ("numpy", "tqdm", "matplotlib", "PyYAML", "tzdata", "pytest")
    }
    write_json(dest / "environment.json", env)
    (dest / "resolved_config.yaml").write_text(
        yaml.safe_dump(c.as_dict(), sort_keys=False), encoding="utf-8"
    )
    logger.info("run start %s | config %s | environment %s", dest, config_path, env)

    def log_tree(tree, prefix):
        """Log each config leaf with its full dotted name."""
        for k, value in tree.items():
            if isinstance(value, dict):
                log_tree(value, f"{prefix}{k}.")
            else:
                logger.info("%s%s: %s", prefix, k, value)

    log_tree(c.as_dict(), "")
    return dest

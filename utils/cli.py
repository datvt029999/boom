"""Shared CLI arguments and lifecycle for commands launched from the boom directory."""

import argparse
from contextlib import contextmanager
import hashlib
import logging
from pathlib import Path

import yaml

from utils.config import DEFAULT, load, require
from utils.logger import setup, start

logger = logging.getLogger(__name__)


def digest(path):
    """Fingerprint an artifact by its exact bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parser_for(description, modes):
    """Declare shared options and an optional mode, defaulting to the first listed."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("mode", choices=modes, nargs="?", default=modes[0])
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--seed", type=int)
    return parser


@contextmanager
def run_context(args):
    """Load config and RNG state, initialize the output directory and log run success/failure."""
    overrides = list(args.overrides)
    if args.seed is not None:
        overrides.append(f"experiment.seeds=[{args.seed}]")
    c = load(args.config, overrides)
    seed = c.experiment.seeds[0]
    setup(c, seed)
    resume = getattr(args, "resume", None)
    if resume:
        saved = resume / "resolved_config.yaml"
        require(
            saved.is_file() and yaml.safe_load(saved.read_text()) == c.as_dict(),
            "Cannot resume another profile",
        )
    dest = start(c, args.config, resume)
    try:
        yield c, seed, dest
    except Exception:
        logger.exception("Run failed %s", dest)
        raise
    logger.info("Run end | artifacts %s", dest)

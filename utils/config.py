"""Load a single YAML profile and validate it before allocating a model or dataset."""

from pathlib import Path
from dataclasses import fields

from .schema import Config, DerivedConfig, decode

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "configs/tsp100_smoke.yaml"
METHODS = (
    "random_2opt",
    "isotropic",
    "scale_matched_isotropic",
    "shape_only",
    "global_metric",
    "shuffled_instance_metric",
    "elastic",
    "isotropic_adapt",
    "elastic_adapt",
)


def require(ok, message):
    """Raise an actionable configuration/data error, also under optimized Python."""
    if not ok:
        raise ValueError(message)


def load(path=DEFAULT, overrides=()) -> Config:
    """Load YAML and apply existing dotted-key overrides using YAML scalar/list parsing."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))
    if isinstance(raw, dict) and set(raw) == {"profile"}:
        raw = yaml.safe_load((Path(path).parent / raw["profile"]).read_text(encoding="utf-8-sig"))
    require(isinstance(raw, dict), "Expected a YAML profile")
    # Older v2 profiles grouped the test anchor seed with coordinate-generation seeds.
    data_seeds = raw.get("experiment", {}).get("seeds_data", {})
    if "test" in data_seeds:
        raw["data"].setdefault("test_anchor_seed", data_seeds.pop("test"))
    for item in overrides:
        key, sep, value = item.partition("=")
        node = raw
        keys = key.split(".")
        require(keys[0] != "derived", "Derived fields are computed from the profile")
        for part in keys[:-1]:
            require(isinstance(node, dict) and part in node, f"Unknown override {key}")
            node = node[part]
        require(sep and isinstance(node, dict) and keys[-1] in node, f"Unknown override {key}")
        node[keys[-1]] = yaml.safe_load(value)
    raw["derived"] = {field.name: 0 for field in fields(DerivedConfig)}
    c = decode(Config, raw, "config")
    d, m, t, s, e, n, v = c.data, c.model, c.train, c.search, c.experiment, c.numerics, c.evaluation
    for obj, keys in [
        (d, "train_size val_size test_size candidate_pool_size"),
        (
            m,
            "latent_dim node_hidden_dim node_output_dim edge_hidden_dim metric_hidden_dim metric_hidden_layers metric_rank",
        ),
        (t, "batch_size chart_epochs geometry_epochs geometry_num_probes validate_every_epochs"),
        (s, "iterations proposals_per_iteration batch_size"),
        (e, "cpu_threads interop_threads"),
        (v, "geometry_diagnostics_samples bootstrap_replicates"),
        (s.adaptation, "update_every_iterations"),
        (c.logging, "metric_log_interval_steps"),
    ]:
        for k in keys.split():
            a = getattr(obj, k)
            require(type(a) is int and a > 0, f"{k} must be a positive integer")
    for value in (
        m.decoder_temperature,
        m.low_rank_max_norm,
        m.metric_final_weight_init_scale,
        t.chart_lr,
        t.geometry_lr,
        t.reconstruction_noise_std,
        t.geometry_reference_std,
        t.utility_temperature,
        s.sigma,
        s.adaptation.learning_rate,
        n.eps,
        n.norm_squared_floor,
        n.matrix_atol,
        n.matrix_rtol,
        n.cholesky_jitter_initial,
    ):
        require(value > 0, "Expected positive scale/tolerance")
    for obj, supported in [
        (
            d,
            dict(
                problem="tsp",
                distribution="uniform",
                initial_tour="nearest_neighbor",
                candidate_pool_mode="uniform_valid_2opt",
            ),
        ),
        (m, dict(activation="silu", pooling="mean_max", decoder_init="identity")),
        (t, dict(optimizer="adam", checkpoint_selection="last_epoch")),
        (s, dict(sigma_schedule="constant")),
        (s.adaptation, dict(optimizer="sgd", baseline="leave_one_out")),
        (
            v,
            dict(
                compute_global_covariance_on="train",
                geometry_diagnostics_split="val",
                include_optional_online_covariance_baseline=False,
            ),
        ),
    ]:
        for k, expected in supported.items():
            require(getattr(obj, k) == expected, f"Unsupported {k}, expected {expected}")
    require(
        d.num_nodes >= 4 and d.coord_dim == 2 and d.coordinate_min < d.coordinate_max,
        "Invalid planar TSP dimensions/range",
    )
    require(0 <= d.nearest_neighbor_start_node < d.num_nodes, "Invalid start node")
    require(
        d.train_corruption_counts
        and d.val_corruption_counts
        and all(
            type(i) is int and i >= 0
            for i in [*d.train_corruption_counts, *d.val_corruption_counts, d.test_corruption_count]
        ),
        "Invalid corruption count",
    )
    require(
        0 < m.diagonal_min < m.metric_initial_diagonal < m.diagonal_max
        and m.metric_rank <= m.latent_dim,
        "Invalid metric bounds/rank",
    )
    require(
        0 <= t.covariance_shrinkage <= 1 and t.utility_logit_clip_min < t.utility_logit_clip_max,
        "Invalid geometry target",
    )
    require(
        s.proposals_per_iteration >= 2 and s.sigma_grid and min(s.sigma_grid) > 0,
        "Invalid proposals or sigma grid",
    )
    require(
        s.adaptation.gradient_clip_norm is None or s.adaptation.gradient_clip_norm > 0,
        "Invalid clipping",
    )
    require(
        0 < v.confidence_level < 1
        and 0 <= n.improvement_tolerance
        and n.cholesky_jitter_growth > 1
        and n.cholesky_max_retries >= 0,
        "Invalid numerics",
    )
    require(
        e.dtype in ("float32", "float64") and e.dataloader_workers == 0,
        "In-memory batched loader requires zero workers",
    )
    for stream in (list(e.seeds_data.as_dict().values()), e.seeds, e.seeds_search):
        require(
            stream
            and len(stream) == len(set(stream))
            and all(type(i) is int and i >= 0 for i in stream),
            "Invalid or repeated seed",
        )
    require(
        len(set(s.methods)) == len(s.methods)
        and "isotropic" in s.methods
        and set(s.methods) <= set(METHODS),
        "Invalid method list",
    )
    require(
        "shuffled_instance_metric" not in s.methods or min(d.test_size, d.val_size) >= 2,
        "Shuffling requires another instance",
    )
    paths = [(ROOT / getattr(d, f"{p}_filename")).resolve() for p in ("train", "val", "test")]
    require(len(set(paths)) == len(paths), "Train, validation and test files must be distinct")
    require(paths[-1].parent == (ROOT / "data").resolve(), "Test file must be directly under data/")
    require(
        t.weight_decay >= 0 and s.adaptation.weight_decay >= 0 and n.feasibility_tolerance >= 0,
        "Weight decay and tolerances must be nonnegative",
    )
    require(
        c.logging.tqdm.mininterval >= 0 and v.log_float_precision > 0, "Invalid reporting settings"
    )
    require(e.seed_bootstrap >= 0 and t.val_probe_seed >= 0, "Invalid diagnostic seed")
    require(d.test_anchor_seed >= 0, "Invalid test anchor seed")
    c.derived = DerivedConfig(
        context_dim=2 * m.node_output_dim,
        metric_outputs=m.latent_dim * (1 + m.metric_rank),
        epochs=t.chart_epochs + t.geometry_epochs,
        budget=s.iterations * s.proposals_per_iteration,
        valid_pairs=d.num_nodes * (d.num_nodes - 3) // 2,
    )
    require(
        d.candidate_pool_size <= c.derived.valid_pairs
        and all(0 <= b <= c.derived.budget for b in v.trace_budgets),
        "Invalid pool or trace budget",
    )
    return c

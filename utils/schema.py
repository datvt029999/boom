"""Typed sections for the resolved YAML profile. Defaults live exclusively in YAML."""

from dataclasses import asdict, dataclass, fields
from types import UnionType
from typing import get_args, get_origin
import math


class Section:
    """Serializable section shared by the validated configuration dataclasses."""

    def as_dict(self):
        """Return fresh built-in containers for artifact metadata."""
        return asdict(self)


@dataclass
class DataSeeds(Section):
    """Independent seeds for coordinate and anchor generation."""

    train: int
    val: int


@dataclass
class ExperimentConfig(Section):
    """Execution resources, precision and random streams."""

    desc: str
    output_root: str
    seeds: list[int]
    deterministic: bool
    device: str
    dtype: str
    cpu_threads: int
    interop_threads: int
    dataloader_workers: int
    seeds_data: DataSeeds
    seeds_search: list[int]
    seed_bootstrap: int


@dataclass
class ProgressConfig(Section):
    """Terminal progress settings for outer and nested loops."""

    enabled: bool
    mininterval: float
    leave: bool
    nested: bool


@dataclass
class LoggingConfig(Section):
    """File/console logging, time formatting and metric cadence."""

    filename: str
    level: str
    timezone: str
    format: str
    datefmt: str
    metric_log_interval_steps: int
    tqdm: ProgressConfig


@dataclass
class DataConfig(Section):
    """Dataset dimensions, immutable source files, corruption levels and move pools."""

    problem: str
    num_nodes: int
    coord_dim: int
    distribution: str
    coordinate_min: float
    coordinate_max: float
    train_size: int
    val_size: int
    test_size: int
    train_filename: str
    val_filename: str
    test_filename: str
    initial_tour: str
    nearest_neighbor_start_node: int
    train_corruption_counts: list[int]
    val_corruption_counts: list[int]
    test_anchor_seed: int
    test_corruption_count: int
    candidate_pool_size: int
    candidate_pool_mode: str
    refresh_train_pool_each_epoch: bool


@dataclass
class ModelConfig(Section):
    """Chart, decoder and bounded precision network dimensions and scales."""

    latent_dim: int
    node_hidden_dim: int
    node_output_dim: int
    edge_hidden_dim: int
    metric_hidden_dim: int
    metric_hidden_layers: int
    activation: str
    pooling: str
    decoder_temperature: float
    decoder_init: str
    metric_rank: int
    diagonal_min: float
    diagonal_max: float
    low_rank_max_norm: float
    metric_initial_diagonal: float
    metric_final_weight_init_scale: float


@dataclass
class NumericsConfig(Section):
    """Tolerances for clipping, factorization and finite-precision comparisons."""

    eps: float
    norm_squared_floor: float
    improvement_tolerance: float
    feasibility_tolerance: float
    matrix_atol: float
    matrix_rtol: float
    cholesky_jitter_initial: float
    cholesky_jitter_growth: float
    cholesky_max_retries: int


@dataclass
class TrainConfig(Section):
    """Stage lengths, optimizer settings, probe distribution and checkpoint selection."""

    batch_size: int
    optimizer: str
    chart_epochs: int
    geometry_epochs: int
    chart_lr: float
    geometry_lr: float
    weight_decay: float
    reconstruction_noise_std: float
    geometry_num_probes: int
    geometry_reference_std: float
    utility_temperature: float
    utility_logit_clip_min: float
    utility_logit_clip_max: float
    covariance_shrinkage: float
    validate_every_epochs: int
    checkpoint_dirname: str
    checkpoint_selection: str
    val_probe_seed: int


@dataclass
class AdaptationConfig(Section):
    """Local SGD settings for each instance's private decoder."""

    optimizer: str
    learning_rate: float
    weight_decay: float
    baseline: str
    update_every_iterations: int
    gradient_clip_norm: float | None


@dataclass
class SearchConfig(Section):
    """Candidate budget, perturbation scale and controlled ablations."""

    batch_size: int
    iterations: int
    proposals_per_iteration: int
    sigma: float
    sigma_schedule: str
    sigma_grid: list[float]
    adaptation: AdaptationConfig
    methods: list[str]


@dataclass
class EvaluationConfig(Section):
    """Paired statistics, held-out diagnostics and result persistence."""

    compute_global_covariance_on: str
    geometry_diagnostics_split: str
    geometry_diagnostics_samples: int
    bootstrap_replicates: int
    confidence_level: float
    trace_budgets: list[int]
    log_float_precision: int
    save_per_instance: bool
    save_search_curves: bool
    verify_all_candidates: bool
    optimal_reference_filename: str | None
    include_optional_validation_tuned_isotropic: bool
    include_optional_online_covariance_baseline: bool


@dataclass
class DerivedConfig(Section):
    """Dimension identities computed from the resolved settings."""

    context_dim: int
    metric_outputs: int
    epochs: int
    budget: int
    valid_pairs: int


@dataclass
class Config(Section):
    """Resolved experiment settings, including checked dimension and budget identities."""

    experiment: ExperimentConfig
    logging: LoggingConfig
    data: DataConfig
    model: ModelConfig
    numerics: NumericsConfig
    train: TrainConfig
    search: SearchConfig
    evaluation: EvaluationConfig
    derived: DerivedConfig


def decode(expected, value, key):
    """Construct a typed section, rejecting unknown keys and invalid primitive values early."""
    if isinstance(expected, type) and issubclass(expected, Section):
        if not isinstance(value, dict):
            raise ValueError(f"{key} must be a mapping")
        spec = {f.name: f.type for f in fields(expected)}
        if set(spec) != set(value):
            raise ValueError(f"{key} schema mismatch: {sorted(set(spec) ^ set(value))}")
        return expected(**{k: decode(t, value[k], f"{key}.{k}") for k, t in spec.items()})
    if get_origin(expected) is list:
        if not isinstance(value, list):
            raise ValueError(f"{key} must be a list")
        return [decode(get_args(expected)[0], item, key) for item in value]
    if get_origin(expected) is UnionType:
        return None if value is None else decode(get_args(expected)[0], value, key)
    if expected is float and type(value) in (float, int) and math.isfinite(value):
        return float(value)
    if type(value) is not expected or (expected is float and not math.isfinite(value)):
        raise ValueError(f"{key} must have type {expected.__name__} and be finite")
    return value

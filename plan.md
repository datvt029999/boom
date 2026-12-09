# ELASTIC-CO v2 — Implementation Plan for Codex

**Target:** a reproducible, lightweight PyTorch implementation of Search-Aligned Elastic Geometry Learning for Euclidean TSP100, with surrogate-free training and inference, CPU smoke testing, and controlled isotropic-vs-elastic experiments.

## 0. Instructions to Codex (read before coding)

Implement the complete runnable project, not only pseudocode. Inspect the existing repository first, reuse compatible utilities and conventions, and avoid breaking existing entry points. If an existing implementation of `elastic_co_smoke.py` is available, treat it as a prototype, not production code: remove its hardcoded hyperparameters, add proper train/validation/test separation, logging, tests, checkpoints, and diagnostics.

This document specifies **v2**, namely local transition reconstruction followed by cost-weighted Gaussian second-moment fitting. Do not silently replace it with v2.1 (Direct Best-of-K training), a surrogate, a diffusion model, or an autoregressive tour generator. The original `Elastic_CO.pdf` and `algo1_1.pdf` motivate the research but the implementation choices in this plan take precedence for v2.

- Use Python, PyTorch, NumPy, PyYAML (or the existing config system), tqdm and pytest. Matplotlib is sufficient for plots. CPU must be supported without CUDA or compiled extensions.
- Use only two training objectives: `L_chart` and `L_geo`, in separate training stages. `L_test` is an inference-only objective; it is not a third training loss.
- **Never hardcode numerical hyperparameters, thresholds, dimensions, seeds, dataset sizes, epochs, candidate counts, schedules, temperatures, bounds, paths, device, or numerical tolerances in algorithm code.** Put every tunable value in config, validate it, and log the resolved config. No duplicate defaults in function signatures or CLI parsers. Mathematical constants (e.g. 0, 1, 2, the sign in a sum, indexing offsets) and dimension identities intrinsic to the mathematics are allowed; explain them where not obvious. Do not turn mathematical identities into meaningless config knobs.
- Every mathematical function must have a docstring stating the equation, variable meanings, input/output shapes, and gradient behavior. Comment every nontrivial matrix operation (including `einsum`, `matmul`, `transpose`, `reshape`, `diag_embed`, reductions, Cholesky and triangular solves) with its explicit indexed or matrix formula and dimensions. Use descriptive names; no opaque one-line tensor tricks. Keep comments consistent with actual code.
- Use `logger.info(...)` for all meaningful progress and metrics, not `print()`. Use tqdm on all long-running loops (dataset generation, training epochs and batches, validation, inference methods/instances/search steps, multi-seed experiments, diagnostic sweeps); avoid flooding the terminal with nested bars. See §3 for mandatory formatting.
- No fabricated experiments or hardcoded results. Run tests and smoke experiments and save actual artifacts. If any run fails or is not executed, report it accurately. Never treat a small mean gain as proof of the research claim.

### Deliverable definition

A config-driven pipeline that generates TSP100 datasets, trains a small model for at least a dozen epochs in the supplied smoke profile (default 16), validates and saves it, evaluates the same checkpoint under multiple search variants, supports per-instance test-time decoder adaptation, and produces reproducible raw results, aggregate metrics, geometry diagnostics and logs.

## 1. Research hypothesis and scope

Hypothesis: an offline-learned, instance- and incumbent-conditioned SPD field `G_psi(x,z)` supplies useful anisotropic proposals for feasible combinatorial search, beyond isotropic sampling at equal true-objective evaluation budgets.

For a Euclidean TSP instance `x = {p_i}` and a feasible cyclic permutation `y`, minimize the exact closed-tour cost:

```math
C(x,y) = \sum_{i=0}^{n-1} \lVert p_{y_i}-p_{y_{(i+1)\bmod n}}\rVert_2.
```

The model learns **local charts anchored at an incumbent tour**. It is not an injective global tour autoencoder. Metric is used as a local precision field; v2 does not prove global geodesic topology preservation, curvature learning, or covering-number reduction. No explicit log-volume target is imposed: volume/sensitivity correlation is a diagnostic, not a guaranteed property. TSP feasibility comes from valid 2-opt moves; no constraint sensitivity or feasibility loss is necessary.

No learned cost predictor, ranking head, critic, surrogate cost, straight-through approximation of the discrete tour, MCMC/Gibbs target, natural-gradient surrogate, or online metric update. No latent zoom in the primary experiment. The local policy optimized in inference is the marginal on-policy decoder distribution, not the Gibbs target of LGS. The test-time objective is conditional on a fixed incumbent per update, rather than a differentiated full multi-step search trajectory.

## 2. Suggested repository layout

Adapt to existing repo if appropriate, but preserve separation of responsibilities:

```text
configs/
  tsp100_smoke.yaml
  tsp100_full.yaml                  # optional larger profile; not needed to pass smoke
src/elastic_co/
  config.py                        # load, validate, resolve CLI overrides
  logging_utils.py
  reproducibility.py
  data.py                          # datasets, split generation, loading
  tsp.py                           # true cost, valid 2-opt, exact delta, initialization
  models/
    encoder.py
    decoder.py
    metric.py
    model.py
  geometry.py                      # SPD construction, KL, Gaussian sampling
  train.py                         # chart/geometry training and validation
  search.py                        # search variants and per-instance adaptation
  evaluation.py                    # budgets, metrics, paired comparisons
  diagnostics.py
  checkpoint.py
run_generate_data.py
run_train.py
run_test.py
run_experiment.py                  # orchestration across seeds/methods
tests/                            # pytest; actual directory named tests/
README.md
requirements.txt                   # or pyproject.toml
```

Keep entry points thin. Do not import configuration as mutable global state; pass typed config sections to model/data/training/search objects. Resolve paths relative to the project or config according to a documented policy. CLI must support `--config PATH` and explicit overrides, then persist the fully resolved configuration. Fail early on invalid overrides or incompatible checkpoints.

## 3. Mandatory logger and tqdm conventions

Configure the Python standard `logging` module once at each entry point, with both console (tqdm-compatible) and file handlers. All module loggers use `logging.getLogger(__name__)`. Use INFO level by default, with timestamps down to seconds, actual source filename, actual source line number, and message. The format must be exactly:

```python
format = '[%(asctime)s] %(filename)s(%(lineno)d) : %(message)s'
datefmt = '%Y-%m-%d %H:%M:%S'
```

Store format, datefmt, timezone, level, log filename and output directory in config. Use local time with configured timezone (default `Asia/Bangkok`, UTC+07:00; use `zoneinfo` and a custom formatter converter/formatTime if necessary). Do not fake timestamps or source lines. Use `stacklevel` for wrapper logging so the source is accurate. Do not add a level label to the mandatory format. Use UTF-8 file output, no ANSI color/control characters in file logs, no duplicated handlers. Prefer tqdm-compatible console handler via `tqdm.write` (or `logging_redirect_tqdm`) while keeping file logs intact.

Example exact appearance (illustrative values only, not new algorithm parameters):

```text
[2026-12-10 00:07:07] run_test.py(78) : proposal_crossover: 0.9442
[2026-12-10 00:07:07] run_test.py(78) : filename: log.txt
[2026-12-10 00:07:07] run_test.py(78) : test_data_load_filename: ./data/tsp100_test_seed1235.pt
[2026-12-10 00:07:07] run_test.py(78) : desc: test_tsp100
```

The `proposal_crossover` line demonstrates formatting only. v2 does not implement crossover; do not invent this metric or log a dummy value. Log actual values using `logger.info('key: %s', value)` or equivalent.

Required INFO logs: run ID, start/end, config path, every resolved config leaf as `key: value`, seed(s), device, torch/python versions, CPU threads, model architecture and parameter counts, dataset paths and split sizes, checkpoint paths, training stage and frozen/trainable parameter counts, epoch number/loss/accuracy/validation metrics/time, checkpoint selection, evaluation method, initial/final cost, improvement, candidate-evaluation count, decoder calls, unique candidates, feasibility rate, metric diagnostics, timing, output artifact paths. Log failures with exception context. Log search summaries at a configurable interval rather than dumping every candidate. File log is the durable record; tqdm is live progress.

Every long loop must visibly progress (e.g. `tqdm(loader, desc=..., leave=...)`); expose `enabled`, `mininterval`, `leave`, and nested-bar policy in config. Use `set_postfix` for loss or incumbent cost and respect non-interactive execution. Never disable progress silently by default in the smoke profile. Avoid duplicate progress lines in `log.txt`.

## 4. Central configuration

Create `configs/tsp100_smoke.yaml` with the following starting values. They are design defaults, not validated/tuned optima. All modules read from this config; derived values (context dimension, metric output dimension, total epochs, candidate budget, valid pair count) are computed once, checked, and logged. Every tunable introduced during implementation must be added to config and documentation. Use the existing config system if one already exists.

```yaml
experiment:
  desc: elastic_co_v2_tsp100_smoke
  output_root: ./outputs
  seeds: [7, 8, 9]
  deterministic: true
  device: cpu
  dtype: float32
  cpu_threads: 2
  interop_threads: 1
  dataloader_workers: 0
  # Separate streams; do not derive by hidden magic offsets.
  seeds_data: {train: 1233, val: 1234, test: 1235}
  seeds_search: [2027]
  seed_bootstrap: 2028
logging:
  filename: log.txt
  level: INFO
  timezone: Asia/Bangkok
  format: '[%(asctime)s] %(filename)s(%(lineno)d) : %(message)s'
  datefmt: '%Y-%m-%d %H:%M:%S'
  metric_log_interval_steps: 8
  tqdm: {enabled: true, mininterval: 0.2, leave: false, nested: true}
data:
  problem: tsp
  num_nodes: 100
  coord_dim: 2
  distribution: uniform
  coordinate_min: 0.0
  coordinate_max: 1.0
  train_size: 512
  val_size: 64
  test_size: 64
  train_filename: ./data/tsp100_train_seed1233.pt
  val_filename: ./data/tsp100_val_seed1234.pt
  test_filename: ./data/tsp100_test_seed1235.pt
  initial_tour: nearest_neighbor
  nearest_neighbor_start_node: 0
  train_corruption_counts: [0, 2, 5, 10, 20]
  val_corruption_counts: [0, 2, 5, 10, 20]
  test_corruption_count: 5
  candidate_pool_size: 64
  candidate_pool_mode: uniform_valid_2opt
  refresh_train_pool_each_epoch: true
model:
  latent_dim: 8
  node_hidden_dim: 32
  node_output_dim: 16
  edge_hidden_dim: 32
  metric_hidden_dim: 32
  metric_hidden_layers: 2
  activation: silu
  pooling: mean_max
  decoder_temperature: 0.4
  decoder_init: identity
  metric_rank: 2
  diagonal_min: 0.25
  diagonal_max: 4.0
  low_rank_max_norm: 2.0
  metric_initial_diagonal: 1.0
  metric_final_weight_init_scale: 0.05
numerics:
  eps: 1.0e-6
  norm_squared_floor: 1.0e-12
  improvement_tolerance: 1.0e-7
  feasibility_tolerance: 1.0e-5
  matrix_atol: 1.0e-5
  matrix_rtol: 1.0e-4
  cholesky_jitter_initial: 1.0e-7
  cholesky_jitter_growth: 10.0
  cholesky_max_retries: 3
train:
  batch_size: 32
  optimizer: adam
  chart_epochs: 6
  geometry_epochs: 10
  chart_lr: 0.002
  geometry_lr: 0.002
  weight_decay: 0.0
  reconstruction_noise_std: 0.15
  geometry_num_probes: 128
  geometry_reference_std: 1.0
  utility_temperature: 0.25
  utility_logit_clip_min: -3.0
  utility_logit_clip_max: 3.0
  covariance_shrinkage: 0.15
  validate_every_epochs: 1
  checkpoint_dirname: checkpoints
  checkpoint_selection: last_epoch
  val_probe_seed: 3101
search:
  batch_size: 16
  iterations: 32
  proposals_per_iteration: 8
  sigma: 1.0
  sigma_schedule: constant
  # Optional validation-only tuning. Never tune against test results.
  sigma_grid: [0.5, 1.0, 2.0]
  adaptation:
    optimizer: sgd
    learning_rate: 0.02
    weight_decay: 0.0
    baseline: leave_one_out
    update_every_iterations: 1
    gradient_clip_norm: null
  methods:
    - random_2opt
    - isotropic
    - scale_matched_isotropic
    - shape_only
    - global_metric
    - shuffled_instance_metric
    - elastic
    - isotropic_adapt
    - elastic_adapt
evaluation:
  compute_global_covariance_on: train
  geometry_diagnostics_split: val
  geometry_diagnostics_samples: 64
  bootstrap_replicates: 2000
  confidence_level: 0.95
  trace_budgets: [0, 32, 64, 128, 192, 256]
  log_float_precision: 6
  save_per_instance: true
  save_search_curves: true
  verify_all_candidates: true
  optimal_reference_filename: null
  include_optional_validation_tuned_isotropic: true
  include_optional_online_covariance_baseline: false
```

Validation rules: positive dimensions/sizes/temperatures/std/learning rates; `0 < diagonal_min < metric_initial_diagonal < diagonal_max`, `low_rank_max_norm > 0`, `0 < rank <= latent_dim`, shrinkage in `[0,1]` (recommend strictly positive), `proposals_per_iteration >= 2` for leave-one-out, `num_nodes >= 4`, pool size no larger than valid pair count, distinct data split seeds, nonempty disjoint splits, checkpoint model dimensions consistent, trace budgets within the actual evaluation budget and compatible with logging cadence (or record every step and aggregate at requested budgets). `chart_epochs + geometry_epochs` is derived, not hardcoded. The smoke profile should execute both phases and 16 total epochs; do not silently shorten it to one or two epochs. Each seed runs on the same held-out dataset by default, with separately initialized model and search streams. Report the number of **unique test instances** separately from number of seed-instance runs.

## 5. Data and TSP primitives

Use zero-based indices. Tensor notation throughout: `B` batch, `n` nodes, `d` latent dimension, `r` rank, `M` candidate moves per incumbent, `P` training probe count, `K` inference proposals. Derive shapes from actual input and config, never from fixed literals.

Generate independent uniform coordinates in the configured interval. Persist `.pt` datasets with stable instance IDs, coordinates `[N,n,coord_dim]`, base tours `[N,n]`, initial tours `[N,n]` (or reproducible corruption metadata), split name, RNG seed and format metadata. Check no train/validation/test instance overlap by coordinates/IDs (IDs include split). Do not overwrite datasets accidentally; validate metadata against requested config. Save only trusted local tensor/checkpoint files and use safe loading where supported. Use a documented schema. For training, create nearest-neighbor tours then apply random valid 2-opt moves according to corruption levels. Resample candidate pools per epoch if enabled; validation pools/probes must be deterministic. For the primary controlled test, use nearest-neighbor tours corrupted with the configured number of random 2-opt moves. Optionally test uncorrupted starts separately; do not mix protocols. Do not compute or use exact optimal tours for training.

### 5.1 Feasible 2-opt and exact cost

Enumerate valid positional pairs `(i,j)` with `i < j`, `j >= i+2`, excluding `(0,n-1)`. Count `n(n-3)/2`. Given a tour `y`:

```math
a=y_i,\quad b=y_{(i+1)\bmod n},\quad c=y_j,\quad d'=y_{(j+1)\bmod n}.
```

Use `d'` for the fourth endpoint here, not latent dimension. Remove undirected edges `(a,b),(c,d')`; add `(a,c),(b,d')`; reverse `y[i+1:j+1]`. This produces a valid Hamiltonian cycle. Sample `M` distinct valid pairs uniformly without replacement in v2. Do not filter by improvement in test candidate generation. Full closed-tour cost includes the edge returning to the first city.

```math
\Delta C_a = \lVert p_a-p_c\rVert_2 + \lVert p_b-p_{d'}\rVert_2
 - \lVert p_a-p_b\rVert_2 - \lVert p_c-p_{d'}\rVert_2.
```

This is exact (up to floating-point arithmetic), not a surrogate. Implement vectorized `two_opt_delta_cost` for training and `tour_cost` for full selected tours at inference. Unit-test equality between delta and recomputed cost difference. Never evaluate all candidate-pool cost deltas in the primary inference loop: only the sampled `K` candidates receive true objective evaluations. Raw geometric edge features may contain lengths (hence objective information); all methods use identical features/pool rules, and inference must not directly rank all `M` actions by exact cost. Record that candidate-pool feature construction is additional compute; also measure wall-clock and decoder calls. Log duplicates as candidate evaluations even if costs are reused; prefer no caching in the primary experiment.

## 6. Encoder and local chart decoder

### 6.1 Instance encoder

Center coordinates `p'_i = p_i - mean_j(p_j)` using a shared origin. Node MLP: `coord_dim -> node_hidden_dim -> node_output_dim`, SiLU hidden activation. For node embedding `h_i`:

```math
c_x = [\frac{1}{n}\sum_i h_i\;\Vert\;\max_i h_i].
```

Input `[B,n,coord_dim]`; node features `[B,n,h]`; context `[B,2h]`. Mean and max reduce only node axis. Context is permutation-invariant. Cache instance context at inference because the encoder is frozen. Do not make absolute coordinate orientation invariance claims.

### 6.2 Solution encoder: undirected edge sum

For centered positions define a symmetric edge feature:

```math
f_{ij}=[(p'_i+p'_j)/2\;\Vert\;|p'_i-p'_j|\;\Vert\;\|p'_i-p'_j\|_2\;\Vert\;c_x].
```

Edge MLP: `2*coord_dim + 1 + context_dim -> edge_hidden_dim -> d`. Shared for all edges; use the same instance context for old/new edges. `e_ij = EdgeMLP(f_ij) = e_ji`.

```math
z_y = E_\theta(x,y)=\frac{1}{\sqrt n}\sum_{(i,j)\in\mathcal E(y)}e_{ij}.
```

Tour edge embedding `[B,n,d]` reduces to `z [B,d]`. Cyclic shifts and reversals yield the same undirected edge multiset and embedding (within numeric tolerance).

For each move, compute the exact latent displacement without re-encoding every neighbor:

```math
\Delta z_a=(e_{ac}+e_{bd'}-e_{ab}-e_{cd'})/\sqrt n,
\quad v_a=\Delta z_a/\max(\|\Delta z_a\|_2,\epsilon).
```

Stack edge embeddings of the four affected edges `[B,M,4,d]` in a documented order `new_1,new_2,old_1,old_2`; add/subtract along the edge axis to `[B,M,d]`. Normalize only the final axis. Keep raw displacement for diagnostics; no detaching in chart training. Track fraction of near-zero displacements rather than silently hiding collapse. Test `E(x,y') - E(x,y) == Delta_z` numerically. No additional norm regularizer.

### 6.3 Decoder

Trainable matrix `W_vartheta [d,d]`, no bias, initialized to identity. It maps column-vector perturbation `delta` to `W_vartheta delta`. For move direction `v_a`:

```math
\ell_a=\frac{v_a^\top W_\vartheta\delta}{T_D},\qquad
p_\vartheta(a\mid x,y,\delta,\mathcal A)=\mathrm{softmax}_a(\ell).
```

For row-major batches, `mapped = delta @ W.T`, then `logits = mapped @ directions.transpose(-1,-2) / temperature`. `delta [B,Q,d]`, directions `[B,M,d]`, logits `[B,Q,M]` with `Q=M,P,K` depending on phase. A shared `W [d,d]` or per-instance `W [B,d,d]` must use the correct transpose and broadcasting. Use `log_softmax` for stable CE and policy gradients. The only decoder weights updated during test are `W` (`d*d` parameters per instance). Decoder samples a valid index in the candidate pool, then applies the selected move. Do not add a direct cost logit or a move bias in v2.

## 7. Elastic metric network and matrix operations

Given `[c_x || z_y] [B,context_dim+d]`, MetricMLP with configured hidden layers, SiLU, output `[B,d+d*r]`. Split raw diagonal `a [B,d]`, raw factor `V [B,d,r]`. Construct:

```math
D=\operatorname{diag}(d_{\min}+(d_{\max}-d_{\min})\operatorname{sigmoid}(a)),
\qquad U=u_{\max}\frac{V}{1+\|V\|_F},
\qquad G=D+UU^\top.
```

Compute Frobenius norm per instance over the last two dimensions (safe floor from config for gradient stability). `diag_embed` -> `[B,d,d]`. `U @ U.transpose(-1,-2)` -> `[B,d,d]`; indexed expression `G_ij = D_ij + sum_l U_il U_jl`. The denominator `1+||V||_F` allows `U=0` and bounds its magnitude; do not replace it with forced unit normalization. SPD guarantees:

```math
d_{\min} I \preceq G\preceq(d_{\max}+u_{\max}^2)I,\qquad
\kappa(G)\le(d_{\max}+u_{\max}^2)/d_{\min}.
```

Initialize diagonal raw bias as `log((g_init-d_min)/(d_max-g_init))`, equivalent to logit of the desired sigmoid output. Small nonzero final-layer weights via configured scale and zero low-rank bias keep `G` close to identity but permit gradients to `U` (all-zero low-rank branch can have zero gradient). Report initial eigenvalues. No explicit metric regularization loss.

Use dense batched Cholesky/linear solves for `d` small; no explicit matrix inverse unless needed for a diagnostic, and prefer `cholesky_solve(I,L)` for covariance. For `G=L L^T`, lower-triangular `L`:

```math
\log\det G=2\sum_i\log L_{ii},\quad
\Sigma=G^{-1}=L^{-\top}L^{-1},\quad
\delta=\sigma L^{-\top}\xi,\quad \xi\sim\mathcal N(0,I).
```

**Important:** sample using `solve_triangular(L.transpose(-1,-2), xi.transpose(-1,-2), upper=True).transpose(-1,-2)` when `xi [B,K,d]`. Solving with `L` rather than `L.T` in column convention yields the wrong covariance. Alternatively use Cholesky of `Sigma` and multiply row vectors by its transpose. Apply identical standard-normal draws for paired methods. Check SPD, finite values and shape at debug/test boundaries. If Cholesky fails, log exact jitter and retries; bounded config-based jitter only for roundoff, fail if exhausted. Do not silently change the metric or replace it by identity.

Optional later optimization (not required for smoke): `H=I_r+U^T D^{-1}U`, `logdet G=sum(log diag D)+logdet H`, `G^{-1}w=D^{-1}w-D^{-1}U H^{-1}U^T D^{-1}w`. Perturb-and-solve sampling: `w=D^{1/2}xi_d+U xi_r`, `delta=sigma G^{-1}w`; covariance equals `sigma^2 G^{-1}`. Test agreement with dense implementation if added. Do not make this a dependency for the small CPU profile.

## 8. Training algorithm (two-stage, exactly two objectives)

### 8.1 Stage A: local transition reconstruction

Train instance encoder, edge encoder and `W`; freeze metric. For each instance/anchor and its candidate pool, create one noisy direction per candidate action:

```math
\delta_i=v_i+\eta_i,\qquad \eta_i\sim\mathcal N(0,\sigma_{rec}^2 I),
\qquad L_{chart}=-\frac{1}{BM}\sum_{b=1}^{B}\sum_{i=1}^{M}\log p_\vartheta(i\mid x_b,y_b,\delta_i,\mathcal A_b).
```

`directions [B,M,d]`, noise same shape, logits `[B,M,M]`, target `[B,M]` with target index `i` for query `i`. Flatten only batch/query axes when using cross entropy. The positive and negative keys use the same trainable encoder; do not accidentally detach either. Optimize all encoder and decoder parameters with the configured optimizer and learning rate. Validation: freeze parameters, fixed candidate pools and noise seed, report CE, top-1 accuracy, displacement norm distribution and random-chance accuracy `1/M`. Do not claim that reconstruction of move IDs equals reconstruction of full tours. Report train and validation accuracy separately.

### 8.2 Stage B: search-aligned geometry learning

Freeze both encoders and decoder (`requires_grad_(False)` and eval mode); only MetricMLP is trainable. Do not add L_chart again, auxiliary rank loss, explicit volume loss or regularization term. Reset optimizer for this phase. Cache frozen features if helpful, ensuring refreshed candidate pools are respected.

At each anchor, sample `P` independent isotropic probes:

```math
\delta_j=\sigma_0\xi_j,\qquad \xi_j\sim\mathcal N(0,I_d).
```

Compute exact 2-opt cost changes for all `M` training moves. Define positive utility, then the conditional expected utility of each probe:

```math
R_a=\exp(\operatorname{clip}(-\Delta C_a/\tau,\ell_{min},\ell_{max})),
\quad w_j=\sum_{a=1}^{M}p_\vartheta(a\mid x,y,\delta_j,\mathcal A)R_a,
\quad \bar w_j=w_j/\sum_{k=1}^{P}w_k.
```

`delta [B,P,d]`; `prob [B,P,M]` from softmax over moves; `R [B,M]`; expected utility `[B,P]` obtained via `einsum('bpm,bm->bp', probs, utility)` (explicitly sum over the move dimension). Normalize weights along probe dimension. Use stable computation with configured numerical tolerance; clipped utility is strictly positive. All of this runs without gradient: the geometry target is detached from the frozen encoder/decoder. Exact delta computation is not a surrogate; expected utility is obtained by summing over the actual finite candidate distribution. Training can afford full candidate cost labels, inference cannot use these labels to pre-select actions.

Form cost-weighted uncentered second moment with shrinkage:

```math
S^*=(1-\alpha)\sum_{j=1}^{P}\bar w_j\delta_j\delta_j^\top+\alpha\sigma_0^2 I_d.
```

`einsum('bp,bpi,bpj->bij', normalized_weights, delta, delta)` yields `[B,d,d]` with entry `S_ik = sum_p w_p delta_pi delta_pk`. Do **not** subtract the weighted mean: the proposed Gaussian has zero mean and this is its optimal second-moment target. Use `sigma_0**2`, not a fixed identity scale. Optionally explicitly symmetrize as `(S+S.T)/2` to remove numerical asymmetry. Check positive definiteness. Log effective sample size `ESS = 1/sum(w_bar**2)`, target eigenvalues, and weight dispersion to diagnose noisy or uninformative probes.

Fit `G` as precision of the model proposal `N(0,sigma_0^2 G^-1)` by Gaussian KL, normalized per dimension:

```math
D_{KL}(\mathcal N(0,S^*)\|\mathcal N(0,\sigma_0^2G^{-1}))
=\tfrac12[\sigma_0^{-2}\operatorname{tr}(G S^*)-d+d\log\sigma_0^2-\log\det G-\log\det S^*],
```

```math
L_{geo}=\frac{1}{2dB}\sum_{b=1}^{B}[\operatorname{tr}(G_bS_b^*)/\sigma_0^2-\log\det G_b].
```

The second expression drops only constants independent of metric parameters. It is the actual optimization loss; it may differ from nonnegative KL and its absolute value is not a standalone quality metric. Use full KL as an optional diagnostic (not another optimized objective). Trace can be `einsum('bij,bji->b', G, S)` (explicit contraction `sum_i sum_j G_ij S_ji`); obtain logdet via §7. Do not accidentally multiply matrices elementwise and sum incorrectly for nonsymmetric inputs. Only gradients through `G` reach MetricMLP. For unconstrained SPD `G`, stationary optimum is `sigma_0^2 (S*)^-1`; parameterization may prevent exact matching. Unit-test the optimum in a synthetic SPD case. Validate with fixed probes and report held-out KL, condition number and metric variation.

### 8.3 Pseudocode

```python
# All names/values below refer to resolved config, not literals.
for epoch in tqdm(range(config.train.chart_epochs), desc='Chart epochs'):
    set_trainable(chart=True, metric=False)
    for batch in tqdm(train_loader, desc='Chart batches', leave=False):
        context, latent, directions = model.encode(batch)
        noisy_directions = directions + reconstruction_noise_like(directions, config)
        logits = decoder(noisy_directions, directions)
        loss = chart_cross_entropy(logits)
        chart_optimizer_step(loss)
    validate_chart_and_log(...)
    save_stage_checkpoint(...)

freeze_chart_and_decoder()
for epoch in tqdm(range(config.train.geometry_epochs), desc='Geometry epochs'):
    set_trainable(chart=False, metric=True)
    for batch in tqdm(train_loader, desc='Geometry batches', leave=False):
        with torch.no_grad():
            context, latent, directions = model.encode(batch)
            exact_delta = two_opt_delta_cost(batch)
            probes = sample_reference_gaussian(config, batch)
            probs = decoder(probes, directions).softmax(dim=-1)
            target = weighted_second_moment(probes, probs, exact_delta, config)
        precision = metric(context, latent)
        loss = geometry_kl_objective(precision, target, config)
        geometry_optimizer_step(loss)
    validate_geometry_and_log(...)
    save_stage_checkpoint(...)
```

Actual code must use the centralized tqdm wrapper with resolved settings. Track stage-local and global epoch indices. For each training seed, save stage-A checkpoint, final stage-B checkpoint, resolved config, training history CSV/JSON, wall times, seed states, model/optimizer states if resuming, architecture metadata, and split provenance. No test access during training/model selection. The default uses last epoch; if a best-validation rule is implemented, define its direction and tie policy in config before looking at test data.

## 9. Inference algorithm (surrogate-free)

For a fixed held-out instance `x`, start all methods from the same feasible initial tour. Cache fixed node/context/edge features when feasible; recompute `z_y`, candidate directions and metric at the current incumbent each iteration. Do not condition `G` on the sampled cost, or update its parameters on test. Draw `K` independent proposals from the method-specific covariance using standard Gaussian noise `xi [B,K,d]` and the configured sigma schedule. Same candidate pool is shared by all proposals of a given incumbent in an iteration.

```math
z_t=E_\theta(x,y_t),\quad G_t=M_\psi(c_x,z_t),\quad
\delta_k\sim\mathcal N(0,\sigma_t^2G_t^{-1}),\quad
a_k\sim p_{\vartheta_t}(a\mid x,y_t,\delta_k,\mathcal A_t),\quad
y'_k=T_{a_k}(y_t).
```

Evaluate true full cost of each sampled tour, check feasibility, then update incumbent:

```math
y_{t+1}=\arg\min_{y\in\{y_t,y'_1,\ldots,y'_K\}} C(x,y).
```

Retain incumbent on ties within configured improvement tolerance. Compute candidates from the **old** incumbent, and do not sequentially mutate it within the proposal batch. Track best-so-far at budget zero and each iteration. Default candidate budget `iterations * K = 256`; initial incumbent evaluation counted/logged separately, same for every method. No extra hidden objective evaluations or local search polishing for any main baseline. Report feasibility rate and assert no invalid accepted tours. This greedy 2-opt-only algorithm can get stuck at 2-opt local optima; explicitly disclose this scope limitation. No restart or double-bridge in v2.

### 9.1 Decoder test-time adaptation (mandatory)

Notation: `theta` denotes solution encoder, `psi` metric, `vartheta` decoder. Copy pretrained `W` into independent per-instance parameters for each new test instance and each method. Reset optimizer state too. **Never share or carry adapted weights across test instances or methods.** Freeze all other model parameters. For the fixed current incumbent and pool, the marginal policy is:

```math
\pi_{\vartheta,t}(a\mid x,y_t,\mathcal A_t)=\mathbb E_{\delta\sim q_t}p_\vartheta(a\mid x,y_t,\delta,\mathcal A_t),
\quad L_{test,t}(\vartheta,x)=\mathbb E_{\delta,a}[C(x,T_a(y_t))].
```

This is the concrete local on-policy version of the requested `L_test(vartheta,x) = E_{pi_*(.|x)} cost(y,x)`. Here `pi_*` means the induced current search policy over candidate tours; it is not a Gibbs-reweighted target. Since `q_t` is fixed relative to `vartheta` during the current update, use REINFORCE:

```math
\nabla_\vartheta L_{test,t}=\mathbb E[(C-b)\nabla_\vartheta\log p_\vartheta(a\mid x,y_t,\delta,\mathcal A_t)].
```

With `K>=2` sampled candidates, for each instance independently:

```math
b_k=\frac{\sum_{j\ne k} C_j}{K-1},\quad A_k=C_k-b_k,\quad
\widehat L_{PG}=\frac{1}{K}\sum_{k=1}^K\operatorname{stopgrad}(A_k)\log p_{\vartheta}(a_k\mid\cdots),\quad
\vartheta\leftarrow\vartheta-\eta\nabla_\vartheta\widehat L_{PG}.
```

Minimize, not maximize, the displayed loss (cost, not reward). `costs [B,K]`, LOO baseline via `(costs.sum(dim=-1, keepdim=True)-costs)/(K-1)`, selected log-prob via `log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)` -> `[B,K]`. Use all samples, including worse/duplicate candidates, no elite-only bias. Stop gradients through sampled actions, costs, encoder features, metric and perturbations. Only chosen log-prob has gradient to `W`. For per-instance batched `W [B,d,d]`, sum the per-instance mean PG losses over batch (not mean over batch) to match independent optimizer learning rates; verify single-instance vs batched equivalence. If gradient clipping is enabled, clip per-instance not globally across batch. Handle the final shorter batch correctly. Use configured SGD and update interval. Log PG loss, mean sampled cost, entropy and norm of decoder change; PG loss itself is not expected tour cost. No monotonic guarantee for `L_test` under stochastic update, only incumbent selection is monotonic.

### 9.2 Search pseudocode

```python
for instance_batch in tqdm(test_loader, desc=method_name):
    incumbents = clone_shared_initial_tours(instance_batch)
    decoder_weights = clone_pretrained_decoder_per_instance(instance_batch)
    reset_adaptation_optimizer_if_needed(...)
    context = frozen_instance_encoder(instance_batch)
    record_initial_cost(...)
    for step in tqdm(range(config.search.iterations), desc='Search', leave=False):
        with torch.no_grad():
            pool = sample_valid_moves(incumbents, config, rng)
            latent, directions = frozen_encoder(instance_batch, incumbents, pool)
            precision = frozen_metric(context, latent)
            covariance = method_specific_covariance(precision, config, ...)
            perturbations = sample_matched_gaussian(covariance, config, rng)
        # Enable gradients here ONLY when decoder adaptation is requested.
        log_probs = decoder_log_probs(perturbations, directions, decoder_weights)
        actions = sample_actions(log_probs.detach(), rng)
        candidates = apply_moves_to_same_incumbent(incumbents, pool, actions)
        costs = exact_tour_cost(candidates)
        if method_adapts and is_update_step(step, config):
            pg_loss = leave_one_out_cost_policy_loss(costs, log_probs, actions)
            adapt_decoder_only(pg_loss)
        incumbents = retain_best_feasible(incumbents, candidates, costs)
        record_budget_and_best_cost(...)
    save_instance_results(...)
```

Random 2-opt bypasses decoder and metric in the actual baseline (unless running separate diagnostics, time separately). For no-adaptation methods use no-grad/inference mode. For adaptation methods do not wrap decoder in `torch.inference_mode()`. Do not decode before the candidate pool and perturbations are ready. Save raw incumbent trajectories and final tours so external validation is possible.

## 10. Mandatory fair ablations

All latent methods use the **same frozen trained checkpoint** and same initial decoder weights. Only proposal covariance and adaptation flag vary. Let `Sigma(x,z) = G(x,z)^-1`, `s = trace(Sigma)/d`. All covariances below are multiplied by the common `sigma_t^2` before sampling. Do not multiply by sigma twice.

| Method | Proposal covariance / action sampling | Decoder update |
|---|---|---|
| random_2opt | Uniform over same-size feasible pool; no decoder | No |
| isotropic | `I` | No |
| scale_matched_isotropic | `s I` | No |
| shape_only | `Sigma / s` | No |
| global_metric | `Sigma_global = mean_train_states(Sigma)` | No |
| shuffled_instance_metric | `Sigma(x_other,z_other)` from another instance | No |
| elastic | `Sigma(x,z)` | No |
| isotropic_adapt | `I` | Yes |
| elastic_adapt | `Sigma(x,z)` | Yes |

`scale_matched_isotropic` recomputes scale from its own current incumbent state: its covariance and elastic covariance evaluated at that same state have equal trace, though trajectories may differ. `shape_only` removes scale variation and preserves shape/orientation. Global covariance must be computed on training states only, stored once per model checkpoint; invert mean covariance if precision representation is needed, do not average precision instead. Use a deterministic reference set of training anchors, record IDs. Shuffled metric uses a reproducible cross-instance derangement with no self-matches, compatible across inference batches (precompute mapping across complete test set; e.g. fixed bank of other-instance initial anchors, then document that it is frozen and compare additionally with matched-state shuffling if feasible). Never shuffle a batch of size one or fall back silently to full elastic. Shuffling must be an explicit reproducible rule, not random test tuning. Add a rotation or spectrum-preserving shuffled orientation diagnostic if useful, with every setting in config.

Use common random numbers for candidate positional indices, Gaussian samples, and categorical uniforms at corresponding instance/seed/step/proposal where possible. Use distinct named RNG streams so one method's implementation does not perturb later random draws. Different incumbent tours naturally lead to different candidate actions; same indices are not the same geometric edges. For categorical coupling use inverse CDF of probabilities with shared uniform draws, clipping final indices only for floating-point roundoff. Record actual RNG seeds and mapping. Primary comparison fixed budget and fixed common sigma; optional validation-tuned isotropic chooses sigma on validation, then evaluates held-out test with it. No test-set tuning. Optional CMA-ES/online covariance baseline is a separate future comparison and cannot be claimed if not implemented.

## 11. Metrics, diagnostics, and interpretation

For each method, save per-instance IDs, model seed, search seed, initial cost, final cost, full best-so-far cost trace, final tour, accepted move count, objective evaluation counts, decoder calls (batched calls and individual decoded proposals), duplicate/unique candidate counts with clearly specified scope (within iteration or run), feasibility rate, inference wall time and adaptation statistics if applicable. Include initialization time and separate model-only search time; CPU threads and batch size must be logged. Avoid expensive diagnostics inside measured inference time; record diagnostics separately and label overhead. Run all methods under identical resource settings. Log `mean`, `std`, median and quantiles of final cost, relative initial improvement, and paired relative difference versus isotropic:

```math
I_i=(C_{init,i}-C_{final,i})/C_{init,i},\qquad
D_i=(C_{iso,i}-C_{method,i})/C_{iso,i}.
```

Positive `D_i` favors method. Multiply by 100 only when reporting percent (mathematical unit conversion). Report paired win/tie/loss using configured tolerance. Report per-seed results and uncertainty across independent model seeds. Default same test instances across seeds: 64 unique instances and 192 seed-instance runs; **not** 192 independent test instances. For bootstrap CI, resample paired instance IDs (preserve all methods and seeds for each ID) and report conditional-on-trained-seeds uncertainty; additionally report per-seed effects and optionally hierarchical/bootstrap across seeds with clear caveat of few seeds. Never treat correlated seed-instance runs as iid. If optional reference optimal tours are provided, verify provenance and define gap `100*(C-C_ref)/C_ref`; otherwise do not call relative improvement an optimality gap. No significance or novelty claim based only on a smoke test.

### 11.1 Geometry collapse diagnostics (required)

This is the central risk found in the previous v2 prototype: nominal instance conditioning did not necessarily affect search, and global/shuffled metrics could behave like the full metric. Reproduce the diagnosis, not the previous numeric outcomes. Use held-out validation anchors for exploratory analysis (test diagnostics only after protocol is fixed), multiple tours per instance for state variation. Make count/corruption levels configurable.

For covariance `Sigma_b` or precision `G_b` (name explicitly), compute:

```math
\kappa(G)=\lambda_{max}(G)/\lambda_{min}(G),\qquad
v(G)=\tfrac12\log\det G,\qquad
s(\Sigma)=\operatorname{tr}(\Sigma)/d,
```

```math
\bar G=\tfrac1J\sum_{j=1}^{J}G_j,\qquad
V_{rel}=\frac{\sqrt{J^{-1}\sum_j\|G_j-\bar G\|_F^2}}{\max(\|\bar G\|_F,\epsilon)}.
```

Also compute shape-normalized covariance `Sigma/s` variation to separate scale and orientation; between-instance variation of per-instance means; within-instance variation across anchor tours; eigenvalue distribution; effective dimension `(trace Sigma)^2/trace(Sigma^2)`; context/latent feature standard deviation; reconstruction accuracy and near-zero displacement fraction. Distinguish statistical variation from functional value: full metric should be tested against global and shuffled controls, and compare paired search trajectories. For sensitivity diagnostic use exact mean absolute sampled 2-opt delta per anchor (same operator family, unit graph distance) and correlate with `v(G)`; constant inputs should yield undefined/null correlation, not zero by fiat. Can estimate held-out improving-move probability and expected best-of-K improvement by marginalizing exact action costs on diagnostic candidate pools, using separate logged diagnostic budget, **never** feed these into inference selection. Save matrix/eigenvalue samples for reproducibility; plots are descriptive, not proof.

### 11.2 Acceptance criteria for research (not implementation gates)

- Compare elastic vs plain isotropic: does learned proposal improve search?
- Compare elastic vs scale-matched isotropic and shape-only vs isotropic: is anisotropic shape useful beyond step size?
- Compare elastic vs global/shuffled metric: does conditioning itself matter?
- Compare elastic_adapt vs isotropic_adapt: does metric help when both decoders adapt? Also compare adapted vs frozen variants independently.
- Report uncertainty and failures, including cases of geometry collapse. No requirement to force a favorable result. If all matrices converge to nearly constant, or conditioning has no effect, the central instance-conditioned geometry hypothesis remains unverified. Do not silently change method, metric, or datasets to obtain a win.

## 12. Tests (pytest, mandatory before smoke)

Add fast CPU tests with dimensions/seeds/tolerances supplied by dedicated test fixtures/config (small examples and literal mathematical reference matrices are allowed as test data). Cover at least:

1. TSP cost includes closing edge; enumeration count `n(n-3)/2`; all pairs valid; valid moves preserve permutation; exact delta agrees with full recomputation.
2. Instance encoder permutation invariance; solution embedding rotation/reversal invariance; incremental edge displacement equals re-encoding; candidate directions finite; indexing is correct at wraparound.
3. Decoder shape and logits match explicit loop calculation; probabilities sum to one; CE gradients update encoder and decoder; per-instance `W` orientation correct.
4. Metric symmetry/SPD/eigenvalue bounds and low-rank factor norm; near-identity initialization; logdet and trace agreement with independent dense formulas; nonzero gradients to metric output; KL optimum synthetic case.
5. Gaussian sampling uses correct triangular orientation, empirical covariance matches `sigma^2 G^-1` within configured statistical tolerance (use a non-diagonal test matrix); isotropic/trace-matched/shape-only covariances have expected traces; global covariance averaging is correct.
6. Weighted target shape, normalization, shrinkage, zero-centered second moment, scale dependence when reference std differs from one; finite gradients; verify frozen parameters unchanged during Stage B.
7. REINFORCE sign with controlled two-action example; LOO baseline excludes self; only decoder weights update; adaptation isolated per instance; batched and single-instance updates match; no hidden cost labels used by inference.
8. Incumbent costs nonincreasing, exact evaluation budget, feasibility, identical starts, reset decoder and RNG coupling; shuffled mapping has no self-match; random baseline does not invoke metric/decoder.
9. Data splits reproducible and disjoint; invalid config rejected; checkpoint load reproduces outputs; logs match requested timestamp/filename/line format with real source values; no duplicated handlers; tqdm enabled and compatible with file logs.
10. Tiny end-to-end integration test exercises both training stages, both inference adaptation settings, and output files. This tiny test is additional to, not a replacement for, the full 16-epoch CPU smoke experiment.

## 13. Run commands and artifacts

Provide documented CLI commands in README (actual CLI must match). Example:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python run_generate_data.py --config configs/tsp100_smoke.yaml
python run_train.py --config configs/tsp100_smoke.yaml --seed 7
python run_test.py --config configs/tsp100_smoke.yaml --checkpoint PATH_TO_CHECKPOINT
python run_experiment.py --config configs/tsp100_smoke.yaml
```

`--seed 7` is an explicit user CLI override, not a hardcoded implementation default. Orchestrator uses configured seed/method lists and can resume completed runs after verifying config/checkpoint identity. Log and propagate failed child runs. Output structure (actual paths configurable, collision-safe run ID):

```text
outputs/<experiment>/<run_id>/
  resolved_config.yaml
  log.txt
  environment.json
  training_history.csv
  checkpoints/chart.pt
  checkpoints/final.pt
  global_covariance.pt
  per_instance_results.csv
  search_curves.csv
  geometry_diagnostics.json
  summary.json
  summary.csv
  plots/training.png
  plots/search_cost_vs_budget.png
  plots/paired_improvement.png
  plots/geometry_variation.png
```

Multi-seed experiment output should also contain aggregate summaries and seed-specific subdirectories/logs. Store config, run metadata, actual timestamps, artifact paths and dataset fingerprints. CSV/JSON schemas documented; no NaN JSON (use null for undefined). Plot best-so-far cost vs true candidate-evaluation budget, relative differences with CI, and geometry diagnostics. All plots generated from saved raw data; no manually entered numbers. CPU timings depend on environment: measure, do not promise a runtime.

## 14. Implementation order / completion checklist

- [ ] Inspect repository; implement config/validation/logger/tqdm/RNG utilities first.
- [ ] Implement TSP dataset generation and exact cost/2-opt primitives; unit-test.
- [ ] Implement node/edge encoder, chart decoder, bounded SPD metric and matrix helpers; unit-test tensor shapes, invariants and sampling.
- [ ] Implement Stage A and Stage B train/validation, checkpointing, history.
- [ ] Implement inference, per-instance decoder adaptation, and fair budget tracking.
- [ ] Implement all nine mandatory methods, paired statistics and collapse diagnostics.
- [ ] Run pytest and fix actual failures.
- [ ] Generate independent data splits; run full default 16-epoch CPU smoke for configured seeds on TSP100; execute all mandatory inference methods.
- [ ] Verify saved results, feasibility, counts, no test leakage, and logs; report actual measured outcomes (including negative outcomes).
- [ ] Finish README with reproducible commands, config reference, formulas and limitations.

Codex final report must list changed files, exact commands executed, test pass/fail count, checkpoint/log/result paths, parameter count, actual training epochs per seed, actual mean costs and paired comparisons, geometry collapse diagnostics, and limitations or unexecuted tasks. A runnable implementation with truthful negative research results is a success; a favorable result without controlled evaluation is not.

## 15. Explicitly deferred: v2.1 and later research

Do not implement these as part of v2 or quietly add new losses. Document as future work only:

- richer state conditioning (standardized tour edge statistics, local density, orientation features) and informative candidate pools shared across baselines;
- Direct Best-of-K geometry training in place of covariance-fitting loss, not in addition to it. The exact finite-action order-statistic objective uses sorted clipped exact deltas `c_i=min(0,Delta C_i)`, estimated marginal probabilities `p_i`, `F_i=sum_{j<=i}p_j`, and `sum_i c_i[(1-F_{i-1})^K-(1-F_i)^K]`. This is exact conditional on the Monte Carlo marginal estimate, not an unbiased estimator of the infinite-probe objective. No surrogate needed;
- stronger basin-changing operators, global-vs-instance-only-vs-state metric comparisons, validation-tuned online covariance/CMA-ES baselines, and distribution/size generalization;
- Gibbs target sampling or true Riemannian geodesic integration only with separate theoretical justification.

A key v2 limitation: zero-mean Gaussian second-moment fitting cannot capture odd first-order utility signals under a symmetric reference distribution, and uniformly sampled neighborhoods may have weak useful anisotropy. Diagnose rather than masking it with extra losses. The planned tests establish correctness and preliminary search utility, not a proof of global Riemannian geometry or statistically significant instance-conditioned improvements.

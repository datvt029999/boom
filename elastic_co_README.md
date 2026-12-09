# ELASTIC-CO CPU smoke test

This is a local-chart prototype, not the full research proposal. It has 5,328 parameters, latent dimension 8, diagonal-plus-rank-2 precision, 6 epochs of chart reconstruction followed by 10 epochs of geometry fitting. No surrogate or objective predictor is used.

## Reproduce
Requires Python 3, NumPy and PyTorch. Run in this directory:

```sh
python elastic_co_smoke.py --seed 7 --out elastic_co_results.json
python elastic_co_smoke.py --seed 8 --out elastic_co_results_seed8.json
python elastic_co_smoke.py --seed 9 --out elastic_co_results_seed9.json
python elastic_co_diagnostics.py
```

Each training seed uses 512 independent uniform Euclidean TSP100 instances and 64 disjoint test instances. Train anchors are nearest-neighbor tours with 0/2/5/10/20 random 2-opt perturbations. All test methods start from the same nearest-neighbor tour plus five random 2-opt moves. Search uses 32 rounds, 8 stochastic candidate proposals per round, and a common pool of 64 randomly sampled legal 2-opt moves. It keeps the best incumbent. All sampled tours are checked for feasibility. There are 256 evaluated candidate tours per instance per method (plus initial tour), no LKH/Concorde reference, and no validation tuning. Candidate geometry features include edge lengths; only chosen moves have full costs evaluated during inference. The timing implementation computes the metric even for control arms, so measured wall time is not a standalone optimized baseline comparison.

`iso`, `scale`, `shape`, `elastic` compare I, trace-matched isotropic covariance, trace-normalized learned covariance, and learned covariance respectively. `_adapt` updates the 8x8 decoder per test instance using on-policy REINFORCE and a leave-one-out baseline. This optimizes the conditional local policy expectation, not the full Gibbs target from LGS. The post-hoc diagnostic uses a fixed covariance averaged on training states or shuffles precision across test instances. Its results are identical to elastic for all three seeds, indicating that the learned metric is effectively global. Thus small improvements over isotropic search are not evidence for instance-conditioned elasticity. No optimality gap or statistical significance claim is supported.

The JSON files contain raw instance-wise costs, search trajectories, training losses and run timings. The `.pt` files contain model state dictionaries. The diagnostic is exploratory and not a preregistered comparison.

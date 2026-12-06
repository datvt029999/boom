# ELASTIC-CO controlled geometry pilot

Run `2026-12-06_23-37-19-390030_UTC+07__elastic_geometry_smoke_tsp100`. Status **completed**. Measured elapsed time 4727.68 s.

Does a trace-normalized local covariance improve search with the same representation, decoder and compute budget?

CPU TSP100, training seed 42. Hardware Intel64 Family 6 Model 140 Stepping 1, GenuineIntel, PyTorch 2.6.0+cpu, 4 intra-op threads, 1 inter-op. Training and teacher costs are offline. The search timer includes initialization, encoding, metric, Cholesky, repair, refinement and objective.

## Data and training

- train: 1024 instances, 58311 valid neighbors, 27847 improving neighbors, 253.75 s to generate.
- val: 256 instances, 14604 valid neighbors, 6943 improving neighbors, 61.45 s to generate.

Representation gate **passed** on 256 validation instances. Within-instance paired F1 gain 0.02207, BCE reduction 1.94684. Normalized effective rank 1.78 across 1024 distinct anchor observations.

Stage 1 completed 32000 reconstruction updates. Minimum validation BCE selected update 31840. Stage 2 completed 160000 metric-only updates using 3963 valid frozen training anchors. Selected update 144088, validation KL 0.44107. Isotropic KL 1.03719.

Selected model SHA-256 `21840ec1273b00cfb1223ebc5d1ce0188d581d9894e1025490eda718e74d122b`. Representation SHA-256 `1f3d46a86e177946459180d21e4babc745c99f4def495c8ba1ba2caf0864970d`.

Independent audit checked all cached tour costs and 64 final search tours across 16 shared initial states.

## Paired search outcomes

16 val instances. Shared sigma 0.4 selected by isotropic validation utility on the preregistered grid. Fixed parents use the same standard normals across modes. Direction utility is a fraction of incumbent cost. Fixed-budget RI differences are percentage points.

| Effect, learned minus control | Mean difference | 95% paired CI | Wins / ties / losses |
|---|---:|---|---|
| H1 utility vs isotropic | 5.60652e-06 | [-0.000161056, 0.000215609] | 5 / 1 / 10 |
| H2 RI at 128 proposals | -0.280546 | [-0.614191, -0.0145255] | 2 / 7 / 7 |
| H3 RI at 1 second | -0.274457 | [-0.685584, 0.1172] | 2 / 7 / 7 |
| H4 utility vs shuffled | 3.13389e-05 | [-1.55676e-05, 9.6301e-05] | 8 / 4 / 4 |

| Budget | Method | 1% target hits | Mean capped cost |
|---|---|---:|---:|
| candidate | isotropic | 9/16 | 141.6875 |
| candidate | full_geometry | 7/16 | 163.2500 |
| time | isotropic | 10/16 | 0.8362 |
| time | full_geometry | 10/16 | 0.9458 |

The paired interval at one second includes zero. This pilot does not establish a wall-clock advantage. Uncertainty is conditional on this training seed. Validation was also used for model selection and calibration. Held-out performance and variation across training seeds remain unmeasured.

## Independent teacher diagnostic

| Sigma | Matched anchors | Oracle minus isotropic utility | 95% paired CI |
|---:|---:|---:|---|
| 0.05 | 61 | -6.263808351780374e-05 | [-0.00024395494778121815, 5.3098574580425494e-05] |
| 0.1 | 61 | -0.00019113025494789588 | [-0.0004748533634297102, 3.0358972896286743e-05] |
| 0.2 | 61 | -0.00017439886221508858 | [-0.0005058248174919427, 4.257985075167353e-05] |
| 0.4 | 61 | -0.00016380259220886571 | [-0.00042161172536401263, 8.706518379376154e-05] |

## Measured offline effort

Pool preparation took 316.72 s. Training, cache, gate and teacher diagnostics together took 4307.03 s. The oracle substage accounted for 89.09 s of that total.

## Reproduction and measurements

From the package directory run `python -m pytest -q tests` and `python smoke.py --config configs/geometry_smoke.yaml --split val --pilot`. Each run records its environment, configuration, operator counts, exact costs and selection fingerprints.

- [Configuration](resolved_config_2026-12-06_23-37-19-390030_UTC+07.yaml)
- [Pool fingerprints](dataset_manifest_2026-12-06_23-37-19-390030_UTC+07.json)
- [Updates](train_2026-12-06_23-37-19-390030_UTC+07.jsonl)
- [Representation gate](representation_gate_2026-12-06_23-37-19-390030_UTC+07.json)
- [Selected model](best_val_2026-12-06_23-37-19-390030_UTC+07.pt)
- [Isotropic sigma grid](calibration_2026-12-06_23-37-19-390030_UTC+07.csv)
- [Validation lock](eval_locked_2026-12-06_23-37-19-390030_UTC+07.yaml)
- [Paired budget curves](paired_budgets_2026-12-06_23-37-19-390030_UTC+07.csv)
- [Censored targets](time_to_target_2026-12-06_23-37-19-390030_UTC+07.csv)
- [Measured search traces](search_trace_2026-12-06_23-37-19-390030_UTC+07.jsonl)
- [Fixed-parent diagnostics](direction_results_2026-12-06_23-37-19-390030_UTC+07.csv)

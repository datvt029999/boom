# ELASTIC-CO controlled geometry pilot

Run `2026-12-05_23-44-42-649940_UTC+07__elastic_geometry_smoke_tsp50`. Status **completed**. Measured elapsed time 187.22 s.

Does a trace-normalized local covariance improve search with the same representation, decoder and compute budget?

CPU TSP50, training seed 42. Hardware Intel64 Family 6 Model 140 Stepping 1, GenuineIntel, PyTorch 2.6.0+cpu, 4 intra-op threads, 1 inter-op. Training and teacher costs are offline. The search timer includes initialization, encoding, metric, Cholesky, repair, refinement and objective.

## Data and training

- train: 256 instances, 14654 valid neighbors, 6514 improving neighbors, 21.85 s to generate.
- val: 32 instances, 1840 valid neighbors, 808 improving neighbors, 3.03 s to generate.

Representation gate **passed** on 32 validation instances. Within-instance paired F1 gain 0.02609, BCE reduction 1.29350. Normalized effective rank 2.14 across 128 distinct anchor observations.

Stage 1 completed 600 reconstruction updates. Minimum validation BCE selected update 592. Stage 2 completed 300 metric-only updates using 957 valid frozen training anchors. Selected update 270, validation KL 0.46393. Isotropic KL 1.03274.

Selected model SHA-256 `07ce1218d3e5339f83fbedc831bb656a38c0c5176758a68a12c330057b8802b5`. Representation SHA-256 `482ee8e9e11e12f316f8d1894f4658828757baf00bf66d96b18d422427b8637b`.

Independent audit checked all cached tour costs and 64 final search tours across 16 shared initial states.

## Paired search outcomes

16 val instances. Shared sigma 0.4 selected by isotropic validation utility on the preregistered grid. Fixed parents use the same standard normals across modes. Direction utility is a fraction of incumbent cost. Fixed-budget RI differences are percentage points.

| Effect, learned minus control | Mean difference | 95% paired CI | Wins / ties / losses |
|---|---:|---|---|
| H1 utility vs isotropic | 6.19314e-05 | [-3.78771e-05, 0.000171877] | 9 / 1 / 6 |
| H2 RI at 128 proposals | -0.501597 | [-1.04015, -0.0419092] | 0 / 12 / 4 |
| H3 RI at 1 second | -0.171761 | [-0.606586, 0.0949068] | 1 / 13 / 2 |
| H4 utility vs shuffled | 3.60618e-05 | [9.46817e-06, 6.697e-05] | 7 / 8 / 1 |

| Budget | Method | 1% target hits | Mean capped cost |
|---|---|---:|---:|
| candidate | isotropic | 7/16 | 144.5000 |
| candidate | full_geometry | 7/16 | 144.5625 |
| time | isotropic | 8/16 | 1.0490 |
| time | full_geometry | 7/16 | 1.1278 |

The paired interval at one second includes zero. This pilot does not establish a wall-clock advantage. Uncertainty is conditional on this training seed. Validation was also used for model selection and calibration. Held-out performance and variation across training seeds remain unmeasured.

## Independent teacher diagnostic

| Sigma | Matched anchors | Oracle minus isotropic utility | 95% paired CI |
|---:|---:|---:|---|
| 0.05 | 59 | 5.283484469624164e-06 | [0.0, 1.5850453408874227e-05] |
| 0.1 | 59 | -3.958716161422092e-05 | [-0.00012114049347752894, 3.429904881234941e-05] |
| 0.2 | 59 | -0.00011549488196875915 | [-0.0002737495323551928, 2.1924504107775094e-05] |
| 0.4 | 59 | -6.468744442762308e-05 | [-0.00029815743386651965, 0.0001487531052806555] |

## Measured offline effort

Pool preparation took 25.57 s. Training, cache, gate and teacher diagnostics together took 68.11 s. The oracle substage accounted for 46.49 s of that total.

## Reproduction and measurements

From the package directory run `python -m pytest -q tests` and `python smoke.py --config configs/geometry_smoke.yaml --split val --pilot`. Each run records its environment, configuration, operator counts, exact costs and selection fingerprints.

- [Configuration](resolved_config_2026-12-05_23-44-42-649940_UTC+07.yaml)
- [Pool fingerprints](dataset_manifest_2026-12-05_23-44-42-649940_UTC+07.json)
- [Updates](train_2026-12-05_23-44-42-649940_UTC+07.jsonl)
- [Representation gate](representation_gate_2026-12-05_23-44-42-649940_UTC+07.json)
- [Selected model](best_val_2026-12-05_23-44-42-649940_UTC+07.pt)
- [Isotropic sigma grid](calibration_2026-12-05_23-44-42-649940_UTC+07.csv)
- [Validation lock](eval_locked_2026-12-05_23-44-42-649940_UTC+07.yaml)
- [Paired budget curves](paired_budgets_2026-12-05_23-44-42-649940_UTC+07.csv)
- [Censored targets](time_to_target_2026-12-05_23-44-42-649940_UTC+07.csv)
- [Measured search traces](search_trace_2026-12-05_23-44-42-649940_UTC+07.jsonl)
- [Fixed-parent diagnostics](direction_results_2026-12-05_23-44-42-649940_UTC+07.csv)

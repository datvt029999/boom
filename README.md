# ELASTIC-CO Lite

Run the commands from `prj/elastic_co_lite/` using the CPU Python environment in `requirements.txt`. The existing TSP100 configuration selects joint training. The independent `configs/geometry_smoke.yaml` profile selects two-stage TSP50 training.

```powershell
python -m pytest -q tests -p no:cacheprovider
python smoke.py --config configs/geometry_smoke.yaml --split val --pilot --max-hours 4
```

Each invocation creates `runs/<local-date_time_UTC+07>__<kind>/`. Its `log.txt` and console output include the timestamp, Python source file, line number and message. A terminal shows tqdm for data generation, training, cache construction and evaluation. Progress output stays outside each timed solve. `runs/run_history.jsonl` indexes new run events. Checkpoints, resolved configurations, numerical logs and reports use the run timestamp.

## Scientific protocol

1. Generate 256 independent training and 32 validation instances. The four anchor strata are random, nearest neighbor, partially refined nearest neighbor and solver-style fully refined nearest neighbor. Mask repeated/invalid teacher slots. Raw costs are float64.
2. Train I/E/D for at most 600 updates using balanced upper-edge BCE. Select the lowest validation reconstruction BCE. The same-instance shuffle gate compares top-N undirected edge F1 and BCE. A failed gate stops the pipeline.
3. Freeze representation weights and normalization buffers. Encode valid teacher tours once, in chunks. Persist cache provenance for each split. Use empirical uncentered second moments of improving normalized displacements, scaled to trace d and shrunk by 10% toward identity. Invalid anchors receive zero loss weight.
4. Compare oracle shape with isotropic noise on independently generated validation teachers. Optimize M alone for at most 300 updates using Gaussian forward KL divided by d. Select minimum validation KL. The geometry module uses one hidden layer and a strictly positive diagonal plus a low-rank correction. Both primary search shapes have trace d.
5. Pick a single sigma on validation by mean isotropic fixed-parent utility. The entire grid is recorded. The primary comparison uses that sigma for both methods, the same per-proposal normals, the same deterministic cuts/repair and the same two-step post-2-opt cap. The shuffle diagnostic rotates instance IDs and retains the anchor slot. Warm-up uses an unrelated synthetic instance.
6. The validation pilot uses 16 paired instances, one training seed and one search seed. Primary endpoints are mean positive utility per fixed-parent proposal, relative improvement at 128 started proposals and relative improvement after one inclusive second. Target cost is 1% below the refined initialization. Censor at the actual cap. The paired bootstrap resamples instances after aggregating anchors/seeds.

The default validation direction is computed after the isotropic calibration so its main comparison uses exactly the locked sigma. The independent oracle runs before metric fitting. Checkpoints from the joint TSP100 experiment belong to a different scientific protocol.

## Code and tensors

| Requirement | Implementation |
|---|---|
| Raw distances, closeness and tour relations | `problems/tsp/adapter.py`, `objective.py` |
| Four-slot learned query pooling, one-hop encoding, FiLM scoring | `models/instance_encoder.py`, `solution_encoder.py`, `decoder.py` |
| Reconstruction, normalization freeze, cache, separated optimizers and resume | `two_stage.py`, `train.py`, `losses/geometry.py` |
| Independent teacher proposals and fixed parents | `evaluation/oracle_geometry.py`, `direction_test.py` |
| Shared (1+4)-ES, cached factor and sparse repair | `search/evolution_strategy.py`, `gaussian.py`, `ledger.py` |
| Calibration, validation lock, paired costs, CI and handoff | `evaluation/controlled.py`, `fixed_budget.py`, `geometry_report.py` |
| Configuration, console/file logging, run history and provenance | `artifacts.py` |

The model call is `model(x, scaled_distances, tours)`. Shapes are `[B,N,3]`, `[B,N,N]` and int64 `[B,T,N]`. Default reconstruction output is `[B,T,N,N]`. With `return_encoding=True` it also returns nodes `[B,N,H]`, context `[B,C]` and raw tour codes `[B,T,d]`. The normalizer maps raw codes to the normalized coordinates used by M. Sparse decoding prepares `q,k[B,T,N,S]` and scores only pairs `[B,T,P,2]`. Stage two uses `context[A,C]`, `z_anchor[A,d]`, `target_shape[A,d,d]` and a boolean `geo_valid[A]`. A Cholesky factor is cached per incumbent. Isotropic uses the identity directly.

## Training, resume and standalone evaluation

```powershell
python train.py --config configs/geometry_smoke.yaml
python train.py --config $resolvedConfig --resume $lastCheckpoint --max-hours 4
python evaluate.py --checkpoint $selectedCheckpoint --experiment representation --split val
python evaluate.py --checkpoint $selectedCheckpoint --experiment oracle --split val --pilot
python evaluate.py --checkpoint $selectedCheckpoint --experiment calibrate --split val --pilot
python evaluate.py --checkpoint $selectedCheckpoint --experiment direction --split val --pilot --locked-config $validationLock
python evaluate.py --checkpoint $selectedCheckpoint --experiment benchmark --split val --pilot --locked-config $validationLock
```

Use actual paths to the timestamped files. Resume creates a new run and verifies the original config, offline pool hashes and cached target provenance. It restores optimizer state, deterministic batch cursor, RNG and selected validation weights. Previously consumed operational time is charged to the resumed run. Pool generation saves completed instances on interruption. Restart incomplete pool generation as a new run.

The selected checkpoint, full stage logs, calibration CSV, independent candidate/time traces and report are in the run directory. To regenerate the report and plots from recorded observations, use `python -m evaluation.geometry_report $runDirectory`. A standalone held-out direction or benchmark evaluation requires the validation lock; the validation pilot does not read test instances.


# Chay lai so sanh learned geometry va isotropic

Huong dan nay chay lai pilot TSP50 tu dau: tao du lieu, train representation, train metric geometry, calibration tren validation, sau do so sanh `full_geometry` voi `isotropic` voi cung solver va ngan sach.

## 1. Mo PowerShell tai thu muc package

Tat ca lenh Python ben duoi phai chay khi current directory la `prj/boom/elastic_co_lite`.

Neu terminal dang o `prj`:

```powershell
Set-Location .\boom\elastic_co_lite
```

Hoac chuyen truc tiep bang duong dan tuyet doi:

```powershell
Set-Location "C:\Users\Long_He\Downloads\Can xong gap\prj\boom\elastic_co_lite"
```

Kiem tra thu muc hien tai:

```powershell
(Get-Location).Path
```

Duong dan ket thuc bang `prj\boom\elastic_co_lite`. Dung Python environment da cai cac dependency runtime cua project (bao gom PyTorch va cac goi Python duoc code import); package nay khong co `requirements.txt` rieng o thu muc goc.

## 2. Chay kiem tra va pilot

Kiem tra tests:

```powershell
python -m pytest -q tests -p no:cacheprovider
```

Chay lai pipeline so sanh:

```powershell
python smoke.py --config configs/geometry_smoke.yaml --split val --pilot --max-hours 4
```

Lenh nay dung CPU va config seed 42 mac dinh. `--max-hours 4` la gioi han thoi gian toi da, khong phai thoi gian chay co dinh. Pilot truoc hoan tat trong khoang 3 phut tren may da tao report; thoi gian may ban co the khac.

## 3. Tim report va artifact

Moi lan chay tao mot thu muc moi trong `runs/`, co ten dang:

```text
runs/<timestamp>__elastic_geometry_smoke_tsp50/
```

Lay run moi nhat bang PowerShell:

```powershell
$run = Get-ChildItem .\runs -Directory |
    Where-Object { $_.Name -like '*__elastic_geometry_smoke_tsp50' } |
    Sort-Object LastWriteTime -Descending |
    Select-Object -First 1
$run.FullName
Get-Content (Join-Path $run.FullName 'REPORT.md')
```

Report va cac artifact chinh:

- `REPORT.md`: ket qua, paired confidence intervals va gioi han cua pilot.
- `gap_vs_evals_*.png`, `gap_vs_time_*.png`: cost change theo so proposal va wall-clock time. Gia tri am hon nghia la cost giam nhieu hon.
- `target_hit_ecdf_*.png`: ty le dat muc tieu giam cost 1% theo thoi gian va so proposal.
- `runtime_breakdown_*.png`: thoi gian do duoc theo cac stage cua solve.
- `paired_budgets_*.csv`, `time_to_target_*.csv`, `search_trace_*.jsonl`: du lieu so sanh chi tiet.
- `eval_locked_*.yaml`: sigma va protocol duoc khoa sau calibration tren validation.

## Pham vi ket qua

Day la validation pilot voi 16 instance, mot training seed va mot search seed. Lenh tren chua danh gia held-out test set va khong du de ket luan ve kha nang tong quat qua nhieu seed. Khong sua file config hoac artifact trong run neu muon giu dau vet tai lap cua lan chay.
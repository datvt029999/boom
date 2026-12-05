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
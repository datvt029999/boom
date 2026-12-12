# ELASTIC-CO v2 cho Euclidean TSP100

Mô hình học phân phối đề xuất các phép đảo đoạn 2-opt quanh một tour hiện tại. Chi phí là tổng độ dài Euclid của chu trình kín, bao gồm cạnh từ thành phố cuối về thành phố đầu. Mọi phương pháp so sánh dùng cùng checkpoint, cùng tour ban đầu và cùng ngân sách đánh giá.

## Cấu trúc dự án

Chạy các lệnh dưới đây từ thư mục `prj/boom`. Python tìm trực tiếp các module trong `losses/` và `utils/` từ thư mục này.

```text
configs/          tsp100_smoke.yaml và file cấu hình tương thích elastic_co_config.json
data/             tsp100_train_seed1233.pt, tsp100_val_seed1234.pt, tsp100_test_seed1235.pt
model.py          InstanceEncoder, TourEncoder, MetricNetwork, MoveDecoder và Model
problem.py        đọc split, dựng tour, sinh move 2-opt và tính chi phí chu trình
train.py          huấn luyện hai stage, chuẩn bị dữ liệu và chạy thí nghiệm theo seed
test.py           vòng search 2-opt, đánh giá một checkpoint, chẩn đoán validation
losses/           representation.py và geometry.py
utils/            logger, config/schema, checkpoint, CLI, evaluation và diagnostics
.gitignore
requirements.txt
plan.md
README.md
```

## Chạy từ prj/boom

```powershell
python -m pip install -r requirements.txt
python train.py --config configs/tsp100_smoke.yaml
python test.py --config configs/tsp100_smoke.yaml --checkpoint "<run>/checkpoints/final.pt"
```

Thay `<run>` bằng thư mục output ghi trong log của lệnh train. Với thí nghiệm nhiều seed, checkpoint nằm dưới `<run>/seed-<seed>/checkpoints/final.pt`. Có thể xem tùy chọn bằng `python train.py --help` hoặc `python test.py --help`.

| Tác vụ | Lệnh từ thư mục hiện tại |
|---|---|
| Chuẩn bị hoặc đọc lại train/validation | `python train.py generate` |
| Chọn seed huấn luyện | `python train.py --seed 42` |
| Chạy train và test cho danh sách seed trong YAML | `python train.py experiment` |
| Tiếp tục một experiment cùng cấu hình | `python train.py experiment --resume "<run>"` |
| Chạy một seed và xuất báo cáo kiểu cũ | `python train.py smoke --out result.json` |
| Đo geometry trên validation | `python test.py diagnostics --checkpoint "<checkpoint.pt>"` |

## Dữ liệu và luồng tensor

Profile hiện tại dùng 1.000 instance train, 200 validation và 200 hàng đầu của tensor test có shape `[1000,100,2]`. Tọa độ test luôn được đọc từ `data/tsp100_test_seed1235.pt`. Seed của test điều khiển các phép 2-opt trên tour xuất phát. Train/validation lưu cả tọa độ, ID, metadata và tour. Các phương pháp so sánh dùng chung tour đầu và thứ tự instance.

Trong vòng train, `context, z, directions, dz = model(coords, tours, moves)` nhận tọa độ `[B,n,2]`, tour `[B,n]` và cặp vị trí `[B,M,2]`. `InstanceEncoder.forward` trả tọa độ tâm hóa và context `[B,2h]`. `TourEncoder.forward` trả latent `[B,d]`, hướng đơn vị và dịch chuyển thô, cả hai có shape `[B,M,d]`. `model.metric(context, z)` trả precision `[B,d,d]`. `model.decoder(delta, directions)` nhận perturbation `[B,Q,d]` và trả logits `[B,Q,M]`.

## Công thức và shape

`B` là số instance trong batch, `n` số thành phố, `h` chiều embedding node, `d` chiều latent, `M` số move trong pool, `P` số probe huấn luyện và `K` số proposal ở một bước search.

| Thành phần | Shape và phép tính |
|---|---|
| Context | Tâm hóa tọa độ `[B,n,2]`, chạy node MLP, ghép mean và max theo trục node thành `[B,2h]`. |
| Chart | Mỗi cạnh vô hướng có embedding `e_uv [d]`. Tour có `z = Σ e_uv / √n [B,d]`. Với hai cạnh bị cắt, `Δz = (e_ac + e_bd − e_ab − e_cd)/√n [B,M,d]`. Chuẩn hóa theo trục cuối thành hướng `v`. |
| Decoder | `logit[b,q,a] = v[b,a]ᵀ W δ[b,q] / T`. Output có shape `[B,Q,M]`, với Q lần lượt bằng M, P hoặc K. Chỉ số lấy mẫu chọn một phép đảo đoạn hợp lệ trong pool. |
| Stage A | 50 epoch tối thiểu hóa cross-entropy tái tạo chỉ số move từ hướng cộng nhiễu. Hai encoder và W nhận gradient. |
| Stage B | 50 epoch đóng băng chart/decoder. Tính utility từ delta chi phí 2-opt chính xác. Với mỗi probe, lấy kỳ vọng utility qua decoder rồi chuẩn hóa trọng số theo trục P. Target `S = (1−α) Σ w_j δ_j δ_jᵀ + α σ₀² I` là moment bậc hai quanh 0. |
| Metric | `G = diag(g) + U Uᵀ [B,d,d]`. Diagonal có cận và U có cận Frobenius. Chỉ metric MLP nhận gradient từ `mean(tr(GS)/σ₀² − logdet G)/(2d)`. Log có KL đầy đủ theo chiều latent để so sánh trên validation. |
| Search | Ở mỗi bước, sinh K proposal quanh cùng tour cũ và đánh giá toàn bộ K tour. Giữ tour rẻ nhất nếu vượt ngưỡng cải thiện. Ngân sách smoke là 100 × 8 = 800 lần tính chi phí, cộng riêng 1 lần cho tour đầu. |
| Adaptation | Mỗi instance có bản sao `W [d,d]`. SGD tối thiểu hóa trung bình `(C_k − baseline_k) log p(a_k)` trên K mẫu, baseline lấy trung bình K−1 chi phí còn lại. Tổng các loss theo batch cho learning rate tương đương cập nhật riêng từng instance. |

### Các đối chứng

`random_2opt` lấy mẫu đều trực tiếp từ pool. `isotropic` dùng I. Với `Σ = G⁻¹` và `s = tr(Σ)/d`, `scale_matched_isotropic` dùng sI, `shape_only` dùng Σ/s và `elastic` dùng Σ. `global_metric` lấy trung bình covariance trên tất cả anchor ban đầu của train. `shuffled_instance_metric` dùng covariance tại anchor ban đầu của một instance khác, theo hoán vị vòng từ một thứ tự ngẫu nhiên cố định trên toàn split. `isotropic_adapt` và `elastic_adapt` có cập nhật W riêng. `validation_tuned_isotropic` dùng sigma có mean cost thấp nhất trên validation, ưu tiên giá trị đứng trước trong grid khi hòa.

Mỗi phương pháp khởi động lại các RNG riêng cho pool, Gaussian và uniform categorical theo cùng master seed và ID đầu batch. Vì vậy cần giữ nguyên thứ tự dữ liệu và batch size khi tái lập trajectory. Mỗi mẫu categorical dùng inverse CDF với cùng uniform giữa các phương pháp. Chi phí của các move chưa được lấy mẫu chỉ được dùng trong huấn luyện và chẩn đoán validation. Ngân sách test bao gồm proposal trùng. Thời gian search bao gồm tạo feature/pool, decoder và tính chi phí.

## Cấu hình

Giá trị mặc định nằm trong [profile smoke](configs/tsp100_smoke.yaml). Mọi đường dẫn dữ liệu và output trong profile được giải theo thư mục `boom`. `--config`, `--checkpoint`, `--out` và `--resume` nhận đường dẫn theo thư mục gọi lệnh. Có thể lặp lại `--set key=value`, ví dụ `--set search.sigma=0.5`. Config đã resolve và các chiều dẫn xuất được ghi vào từng run.

| Nhóm | Nội dung |
|---|---|
| experiment, logging | Seed độc lập cho dữ liệu/model/search/bootstrap, dtype, thiết bị, CPU threads, đường dẫn output, múi giờ, log và tqdm. Khi redirect stderr, chỉ giữ thanh tiến độ ngoài. |
| data | Nguồn từng split, cỡ split, phân phối tọa độ, nearest neighbor, các mức corruption, kích thước và lịch làm mới pool. |
| model, numerics | Kích thước các MLP, rank, nhiệt độ decoder, cận metric, tolerance và retry Cholesky. |
| train | Epoch và learning rate riêng cho chart/geometry, đại lượng điều khiển probe, utility, shrinkage và lịch validation. |
| search | Ngân sách, batch, danh sách method, sigma, grid và SGD theo từng instance. |
| evaluation | Số anchor chẩn đoán, mốc ngân sách, bootstrap, confidence level, lưu CSV, kiểm tra feasibility, baseline validation và reference tùy chọn. |

Reference tùy chọn là JSON gồm `provenance` mô tả nguồn nghiệm tối ưu đã chứng nhận, `fingerprints` và `optimal_tours` cùng thứ tự với tập test. Chương trình kiểm tra fingerprint, permutation và tính lại chi phí tour tham chiếu. Việc chứng nhận tối ưu thuộc nguồn reference.

## Artifact và cách đọc kết quả

Mỗi run có thư mục riêng trong `outputs/<experiment>/<run_id>/`.

| Tệp | Nội dung |
|---|---|
| resolved_config.yaml, environment.json, log.txt | Cấu hình thực tế, môi trường và các mốc chạy với timestamp, file, dòng nguồn. |
| training_history.csv | Mỗi hàng là một epoch, có stage, loss train/val, metric tương ứng, thời gian. |
| checkpoints/chart.pt, checkpoints/final.pt | Trọng số, optimizer, seed/RNG, epoch, schema model và fingerprint train/validation. Checkpoint cuối có covariance train và kết quả chọn sigma trên validation khi bật. |
| global_covariance.pt | Covariance trung bình và ID anchor train đã dùng. |
| provenance.json, complete.json | Ánh xạ donor, ID/fingerprint test, hash checkpoint và thông tin để resume. |
| raw_results.json, per_instance_results.csv | Khóa `(model_seed, search_seed, instance_id, method)`, tour cuối, toàn bộ trace, chi phí, số move nhận, số proposal và thống kê adaptation. Trường danh sách trong CSV dùng JSON. |
| search_curves.csv | Chi phí incumbent tại budget 0 và sau mỗi bước K proposal. Giá trị tại budget lẻ nằm trong `requested_trace` của raw records. |
| summary.csv, summary.json | Phân phối final cost và cải thiện, win/tie/loss và CI ghép cặp. JSON có thêm so sánh với global/shuffled/scale-matched và hai decoder thích nghi. |
| geometry_diagnostics.json, geometry_samples.pt | Theo validation anchor, lưu spectrum, volume, sensitivity, biến thiên precision, shape covariance, giữa instance và trong cùng instance. Correlation không xác định là JSON null. |
| plots/ | Learning curves, cost theo budget, chênh lệch ghép cặp với CI và biến thiên hình học, vẽ lại từ số liệu đã lưu. |

`batch_decoder_calls`, `init_batch_seconds` và `search_batch_seconds` dùng chung cho các instance trong một batch. Chỉ cộng một lần cho mỗi khóa batch. Init bao gồm chi phí tour đầu và cache feature cạnh. Trong thời gian search, `model_batch_seconds` đo riêng việc tạo proposal bằng model, decoder và bước SGD khi có adaptation. Giá trị này dùng chung cho cả batch. `unique_within_steps` là tổng số action khác nhau trong từng bước. Ngoài vùng đo search, audit tính lại chi phí tour cuối. Bộ đếm riêng nằm trong provenance. Chẩn đoán geometry có ngân sách tính delta riêng.

Chênh lệch ghép cặp là `(C_ref − C_method)/C_ref`, giá trị dương có lợi cho method. Bootstrap lấy lại mẫu theo **ID instance**, giữ các seed và method của cùng ID đi cùng nhau. Profile hiện tại dùng seed model 42 và 200 instance test. Search chỉ đi xuống bằng 2-opt nên có thể dừng ở cực tiểu cục bộ. Gaussian trung bình 0 chỉ fit moment bậc hai. Tín hiệu utility lẻ dưới phân phối tham chiếu đối xứng có thể bị triệt tiêu. Các đối chứng global và shuffled dùng để kiểm tra conditioning có thực sự thay đổi trajectory hay không.

## Kết quả lịch sử với cấu hình 3 seed

Lượt `20261210-003719-d370bd6e` dùng CPU và latent 128 chiều. Cả ba seed 7, 8 và 9 đều học 6 epoch chart rồi 10 epoch geometry. Mỗi phương pháp bắt đầu từ cùng 64 instance đầu trong `data/tsp100_test_seed1235.pt`, với chi phí ban đầu trung bình 13,87760. Mỗi cặp seed–instance có ngân sách 256 proposal. Tất cả tour được kiểm tra đều hợp lệ.

| Phương pháp | Chi phí cuối trung bình ↓ | Chênh lệch ghép cặp so với isotropic ↑ |
|---|---:|---:|
| random_2opt | 13,09990 | −2,727% |
| isotropic | 12,77781 | 0,000% |
| scale_matched_isotropic | 12,77781 | 0,000% |
| shape_only | 12,77864 | −0,051% |
| global_metric | 12,77998 | −0,060% |
| shuffled_instance_metric | 12,77998 | −0,060% |
| elastic | 12,77864 | −0,051% |
| isotropic_adapt | 12,78579 | −0,090% |
| elastic_adapt | 12,79200 | −0,157% |
| validation_tuned_isotropic | 12,73615 | +0,189% |

Elastic thắng 55, hòa 88 và thua 49 trong 192 cặp so với isotropic. Khoảng tin cậy bootstrap 95% cho chênh lệch trung bình là [−0,409%, +0,297%]. Trên validation, độ biến thiên tương đối của ma trận precision chỉ từ 0,000027 đến 0,000059 qua ba seed. Trên test, elastic và shuffled có cùng đường chi phí ở 191/192 cặp. Trong lượt này, việc dùng metric của đúng instance ít thay đổi kết quả tìm kiếm.

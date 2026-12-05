# ELASTIC-CO Lite — CPU smoke test: controlled learned latent geometry

**Implementation specification cho Codex** | Phạm vi: Euclidean TSP, CPU, proof of concept.  
**Trạng thái:** kế hoạch sửa codebase hiện có, chưa phải mô tả code đã chạy hay kết quả thực nghiệm.  
**Nguồn gốc:** kế thừa `plan(2).md` (ELASTIC-CO Lite TSP100). Không tạo framework hoặc repository mới.

## 0. Chỉ thị bắt buộc cho Codex

Đọc toàn bộ tài liệu này trước khi sửa code. Mục tiêu là thay đổi vừa đủ để kiểm chứng learned geometry, không phải tái kiến trúc toàn bộ solver.

1. Inspect repository thực tế: `git status`, cây thư mục, `configs/smoke_tsp100.yaml`, `artifacts.read_config`, `models/model.py`, các encoder/decoder/metric, normalizer, `training.py`, `train.py`, `data/`, `search/evolution_strategy.py`, `evaluation/`, `evaluate.py`. Đọc các call sites và CLI help. Tên module con và schema config trong tài liệu mới là contract đề xuất, không khẳng định đã tồn tại.
2. Trước khi edit, lập bảng mapping ngắn: requirement → file/symbol hiện có → thay đổi tối thiểu. Nếu code thực tế khác mô tả cũ, thích nghi interface hiện có nhưng giữ invariant khoa học bên dưới. Không tự ý đổi research question để phù hợp code.
3. Giữ config TSP100 và các hành vi legacy. Thêm một config/profile smoke mới. Tận dụng các experiment, search modes, artifacts, resume, manifest, normalizer, sparse scorer và budget ledger có sẵn. Chỉ refactor cục bộ nếu cần cho shared path. Không tạo solver thứ hai.
4. Không ghi đè user changes, không xóa dữ liệu/checkpoint cũ, không thay đổi config khi resume; không tự tải dataset, model pretrained, dependency nặng hoặc chuyển sang GPU. Không cần CMA-ES, RL, diffusion, geodesic optimization, learned drift, SOTA benchmark, dashboard hoặc service mới.
5. Không hardcode tensor dimensions theo ví dụ. Mọi layer lấy kích thước từ resolved config. Tên biến, shape và dtype phải được ghi ở các interface mới; assert shape/invariant ở boundary hoặc test, tránh kiểm tra tốn kém trong hot loop production.
6. Code các thay đổi, bổ sung tests, chạy kiểm tra nhỏ và pilot nếu ngân sách cho phép. Không chỉ viết pseudocode. Không tạo số liệu giả hoặc đánh dấu việc chưa chạy là PASS. Báo lỗi thực tế và artifacts/status nếu bị giới hạn thời gian.
7. Ưu tiên correctness → experimental control → CPU runtime. Không tối ưu hoặc thay operator chỉ vì một mode thua. Mọi điều chỉnh protocol sau khi xem validation phải được log và khóa trước test.

## 1. Research question, hypothesis và phạm vi claim

**RQ:** Given the same latent representation, decoder, inference algorithm, and search budget, does an objective-aware learned local geometry improve latent-space search efficiency over isotropic geometry?

Với instance `x`, incumbent tour `y`, latent chuẩn hóa `z`, dùng cùng một Gaussian (1+λ)-ES và cùng decoder/repair. Hai main arms chỉ khác covariance shape:

$$\delta_{iso}=\sigma\epsilon,\quad\epsilon\sim\mathcal N(0,I_d)$$
$$\delta_{learned}=\sigma L_\phi(x,z)\epsilon,\quad L_\phi L_\phi^\top=A_\phi,\quad\operatorname{tr}(A_\phi)=d.$$

$$z'=z+\delta.$$

Do đó cả hai có $\mathbb E\|\delta\|_2^2=d\sigma^2$. Trace matching kiểm soát expected squared radius, không kiểm soát toàn bộ phân bố norm. Không gọi đây là kiểm chứng riêng orientation nếu chưa có matched-norm/rotation control.

- H1 (mechanism): learned có expected positive relative improvement/proposal cao hơn iso ở cùng fixed anchor.
- H2 (search): learned đạt incumbent tốt hơn ở cùng candidate budget.
- H3 (inference cost): learned đạt incumbent tốt hơn ở cùng wall-clock budget hoặc đạt cùng target nhanh hơn, sau khi tính toàn bộ metric overhead.
- H4 (local conditioning, phụ): learned đúng context tốt hơn shuffled shape (nếu kiểm chứng được).

Không cần optimum/SOTA để kiểm chứng H1–H3; main quality là relative improvement từ initial tour chung. Không gọi đó là optimality gap. Không claim total lifecycle cost giảm: teacher generation và training là offline cost cần log riêng. Không claim Riemannian/geodesic optimization: covariance SPD định nghĩa local search metric $G=A^{-1}$ nhưng không tính geodesics. Kết quả âm hoặc inconclusive là kết quả hợp lệ.

## 2. Delta so với codebase cũ

| Component | Action trong smoke profile mới |
|---|---|
| TSP adapter, float64 objective, canonical tour | KEEP |
| InstanceEncoder, SolutionEncoder, Decoder, sparse repair, 2-opt | KEEP implementation; chỉ đổi kích thước qua config nếu cần |
| MetricNetwork | MODIFY nhỏ: dùng diagonal + low-rank, trace normalize, không học scale trong profile mới |
| Joint reconstruction + geometry loss | KEEP cho legacy; ADD two-stage frozen representation cho smoke |
| Offline pool generator | KEEP; bổ sung coverage/stats của anchor/neighbor nếu thiếu |
| Latent normalizer | KEEP công thức/interface nếu phù hợp; freeze và serialize sau stage 1; không cập nhật ở stage 2/inference |
| Latent cache | ADD nhỏ (file riêng hoặc helper hiện có) |
| Gaussian ES | KEEP một loop hiện có; geometry provider là điểm khác biệt duy nhất |
| Evaluation | REUSE `representation`, `oracle`, `direction`, `calibrate`, `benchmark` |
| `artifacts.read_config`, checkpoint, resume | EXTEND validation/metadata vừa đủ; không phá legacy |
| Tests | ADD tests nhỏ tập trung vào shape, loss, fairness và budget |

Không rename hàng loạt mode/file. Ví dụ `full_geometry` có thể tiếp tục là tên CLI cho main learned shape trong profile mới; ghi `semantic_mode=learned_shape` trong output. `trace_matched` có thể alias iso nếu learned trace luôn bằng d, nhưng không âm thầm đổi semantics legacy.

## 3. Smoke profile CPU và config

Thêm `configs/geometry_smoke.yaml` dựa trên bản sao hoặc cơ chế inherit đã được hỗ trợ của `smoke_tsp100.yaml`. Không đưa schema YAML tưởng tượng vào parser; map các giá trị dưới đây sang key thực tế, chỉ mở rộng `read_config` đối với fields mới thật sự cần thiết. Validate config trước khi chạy. Không tạo config override mà code bỏ qua.

| Field | Geometry smoke default | Ghi chú |
|---|---:|---|
| TSP size N | 50 | TSP100 legacy giữ nguyên |
| seed | 42 | debug/pilot một seed |
| device / neural dtype | CPU / float32 | objective float64 |
| torch threads / interop | 4 / 1 | set trước torch work, log thực tế |
| train / val / test instances | 256 / 32 / 64 | disjoint instance IDs và coordinates |
| anchors / max neighbors | 4 / 16 | tối đa 1024 train anchors, 16384 transitions |
| input_dim F | 3 | x, y, closeness |
| hidden_dim H | 32 | dùng architecture cũ |
| context_dim C | 64 | learned query pooling cũ |
| latent_dim d | 32 | normalized coordinate |
| attention layers / heads / FFN width | 1 / 4 / 64 | head dim H/heads = 8 |
| solution message layers / attr dim / edge dim | 1 / 2 / 1 | giữ semantics cũ |
| solution readout hidden R | 96 | giữ default cũ, không cần redesign |
| decoder FiLM hidden J / score dim S | 96 / 32 | đổi score dim qua config |
| metric hidden W / rank r | 64 / 4 | giữ depth MLP hiện có nếu có thể |
| metric learn_scale / trace_normalize | false / true | smoke only |
| metric covariance floor ε | 1e-4 | float32 hoặc dùng floor hiện có nếu tương đương; log |
| target shrinkage α | 0.1 | fixed mặc định |
| representation updates / batch / lr | 600 / 16 / 1e-3 | caps, không phải cam kết đủ hội tụ |
| geometry updates / batch / lr | 300 / 32 / 1e-3 | AdamW, grad clip 1.0 như cũ |
| offspring λ | 4 | one incumbent, best strict improvement |
| σ grid | [0.05, 0.1, 0.2, 0.4] | normalized units, tune val rồi lock |
| initial 2-opt max steps | 200 | reuse, có thể kết thúc sớm theo operator |
| cut size / post-2opt max steps | 6 / 2 | cùng mọi mode |
| strict improvement tolerance | 1e-10 | raw float64 objective |
| direction proposals per anchor | 32 | pilot 8–16 nếu cần profile |
| candidate checkpoints | 16, 32, 64, 128, 256 | primary 128 |
| wall-clock checkpoints (seconds) | 0.1, 0.25, 0.5, 1, 2 | primary 1 s |
| pilot validation instances | 16 | full validation 32 |
| confirmatory training seeds | 42, 43, 44 | chạy nếu resources cho phép; 1 seed chỉ exploratory |
| max hours | 4 | hard operational cap cho một run, bao gồm pool generation như cũ |

Không buộc chạy toàn bộ modes × budgets × seeds trong pilot. Bắt đầu N nhỏ/batch nhỏ chỉ trong test fixtures hoặc config debug riêng nếu cần; không đổi test protocol giữa chừng. Nếu có checkpoint cũ TSP100 tốt, có thể làm pilot tái sử dụng riêng nhưng không trộn nó với kết quả TSP50 two-stage. Config phải ghi rõ checkpoint source và training protocol.

## 4. Tensor contract và architecture

### 4.1 Ký hiệu và dtypes

`B`: số examples trong batch; `N`: node count; `K`: max neighbors; `P`: number of scored pairs; `λ`: offspring; `F,H,C,d,r,W,R,J,S`: như bảng config; `h`: attention heads; `Q`: learned-query slots hiện có (inspect để biết, không tự đặt); `A`: số anchors trong latent cache (khác với covariance `A_phi`). Bất kỳ batch nào cũng có thể là B=1 hoặc last partial batch. Các ví dụ shape số dưới đây dùng N=50, d=32, H=32, C=64, K=16.

| Tensor | Symbolic shape | Example B=16 | dtype / meaning |
|---|---|---|---|
| coords | `[B,N,2]` | `[16,50,2]` | float64 cho raw objective; neural cast khi cần |
| dist_raw | `[B,N,N]` | `[16,50,50]` | float64, không round |
| dist_model | `[B,N,N]` | `[16,50,50]` | float32, `sqrt(N)*dist_raw` |
| node_features | `[B,N,F]` | `[16,50,3]` | float32 `[x,y,closeness]` |
| tour | `[B,N]` | `[16,50]` | int64 permutation 0..N-1 |
| pred, succ | `[B,N]` each | `[16,50]` | int64 indexed by node ID |
| tour_adj | `[B,N,N]` | `[16,50,50]` | bool hoặc float32 target symmetric, zero diagonal |
| tour_attr | `[B,2]` hoặc node-aligned theo implementation | inspect | float32; không tự thay nghĩa 2 attrs cũ |
| node_embeddings `V` | `[B,N,H]` | `[16,50,32]` | float32 |
| instance_context `c` | `[B,C]` | `[16,64]` | float32 |
| raw_latent `z_raw` | `[B,d]` | `[16,32]` | float32, decoder input |
| normalized_latent `z` | `[B,d]` | `[16,32]` | float32, metric & search input |
| neighbor_tours | `[B,K,N]` | `[16,16,50]` | int64, padded entries masked |
| neighbor_valid | `[B,K]` | `[16,16]` | bool |
| anchor_cost / neighbor_cost | `[B]` / `[B,K]` | `[16]` / `[16,16]` | float64 |
| neighbor_z | `[B,K,d]` | `[16,16,32]` | float32 normalized |
| delta_z | `[B,K,d]` | `[16,16,32]` | float32 |
| rewards / weights | `[B,K]` | `[16,16]` | compute rewards float64, cast normalized weights to float32 |
| geo_valid | `[B]` | `[16]` | bool anchor has usable target |
| target_T / target_shape | `[B,d,d]` | `[16,32,32]` | float32, detached |
| metric input | `[B,C+d]` | `[16,96]` | float32 |
| diag_factor `a` | `[B,d]` | `[16,32]` | float32 positive |
| low_rank `U` | `[B,d,r]` | `[16,32,4]` | float32 |
| raw_cov `B_phi`, shape `A_phi`, Cholesky `L` | `[B,d,d]` each | `[16,32,32]` | float32 SPD |
| decoder dense logits | `[B,N,N]` | `[16,50,50]` | float32 symmetric off-diagonal |
| decoder pairs | `[B,P,2]` or existing packed pairs+batch IDs | `[16,P,2]` | int64, valid mask if padded |
| sparse logits | `[B,P]` or packed `[P_total]` | `[16,P]` | float32 |
| proposal noise `eps` | `[λ,d]` (single instance) | `[4,32]` | float32 |
| proposal normalized/raw latents | `[λ,d]` | `[4,32]` | float32 |
| candidate tours / costs | `[λ,N]` / `[λ]` | `[4,50]` / `[4]` | int64 / float64 |

Nếu actual code dùng packed representation hoặc flattened batch-neighbor axes, giữ implementation nhưng ghi rõ mapping; không buộc allocate dense padding nếu không cần. Tour attrs/edge attrs, pooling slots và nội bộ FiLM không đủ chi tiết trong tài liệu gốc: Codex phải inspect rồi ghi shape thật, không thay architecture chỉ để khớp một shape giả định. Boundary contracts `V,c,z_raw`, metric factors và scorer output là bắt buộc.

### 4.2 TSP adapter (KEEP)

$D_{ij}=\|p_i-p_j\|_2$, $f(y)=\sum_t D_{y_t,y_{(t+1)\bmod N}}$. `closeness=(N-1)/max(sum_j D_ij,1e-8)`; model distance scale như cũ. Tour không lặp node đầu ở cuối. Canonicalize theo rotation/reversal cho dedup, không dùng canonical ID làm objective. Predecessor/successor được index theo node, không nhầm thứ tự tour với node IDs. Mọi candidate phải feasible trước objective.

### 4.3 Instance Encoder I (KEEP)

Interface logic: `(node_features[B,N,F], dist_model[B,N,N]) -> (V[B,N,H], c[B,C])`.

- Existing input projection `Linear(F,H)` → `[B,N,H]`.
- Existing attention blocks: Q/K/V `[B,h,N,H/h]` (hoặc tương đương layout), attention logits `[B,h,N,N]`; distance bias theo head được học qua softplus như cũ. Output concatenate heads `[B,N,H]`, post-norm; FFN `H -> ffn_dim -> H`. Không đổi activation/norm/residual behavior.
- Existing learned query pooling: `Q` slots (inspect actual); nếu pooling intermediate `[B,Q,H]` thì flatten/project hoặc reducer hiện có tạo `[B,C]`. Không thêm query slots.
- Tính V,c một lần mỗi instance tại inference và reuse giữa offspring/generations; không encode instance lặp λ lần nếu cache được.

### 4.4 Solution Encoder E (KEEP)

Interface logic: `(V[B,N,H], tour[B,N], dist_model[B,N,N], existing_attrs) -> z_raw[B,d]`.

- Gather predecessor/successor embeddings `[B,N,H]` mỗi loại; edge scalar `[B,N,1]` mỗi loại. Existing relation messages phải aggregate hai hướng theo implementation hiện có; output node states `[B,N,H_e]` với `H_e` là message output width thật (thường H, verify).
- Mean and max pooling qua node axis → `[B,H_e]` mỗi loại; concat `[B,2H_e]` (cộng attrs nếu code cũ làm vậy), readout hidden R rồi output `[B,d]`. Không thiết kế lại message passing. Không thêm tour positional embedding mới.
- Với neighbors: encode valid tours theo chunk, reuse V,c; kết quả scatter về `[B,K,d]`. Không materialize `[B,K,N,N]` nếu có thể dùng index/gather. Không encode padded invalid tours.
- Test permutation tour canonicalization và nếu architecture cũ tuyên bố invariant reversal/rotation, test invariant đó; không tự claim nếu không có.

### 4.5 Latent normalizer — coordinate contract

`z = normalize(z_raw)`, `z_raw = denormalize(z)`; shape `[... ,d]` giữ nguyên. Reuse normalizer cũ, inspect công thức, buffers và reference scale. Nếu affine per-dimension, buffers `mu[d], scale[d]` (hoặc broadcast-equivalent); floor scale >0. Không thay standardization cũ nếu không cần. Nếu normalizer không có inverse đúng hoặc phụ thuộc batch/live running stats ở eval, sửa tối thiểu để có fixed deterministic forward/inverse.

- Stage 1: chỉ cập nhật stats từ training data. Sau khi chọn representation checkpoint, freeze stats; ưu tiên một deterministic pass trên training anchor+valid neighbor latents nếu cần để finalize stats; không dùng validation/test để fit.
- Stage 2, oracle, calibration, benchmark: dùng đúng cùng buffers và checkpoint fingerprint; không update bất kỳ stats nào. Không dùng reference scale/volume factor để nhân perturbation lần thứ hai trong smoke mode.
- Decoder luôn nhận raw latent; metric, targets, sampling luôn nhận normalized latent. Không normalize displacement riêng biệt bằng một transform khác. Test round-trip, no mutation và finite small-scale dimensions.

### 4.6 Decoder D (KEEP)

Interface: `score_dense(V,c,z_raw)->logits[B,N,N]`; `score_pairs(V,c,z_raw,pairs)->logits[B,P]` (hoặc packed equivalent).

- Condition `[c,z_raw]` concat `[B,C+d]`; FiLM hidden J, existing output gamma/beta shapes broadcast theo H (ví dụ `[B,H]` → `[B,1,H]`), giữ activation và formula cũ. Result `[B,N,H]`.
- Q/K projection `H -> S`, output `[B,N,S]`; existing symmetric scorer và learned distance bias không thay đổi. Training dense logits; inference sparse pairs. Không thay sparse repair thành global dense decoding.
- Dense và sparse scoring phải nhất quán tại cùng off-diagonal pairs (tolerance float32). Diagonal masked/excluded, không dùng diagonal trong BCE. Không tự hardcode scaling `1/sqrt(S)` nếu scorer cũ dùng convention khác.
- Reconstruction target là undirected tour edges, đúng N positive edges trên upper triangle cho N>=3. Decoder không trực tiếp sinh permutation; local repair chịu trách nhiệm feasibility.

### 4.7 MetricNetwork M (MODIFY nhẹ)

Input `concat(c,z)` `[B,C+d]` = `[B,96]`. Reuse existing MLP depth/activation. Nếu hiện tại có 2 hidden layers thì widths `[C+d,W,W]`; nếu chỉ 1 hidden layer thì giữ `[C+d,W]`, không thêm layer chỉ để khớp hình minh họa trước đó. Output heads từ hidden `[B,W]`:

- Diagonal head `Linear(W,d)` -> raw `[B,d]` -> positive factor `a` bằng existing bounded transform hoặc `softplus + floor`. Tái sử dụng limits/init hợp lý.
- Low-rank head `Linear(W,d*r)` -> `[B,d,r]`. Giữ init nhỏ **không exactly all-zero** nếu loss chỉ phụ thuộc `UUᵀ` (gradient tại U=0 bằng 0).
- Existing scalar volume head `[B,1]`: bỏ qua trong smoke; freeze/exclude optimizer hoặc không instantiate nếu backward compatibility cho phép. Không để scalar scale ảnh hưởng covariance, targets, sigma hoặc reference scale. Legacy vẫn giữ semantics.

$$B_\phi=\operatorname{diag}(a^2)+UU^\top+\epsilon I_d$$
$$A_\phi=d B_\phi/\operatorname{tr}(B_\phi).$$

Contract `shape(c,z)->A_phi[B,d,d]`: symmetric, finite, SPD, trace d. Khi xây B dùng `diag_embed`, `U @ U.transpose(-1,-2)`; trace `[B,1,1]` để broadcast. Không lấy inverse trực tiếp. Existing factor API có thể return a,U,normalization thay vì dense; thêm adapter nhỏ cho training/testing. Dense 32×32 đủ rẻ để debug.

```python
# Contract minh họa; dùng tên/constructor thực tế từ repo.
# a [B,d], U [B,d,r], I [d,d]
B_cov = torch.diag_embed(a.square()) + U @ U.transpose(-1, -2) + eps * I
trace = B_cov.diagonal(dim1=-2, dim2=-1).sum(-1)  # [B]
A_phi = B_cov * (d / trace)[:, None, None]         # [B,d,d]
```

Nếu reuse factor sampling, sample independent `e_d[λ,d]`, `e_r[λ,r]`, `e_floor[λ,d]`, rồi normalize đúng trace. Tuy nhiên **main smoke ưu tiên cùng dense Cholesky + cùng eps[λ,d]** cho paired comparison, factorize một lần trên mỗi incumbent/covariance, không phải mỗi proposal. Không cố tối ưu cả hai sampling paths ngay. Cholesky failure là lỗi cần log/điều tra, không âm thầm fallback isotropic. Nếu thêm jitter, phải dùng cùng covariance thực tế để tính trace/loss/sample và report.

## 5. Data generation — giữ pool, kiểm soát supervision

Reuse `data/generate_pool.py`, `data/dataset.py`, existing teacher operators và manifest. Không xây online teacher trong solver. Train/val/test split ở instance level, độc lập với RNG search; test không được dùng để generate training targets hay calibrate.

Mỗi anchor có tối đa K unique valid neighbor tours; không cần luôn đủ K. Deduplicate canonical tours; loại anchor itself khỏi neighbor list. Nếu pool generator cũ đã lọc positive neighbors, giữ logic nhưng log candidate attempts/positive count nếu có; không ngụy tạo negatives. Nếu thiếu cải thiện, giữ anchor cho stage 1 nhưng geo target invalid. Không retry vô hạn cho đủ positives.

Anchor quality phải đại diện cho inference: log initial tour objective và 2-opt status; tối thiểu có anchors từ cùng kiểu khởi tạo/refinement như solver. Nếu generator cũ chỉ có random tours, bổ sung một nhóm anchors từ solver initialization (dùng operator/cap hiện có); nếu đã có đủ coverage thì không thêm. Không đổi teacher neighborhood wholesale. Tách thống kê theo anchor quality để phát hiện training-inference mismatch, đặc biệt nếu init 2-opt đã hội tụ và teacher chỉ dùng improving 2-opt.

Offline stats: number of unique anchors, attempts/valid/positive neighbors, positive reward distribution, geo-valid anchor fraction, duplicate rate, teacher operator counts (nếu có), generation runtime; lưu manifest/hash. Nếu gần như không có improving neighbors, dừng geometry experiment và report, không hạ quality của test initial tours để ép kết quả.

Stage 1 được phép train reconstruction trên anchors + valid neighbors từ train pool, cân bằng sampling để anchors không bị bỏ qua; dùng existing batching nếu phù hợp. Không sử dụng reward trong reconstruction. Validation reconstruction sử dụng val tours và không update weights/stats.

## 6. Training — two-stage, frozen representation

### 6.1 Stage 1: reconstruction only

Reuse `ElasticCO.forward(..., return_encoding=True)` và training loop hiện có. Trainable parameters: I, E, D. Metric không được optimizer update và không cần forward. Giữ balanced edge BCE hiện có, nhưng kiểm tra đúng normalization:

$$\mathcal L_{rec}=\tfrac12\operatorname{mean}_{i<j,Y_{ij}=1}\mathrm{softplus}(-\ell_{ij})+\tfrac12\operatorname{mean}_{i<j,Y_{ij}=0}\mathrm{softplus}(\ell_{ij}).$$

Có thể tính balanced BCE per-instance rồi mean batch, hoặc giữ aggregation cũ nếu tương đương khi N cố định. Không tính diagonal hoặc đếm một cạnh hai lần. Với N=50, mỗi tour có N positive edges và N(N-1)/2-N negative edges. Dùng stable BCE-with-logits. Không thay reconstruction bằng một objective mới.

- AdamW, batch size và update cap như config; log losses, grad norm, number of actual updates. Checkpoint selection chỉ dựa vào validation reconstruction (chọn metric trước khi train; tie-break theo val BCE). Không dùng test.
- Giữ existing max-epoch cap nếu cần nhưng báo actual stop reason. Time limit được chia sẻ giữa stages, không reset 4h cho mỗi stage trong cùng run.
- Sau stage 1, load representation checkpoint đã chọn; finalize normalizer stats nếu cần; set I/E/D `eval()`, `requires_grad_(False)`. Không chỉ gọi `eval()` mà quên freeze gradients. Kiểm tra optimizer parameter groups không chứa I/E/D.
- Save representation artifact (ví dụ `representation.pt`) với state dict I/E/D và normalizer, resolved config, pool fingerprint, selected update, seed. Không dùng checkpoint đã train joint để claim independent representation learning, trừ pilot riêng có label rõ.

### 6.2 Representation gate trước geometry training

Reuse experiment `representation`. Dùng val anchors có ít nhất 2 distinct tours trong cùng instance để tạo permutation shuffle không tự map về chính nó (derangement hoặc deterministic cyclic shift). Same V,c; chỉ thay raw latent:

1. correct latent;
2. within-instance shuffled latent;
3. zero **normalized** latent rồi denormalize (tức latent center); nếu legacy zero raw latent khác, log riêng và đặt tên rõ.

Đo balanced BCE, top-N undirected edge F1 (lấy đúng N logits lớn nhất ở upper triangle, deterministic tie-break, không gọi đó là valid tour), latent variance/effective rank, optional decoder perturbation sensitivity. Effective rank từ normalized latent covariance spectrum: `exp(-sum(p*log(p)))` với eigenvalue ratios; compute trên đủ samples, bỏ zero eigenvalues, report sample count. Không fit normalization trên val.

Correct latent phải có tín hiệu hữu ích so với shuffled: val mean F1(correct)-F1(shuffled)>0 và BCE(correct)<BCE(shuffled) là gate định hướng; dùng 0.02 absolute F1 margin như warning mức tín hiệu yếu, không phải threshold phổ quát. Report paired differences theo instance; nếu không có latent sensitivity hoặc tất cả latents collapse, mark `representation_failed`, không tiếp tục full benchmark như thể hợp lệ. Nếu muốn rerun representation, chỉ điều chỉnh dựa trên validation và ghi config mới.

### 6.3 Cache normalized latents và target shape

Stage 2 không re-encode neighbors mỗi epoch. Với I/E/D frozen và no_grad, duyệt train pool theo instance, reuse V,c, encode anchors và valid neighbors theo chunk. Cũng có thể cache val targets riêng cho checkpoint selection/oracle. Chỉ save tensors cần thiết.

Cache train shape:

| Name | Shape | dtype |
|---|---|---|
| context | `[A,C]` | float32 |
| z_anchor | `[A,d]` | float32 |
| target_shape | `[A,d,d]` | float32 |
| geo_valid | `[A]` | bool |
| instance_id, anchor_id | `[A]` each | int64 hoặc existing stable ID |
| positive_count, raw_trace, reward_sum | `[A]` each | count int64, stats float64/float32 |

Optional audit cache `delta_z[A,K,d]`, `reward[A,K]`, `neighbor_valid[A,K]` (không bắt buộc cho training). Không cache toàn bộ node embeddings/neural distances theo mỗi neighbor. A=1024, d=32: dense target cache khoảng 4 MiB float32, phù hợp CPU.

Cache manifest gồm representation checkpoint hash, normalizer hash, pool hash, split, target formula version, d, alpha, tolerance. Mismatch phải rebuild hoặc báo lỗi; không resume stage 2 với cache stale. Cache generated từ train split only cho gradient updates.

### 6.4 Target: reward-weighted second moment, not centered covariance

Với anchor `y` và neighbor `y_i`, compute raw relative reward bằng objective float64:

$$r_i=\begin{cases}(f(y)-f(y_i))/\max(f(y),10^{-12}) & \text{valid và } f(y)-f(y_i)>\text{tol}\\0 & \text{otherwise}\end{cases}$$

$$w_i=r_i/\sum_jr_j,\quad\Delta z_i=z_i-z,\quad T=\sum_i w_i\Delta z_i\Delta z_i^\top.$$

Không subtract mean của displacement. Đây là second moment quanh anchor, phù hợp zero-mean perturbation model; không học signed drift. `w_i` có shape `[B,K]`, `delta_z[B,K,d]`, output `T[B,d,d]`. Vì K=16 < d=32 và có thể chỉ vài improving neighbors, T thường rank-deficient. Regularize:

$$T^*=(1-\alpha)\frac{dT}{\operatorname{tr}(T)}+\alpha I_d,\qquad \alpha=0.1.$$

T* SPD, trace d. Anchor invalid nếu không có r_i>0, sum rewards không finite/dương, trace T không finite hoặc <=1e-8 (normalized squared units). Mask trước division, không tính KL invalid rows, không dùng `NaN*0`. Không biến invalid targets thành I rồi huấn luyện như positive supervision. Non-finite valid latents/costs là data error cần log/fail, không âm thầm bỏ hết.

```python
# Pseudocode shape contract; implement với torch dtype/device thực tế.
# delta [B,K,d], valid [B,K], costs float64, rewards [B,K]
improvement = anchor_cost[:, None] - neighbor_cost
rewards = torch.where(valid & (improvement > tol),
                      improvement / anchor_cost[:, None].clamp_min(1e-12),
                      0.0)
reward_sum = rewards.sum(-1)                       # [B]
# use safe denominator only for constructing tensors; invalid rows excluded
safe_sum = torch.where(reward_sum > 0, reward_sum, torch.ones_like(reward_sum))
w = (rewards / safe_sum[:, None]).to(delta.dtype)   # [B,K]
delta_safe = torch.where(valid[..., None], delta, 0.0)
T = torch.einsum('bk,bki,bkj->bij', w, delta_safe, delta_safe)
tr = T.diagonal(dim1=-2, dim2=-1).sum(-1)           # [B]
geo_valid = (reward_sum > 0) & torch.isfinite(tr) & (tr > 1e-8)
T = T[geo_valid]                                     # [B_valid,d,d]
T_star = (1-alpha) * T * (d/tr[geo_valid])[:, None, None] + alpha*I
```

Implementation phải validate finiteness của valid inputs riêng. Nếu B_valid=0, skip batch/no optimizer step; log. Stage 2 sampling chỉ lấy valid rows để tránh batches rỗng. Log number/fraction valid anchors theo split và quality stratum.

### 6.5 Stage 2: geometry-only objective

Train M only; no reconstruction loss in this stage. Inputs cached context `[B_g,C]`, normalized anchor `[B_g,d]`, target `[B_g,d,d]`, B_g=32 default. No encoder forward trong hot loop. `M.train()` nhưng I/E/D vẫn `eval()`; nếu parent `model.train()` recursively đổi mode, restore frozen modules ngay sau đó. Target `.detach()`.

**Smoke KL direction mới, explicit:**

$$\mathcal L_{geo}=\frac{1}{2d}\operatorname{mean}_b\left[\operatorname{tr}(A_\phi^{-1}T^*)-d+\log\det A_\phi-\log\det T^*\right].$$

Tức $D_{KL}(\mathcal N(0,T^*)\|\mathcal N(0,A_\phi))/d$. Legacy direction giữ nguyên. Không dùng `torch.inverse`; compute `L_pred=cholesky(A_phi)`, `X=cholesky_solve(T_star,L_pred)` `[B_g,d,d]`, trace X; logdet từ Cholesky diagonal. Target logdet có thể precompute. Tính KL float32, cho phép float64 trong numerical tests. Không clamp loss về 0 trong training để che numerical bugs.

```python
L = torch.linalg.cholesky(A_phi)                    # [B_g,d,d]
X = torch.cholesky_solve(T_star, L)                 # [B_g,d,d]
trace_term = X.diagonal(dim1=-2, dim2=-1).sum(-1)   # [B_g]
logdet_A = 2 * L.diagonal(dim1=-2, dim2=-1).log().sum(-1)
L_T = torch.linalg.cholesky(T_star)                 # cached if useful
logdet_T = 2 * L_T.diagonal(dim1=-2, dim2=-1).log().sum(-1)
loss = ((trace_term - d + logdet_A - logdet_T)/(2*d)).mean()
```

- AdamW on M trainable parameters only; same weight decay convention as config, lr=1e-3, clip norm 1.0, max 300 actual optimizer updates. Save checkpoint last and best val geometry KL (not test, no search benchmark cherry-picking).
- Log train/val KL; isotropic target-fit reference KL(T*||I)/d; target & predicted eigenvalue range, trace error, condition number, effective rank, U norm, grad norm. Compute eigen diagnostics on a small deterministic batch, not every optimizer step.
- Target fit better than I is useful diagnostic, but not evidence of search improvement. No requirement that geometry loss alone guarantees utility.
- After training, save full inference-compatible checkpoint containing unchanged representation and frozen normalizer plus learned M. Assert hashes or tensor equality for I/E/D/normalizer before/after geometry stage, including buffers. Record all train stages, stage update counts and checkpoint fingerprints.

### 6.6 Resume and operational constraints

Reuse existing `train.py` entry point. Prefer config-controlled `training.protocol` or existing equivalent with values legacy/joint and geometry_smoke/two_stage. Add only needed CLI flags (e.g. optional stage selector if separate runs are necessary) and implement + test them before documenting commands. Do not promise `--stage` already exists.

One run may orchestrate stage1 → validation gate → cache → optional oracle diagnostic → stage2. Maintain state `stage`, completed updates, global elapsed time, optimizer state, RNG state if existing resume supports it, pool/cache fingerprints. Existing resume config/manifest checks apply. Do not restart cap or train stage from scratch silently. If exact stage2 resume not feasible in small patch, explicitly support restarting stage2 as a **new run** with frozen representation checkpoint, not pretend exact resume. Document actual supported behavior. Time cap includes generation/cache/training for run; if separate eval runs, log their durations separately and respect explicit remaining operational budget if requested.

## 7. Inference — same Gaussian ES for all geometry modes

### 7.1 Geometry mode semantics

Keep existing mode registry in `search/evolution_strategy.py`. For smoke profile:

| Semantic mode | Covariance shape | Usage |
|---|---|---|
| `isotropic` | I_d | main baseline, no M forward |
| `learned_shape` (map existing `full_geometry` if appropriate) | A_phi(c,z) | main proposed |
| `shuffled_shape` (map existing `shuffled_trace_matched` if appropriate) | A_phi from other anchor/instance, trace d | mechanism control, fixed-anchor eval only required |
| `oracle_shape` | T* from independent teacher neighbors at evaluated anchor | fixed-anchor diagnostic only |
| `trace_matched` | I_d in this profile | redundant, optional alias, test equivalence |
| `diagonal` / `global_trace_matched` / `no_noise` / `ils_double_bridge` | keep legacy semantics | optional, not needed for smoke pass |

Shuffled donor assignment: deterministic derangement across eligible anchors (prefer different instances, use same val split; never use donor from same anchor); shape pool precomputed once without using proposal outcomes; log donor ID. If n<2, mark mode unavailable. Shuffled is diagnostic, not a speed baseline because precomputation differs. Oracle uses val-only teacher info and never offers teacher tours directly to solver; invalid oracle target must be reported and excluded from matched oracle comparison; main learned vs iso evaluated on **all** eligible anchors, including those without positive teacher neighbors. Do not filter main test by oracle success.

Common provider returns `[d,d]` covariance or `[d,d]` lower factor for one incumbent; all modes must feed the same sampling/decoding/repair path. If provider API is batched `[1,d,d]`, squeeze only explicit batch axis. Iso may return cached identity factor (no dummy metric network or unnecessary Cholesky). For learned, compute M and Cholesky once per incumbent; if incumbent unchanged and context fixed, reuse latent/factor. Invalidate cache when incumbent changes. Cache behavior deterministic and equivalent for all modes where applicable.

### 7.2 Proposal construction and shared loop

Use **one implementation** of Gaussian ES. Keep current local repair and cut selection policy; verify exact acceptance strategy from old solver. Smoke contract: per generation evaluate up to λ=4 offspring around same incumbent and accept best strict improvement once at generation end. Do not update anchor within a generation. Tie-break consistently by candidate order or existing deterministic canonical rule.

```python
# Logical pseudocode for a SINGLE instance; adapt existing code, no new solver.
# V [1,N,H], c [1,C], y [N] int64, incumbent_cost float64
# normalized z [d], factor L [d,d], eps [q,d]
ledger.start_before_setup()
V, c = encode_instance_once(x)
y, incumbent_cost = initialize_existing_policy(x, init_rng)
ledger.record_initial(y, incumbent_cost)
while ledger.can_start_proposal():
    # reuse cache if same incumbent, else encode and compute factor
    z, L = get_cached_latent_and_factor(y, V, c, geometry_provider)
    q = min(lambda_, remaining_candidate_budget_if_applicable)
    eps = draw_shared_standard_normals(search_rng, shape=(q, d))
    z_prop = z[None, :] + sigma * (eps @ L.T)       # [q,d]
    raw_prop = denormalize(z_prop)                 # [q,d]
    completed = []
    for k in range(q):
        if not ledger.can_start_proposal():
            break
        ledger.mark_started()
        # same anchor and policy; cut RNG independent of Gaussian RNG
        candidate = existing_sparse_local_repair(
            x, y, V, c, raw_prop[k], cut_rng_for_slot(k))
        candidate = existing_bounded_2opt(candidate, max_steps=post_cap)
        assert_or_validate_feasible(candidate)
        value = objective_raw_float64(candidate)
        # counts duplicate/no-op too; record stage times and completion time
        ledger.mark_finished(candidate, value)
        if ledger.completed_within_budget():
            completed.append((candidate, value))
    y, incumbent_cost = strict_best_accept(y, incumbent_cost, completed, tol)
    ledger.record_generation_acceptance(y, incumbent_cost)
return best_admissible_solution, ledger
```

Pseudocode shows semantic contract; existing function signatures, scoring implementation and batching are source of truth. Do not duplicate `score_pairs`, repair, 2-opt or objective implementation. If batching proposals for sparse scoring, count generated vs started vs completed, include batch cost in ledger; no computational work beyond budget hidden by batching. Avoid dense scoring at inference.

Randomness: use deterministic separate RNG streams for init, Gaussian noise and repair/cut decisions. Prefer per-instance, per-search-seed, per-generation/slot keyed random draws (stable arithmetic or cryptographic hash, not Python salted hash); mode name must not enter paired RNG key. With same fixed anchor and eps, same cut RNG keys; if cuts depend on logits/current tour, resulting masks may differ — document that as downstream effect, don't change repair behavior. If cut choice purely random, use exactly same masks in direction experiment. No test-time training, no step-size adaptation, no CMA covariance adaptation, no learned drift.

Dedup: every started proposal counts, even identical tour, rejected or no improvement. Canonicalization for statistics. If existing dedup skips objective/refinement, apply same policy to all modes, log counts; for direction utility duplicate tour still contributes its known objective (incumbent if no-op), not dropped from denominator. No free resampling until unique/improving. Never silently substitute incumbent on invalid decode except if existing defined repair failure policy is applied equally and counted; report failure count, fix unexpected invalid tours.

### 7.3 Candidate vs time budget and observable best solution

Use one budget type per actual solve; no simultaneously stopping on unrelated cap (except safety/hard run limit, mark interrupted). Candidate budget counts started candidate attempts after initial solution (not every objective call inside 2-opt). Keep separate counters for proposals generated/started/finished, objective calls, delta evaluations (if available), unique tours, repair failures, 2-opt steps. **Do not call candidate budget exact objective-evaluation budget.** For objective cache hits, count proposal regardless and distinguish calls vs actual computations.

- Candidate run: setup/init counted in time, not candidate cap; q=min(λ,remaining). Exact cap unless failure/interruption. Record per-proposal best feasible observed so far, generation incumbent separately. Accept partial final generation's best completed improvement. Max budget trajectory yields candidate-prefix best-so-far (not necessarily identical to re-running solver with early stopping if protocol changes batching/acceptance; label accurately).
- Time run: `time.perf_counter()` monotonic timer starts BEFORE feature setup/initialization/model. Include feature setup, init, instance/solution encoding, M forward, factorization, noise, scorer, repair, 2-opt, objective, bookkeeping required by inference. Exclude offline training, test dataset loading outside solve, plotting/report serialization; log scope. If initial feasible solution becomes available only after a deadline, report no solution at that checkpoint or existing earlier feasible init if its actual completion timestamp is recorded. No free precomputed initial tour for end-to-end time comparison. Use same deterministic init seed/policy. Direction experiment may use precomputed anchor by design.
- Check deadline before starting expensive stages/proposals where existing API permits; non-interruptible operations may overrun. Log actual elapsed/overshoot, proposal completion timestamp, count all work done. Only tours whose feasibility and objective evaluation have completed by checkpoint time may appear in best-so-far curve or target success. If an already-completed candidate was awaiting batch acceptance at deadline, it can count as best observed solution if solver can return it; track separately from search incumbent. Do not count results of unfinished candidates or pretend hard real-time cutoff if not guaranteed.
- Record actual cumulative elapsed time per completed proposal, initial tour availability, best observed objective. For multi-budget curves one max-budget run per budget type is enough; read prefixes at specified checkpoints. Do not interpolate future outcomes backward in time. Unreached checkpoints from interrupted runs are missing, not zero.
- Time test: model weights loaded once before timing (same scope), no special offline M execution; no fake M cost on iso. Warm up both paths using unrelated validation instance(s) before timed runs, same threads, sequential execution, alternate/reverse mode order across pairs, no concurrent training. Disable expensive diagnostic I/O inside solver; log compact in-memory events then flush after timer. Report hardware, versions, thread settings and timing repetitions if available.

## 8. Evaluation protocol — reuse existing experiments

### 8.1 Run order and gates

1. tiny correctness tests + CPU profile;
2. stage 1 + representation validation;
3. oracle fixed-anchor validation diagnostic (can run before fitting M);
4. stage 2 + direction validation;
5. calibration on validation + locked config;
6. end-to-end validation pilot;
7. held-out test once protocol frozen; repeat confirmatory training seeds if resources allow.

Gates are engineering decisions, not guarantees of positive results. If representation fails, do not spend remaining budget on full benchmark. If oracle shows no signal, log and inspect neighbor alignment, decoder sensitivity, cut size and shared sigma on validation; oracle is not a mathematical upper bound, so failure does not prove impossible; a small learned direction pilot may still be informative. Any changes to target/operator/config create new run or logged validation revision. Do not condition held-out reporting on favorable test outcomes.

### 8.2 `representation`

As §6.2. Output per-instance metrics, aggregate and gate status. Include correct/shuffled/zero latent diagnostics and actual checkpoint hash. No inference repair required for edge F1; optionally measure no-noise repaired tour changes separately.

### 8.3 `oracle`

Fixed validation anchor, build `T_star` using teacher neighbor pool not reused as sampled candidates. Compare `oracle_shape` vs isotropic with trace d, same sigma grid and repair pipeline. Log target generation time separately; oracle not included as practical wall-clock baseline. Use same fixed-anchor evaluator as `direction`, not duplicate search. Report n_all, n_valid, paired utility on valid anchors, no-positive fraction. Start with 8–16 val instances, 2–4 anchors each and 8–32 proposals depending profile; full default direction protocol below.

### 8.4 `direction` (primary mechanism experiment)

Fixed incumbent, no acceptance/update/re-encode across proposals. Precompute its V,c,z and mode factor once. Each proposal uses same decoder, sparse repair, same 2-opt cap. Use `isotropic`, `learned_shape`, `shuffled_shape`, and oracle only where defined. Main comparison learned vs iso all eligible anchors. Full val: 32 instances × up to 4 anchors × 32 proposals = up to 4096 per mode; pilot subset 16 instances, can start 8 proposals for profiling. Use shared Gaussian eps per proposal index. Keep exact same anchor list, order, sigma, cut RNG keys across modes. Report actual counts and stratum (inference-like vs other anchors). Primary mechanism metric:

$$u_k=\max(0,(f(y)-f(y_k))/f(y))$$
$$U(y)=\frac1K\sum_{k=1}^K u_k,\quad P_{imp}(y)=\frac1K\sum_{k=1}^K\mathbb1[f(y)-f(y_k)>tol].$$

Here K in formula is number of sampled proposals, not training neighbor count; use `num_proposals` variable in code. Apply tolerance consistently (set u=0 for delta<=tol). Average anchors within each instance, then average paired instance values; do not pool all proposals as independent observations.

Additional diagnostics: best-of-λ utility (partition proposals into non-overlapping groups of 4), duplicate/no-op rate, invalid rate, mean undirected edge symmetric difference or changed-edge count (document convention), normalized perturbation norm mean/squared mean/quantiles, utility before and after 2-opt. If before-refinement objective is not already available, compute it only in direction diagnostic; do not burden benchmark with extra objective calls. Compare `learned - isotropic`, `learned - shuffled`, `oracle - iso` on valid paired subset. Record stage times if cheap, but fixed-anchor timing not main end-to-end claim.

**Optional if needed**: same-norm sampling on validation (`delta=sigma*sqrt(d)*v/||v||` for both modes, v=L eps) to distinguish radial distribution effect from directional effect; separate diagnostic, no Gaussian claim. Not required for first smoke; do not alter primary Gaussian protocol.

### 8.5 `calibrate` and validation lock

Tune only global σ; not per-instance, not per-mode in primary comparison. Candidate grid [0.05,0.1,0.2,0.4]. Use same val anchors/instances, same seeded noise and operator settings. Choose shared σ by best mean isotropic validation utility (tie → smaller σ) for conservative baseline; use chosen same σ for main learned and iso in both candidate/time protocols. Calibration can use fixed-anchor direction utility to keep CPU cost low. Record all grid results, not only winner. If calibration uses existing end-to-end protocol, predeclare exact metric/budget and use for all candidates; no moving target.

Optional sensitivity: compare each mode at own val-selected σ as separate labeled result, and/or show shared σ grid curves. Primary uses same σ. No selecting σ based on test. If all σ give no improvement, report degenerate calibration, investigate on val before test.

Lock via existing `--locked-config` mechanism; extend metadata only as needed: resolved config hash, representation+metric checkpoint IDs, normalized coordinate stats hash, sigma, initial/repair/2-opt settings, modes, candidate/time checkpoints, seed lists, split IDs/fingerprints, quality target rule, selection metric, protocol version. Reject test overrides that alter locked settings. Test coordinates must be held out; no oracle or shuffled donor selection using objective outcomes on test. If testing direction on held-out anchors, no teacher info needed for main pair; generate inference-like initial anchors using frozen init policy; record counts.

### 8.6 `benchmark` (primary end-to-end comparison)

Main arms only: isotropic and learned_shape. Pair same instance, init seed, search seed, frozen representation checkpoint, solver settings, budget type. 16 validation instances pilot, then 64 test instances; training seeds 42/43/44 if feasible (report actual). At least one search seed per training seed; if multiple, predeclare list, average within instance/seed properly. Do not change mode behavior based on which is ahead.

Run candidate cap=256 for curve, primary checkpoint=128. Run independent time cap=2s for curve, primary checkpoint=1s. If CPU resources only allow max 128/1s in pilot, mark truncated config; confirmatory defaults remain locked before test. Report initial/final objective raw float64, relative improvement:

$$RI(t)=100\,(f(y_0)-f(y_{best}(t)))/f(y_0).$$

For time checkpoints before complete shared init, distinguish no-solution/availability rate. RI calculated only against common final initialization when available; avoid dropping slow instances silently. Report paired comparison at each checkpoint along with availability counts, and conditional metrics if any missing. Primary inference evidence requires reasonably complete paired coverage; if setup consumes 1s, report insufficient primary time budget, not artificial success.

**Target-based cost**: predeclare target `f_target = f(y0)*(1-0.01)` (1% improvement from shared initial tour), not a claim of near-optimality. If validation indicates target unreachable, choose one alternative meaningful relative target before lock and explain why; do not retune on test. Record first admissible proposal count and completion time reaching target (0 if initial already qualifies by definition, otherwise actual). Non-reaching runs are right-censored at cap; report success rate, cost among successes (conditional, not unbiased unconditional), and capped cost `min(cost_to_target, budget)` with failure counted at cap. Do not average only successful pairs and claim lower cost. If target too easy/hard and both nearly all success/failure, report limited discriminatory power.

Use same time scope in cost comparisons. Offline teacher/training/cache times separate. Optional reference optimum/best-known later only if actually computed and provenance documented.

### 8.7 Statistics and interpretation

For fixed budget define per-instance paired difference `D_i=RI_learned_i-RI_iso_i` (percentage points), positive favors learned. For direction use `D_i=U_learned_i-U_iso_i` (fraction, convert explicitly if reporting percentage points). Report means, medians, win/tie/loss counts (tolerance declared), 95% paired bootstrap CI resampling **instances**, e.g. 2000 deterministic replicates. Aggregate repeated anchors/search seeds within instance first. With multiple independently trained seeds, report per-seed estimates and across-seed variability; if same test instances reused, do not treat seed×instance×proposal as independent. If pooling seeds, average per-instance across training seeds then bootstrap instances, explicitly conditional on trained models; no overclaim seed-level uncertainty with 3 seeds.

Primary endpoints fixed before test: H1 mean direction utility (held-out fixed anchors if run, otherwise explicitly val diagnostic), H2 mean paired RI at 128 proposals, H3 mean paired RI at 1s (plus target success/cost). Other curve points descriptive. Do not choose the most favorable budget after viewing test and present as primary. No requirement to pass an arbitrary 20% speedup. Suggested evidence levels:

| Observed result | Permitted conclusion |
|---|---|
| learned > iso in direction, consistent positive paired effect | geometry improves proposal utility in measured setup |
| positive primary candidate difference, uncertainty excludes 0 and stable seeds | evidence of sample-efficiency improvement |
| positive primary time difference with overhead, or credible target-cost gain without worse success | evidence of inference-time efficiency at tested budget |
| candidate wins, time loses/inconclusive | sample benefit only; no speed claim |
| learned > shuffled | evidence of useful conditioning relative to chosen shuffled control |
| oracle wins, learned loses | target has diagnostic potential; learned model insufficient |
| no reliable advantage / negative | report inconclusive/negative; hypothesis not supported at tested settings |

One seed + small pilot is exploratory even with positive effect. Do not fabricate CI or call a validation pilot final proof. Report effect size, uncertainty and limitations; no SOTA comparison required.

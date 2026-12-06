# ELASTIC-CO Lite — CPU smoke test: controlled learned latent geometry + signed drift

**Implementation specification cho Codex** | Phạm vi: Euclidean TSP, CPU, proof of concept.  
**Trạng thái:** kế hoạch sửa codebase hiện có, chưa phải mô tả code đã chạy hay kết quả thực nghiệm.  
**Nguồn gốc:** kế thừa `plan(2).md` (ELASTIC-CO Lite TSP100) và geometry-only smoke specification. Revision `directional-v1`: bổ sung objective-aware signed drift, energy-matched Gaussian proposal và factorial controls. Đây là specification tự chứa thay cho plan trước, không tạo framework hoặc repository mới.

## 0. Chỉ thị bắt buộc cho Codex

Đọc toàn bộ tài liệu này trước khi sửa code. Mục tiêu là kiểm chứng độc lập learned geometry và signed drift, không phải tái kiến trúc toàn bộ solver. Geometry-only vẫn là experiment độc lập và là prerequisite/reference cho extension; không được thay đổi kết luận RQ1 bằng cách chỉ báo cáo model kết hợp.

1. Inspect repository thực tế: `git status`, cây thư mục, `configs/smoke_tsp100.yaml`, `artifacts.read_config`, `models/model.py`, các encoder/decoder/metric, normalizer, `training.py`, `train.py`, `data/`, `search/evolution_strategy.py`, `evaluation/`, `evaluate.py`. Đọc các call sites và CLI help. Tên module con và schema config trong tài liệu mới là contract đề xuất, không khẳng định đã tồn tại.
2. Trước khi edit, lập bảng mapping ngắn: requirement → file/symbol hiện có → thay đổi tối thiểu. Nếu code thực tế khác mô tả cũ, thích nghi interface hiện có nhưng giữ invariant khoa học bên dưới. Không tự ý đổi research question để phù hợp code.
3. Giữ config TSP100 và các hành vi legacy. Giữ hoặc thêm `geometry_smoke.yaml` cho geometry-only; thêm `directional_geometry_smoke.yaml` kế thừa cùng representation/geometry protocol. Nếu profile geometry-only chưa tồn tại, implement nó như subset của shared code path; không giả định đã có checkpoint. Tận dụng các experiment, search modes, artifacts, resume, manifest, normalizer, sparse scorer và budget ledger có sẵn. Chỉ refactor cục bộ nếu cần cho shared path. Không tạo solver thứ hai.
4. Không ghi đè user changes, không xóa dữ liệu/checkpoint cũ, không thay đổi config khi resume; không tự tải dataset, model pretrained, dependency nặng hoặc chuyển sang GPU. Chỉ thêm learned drift trong directional extension; không cần CMA-ES, RL, diffusion, flow matching, mixture model, geodesic optimization, SOTA benchmark, dashboard hoặc service mới.
5. Không hardcode tensor dimensions theo ví dụ. Mọi layer lấy kích thước từ resolved config. Tên biến, shape và dtype phải được ghi ở các interface mới; assert shape/invariant ở boundary hoặc test, tránh kiểm tra tốn kém trong hot loop production.
6. Code các thay đổi, bổ sung tests, chạy kiểm tra nhỏ và pilot nếu ngân sách cho phép. Không chỉ viết pseudocode. Không tạo số liệu giả hoặc đánh dấu việc chưa chạy là PASS. Báo lỗi thực tế và artifacts/status nếu bị giới hạn thời gian.
7. Ưu tiên correctness → experimental control → CPU runtime. Không tối ưu hoặc thay operator chỉ vì một mode thua. Mọi điều chỉnh protocol sau khi xem validation phải được log và khóa trước test.

**Delivery contract:** implement theo các milestone và acceptance checks ở §9. Không chỉ trả về design/pseudocode. Trước khi chạy full experiment, prove bằng tests rằng bật drift không đổi legacy/geometry-only semantics. Nếu repository chưa có các components dự kiến, report mapping và implement phần tối thiểu; không claim đã inspect/chạy khi chưa thực hiện. Không hardcode thông số từ ví dụ. Không đánh đổi correctness để chạy hết trong time cap.

## 1. Research question, hypothesis và phạm vi claim

**RQ1 (giữ nguyên):** Given the same latent representation, decoder, inference algorithm, and search budget, does an objective-aware learned local geometry improve latent-space search efficiency over isotropic geometry?

**RQ2 (extension):** Can an objective-aware learned signed drift improve search efficiency beyond learned covariance shape, under matched expected squared perturbation radius and identical decoding/repair/search budgets?

Với instance `x`, incumbent tour `y`, normalized latent `z`, context `c`, dùng cùng một Gaussian (1+λ)-ES. Metric M học shape SPD $A_\phi(c,z)$, $L L^\top=A_\phi$, $\operatorname{tr}(A_\phi)=d$. Drift network P học $u_\psi(c,z)\in\mathbb R^d$, $\|u_\psi\|\le 1$. Hai networks độc lập, frozen representation dùng chung.

$$\mu=\sigma\sqrt d\,\beta u,\qquad s=\sqrt{1-\beta^2\|u\|^2},\qquad \delta=\mu+\sigma s L\epsilon,\quad\epsilon\sim\mathcal N(0,I_d),\quad z'=z+\delta.$$

Primary directional profile dùng $\beta=0.5$ cố định, $\sigma>0$ shared theo §8.5. No-drift modes dùng $u=0$ (không chạy P); isotropic modes dùng $L=I$ (không chạy M). Với mọi mode:

$$\mathbb E\|\delta\|^2=\|\mu\|^2+\sigma^2s^2\operatorname{tr}(A)=d\sigma^2.$$

Covariance thực tế của proposal là $\sigma^2s^2 A$, không phải $A$; $A$ chỉ là shape. Kiểm soát expected squared radius, **không** kiểm soát distribution norm, entropy hay realized radius từng sample. Drift có chủ đích thay một phần stochastic exploration bằng deterministic shift. Không gọi đây là pure orientation-only comparison. Reversal test giữ covariance và distribution của radius giống nhau theo luật xác suất, nhưng dùng cùng eps không đồng nghĩa từng cặp có norm giống nhau.

Bốn factorial arms (G = geometry, D = drift): `isotropic` (00), `learned_shape` (10), `learned_drift` (01), `learned_shape_drift` (11). RQ1 = 10 vs 00. RQ2 = 11 vs 10; 01 vs 00 và 11 vs 01 là contrasts bổ sung. Không thay geometry target bằng centered covariance hoặc retrain M khi thêm P. Kết hợp này là controlled proposal design, không phải exact Gaussian moment matching của teacher distribution.

- H1 (mechanism): 10 có expected positive relative improvement/proposal cao hơn 00 ở fixed anchor.
- H2 (search): 10 đạt incumbent tốt hơn 00 ở cùng candidate budget.
- H3 (inference cost): 10 tốt hơn 00 ở cùng wall-clock budget hoặc đạt cùng target nhanh hơn, sau khi tính toàn bộ overhead.
- H4 (local conditioning, phụ): 10 tốt hơn shuffled shape.
- H5 (signed direction): 11 tốt hơn reversed drift tại cùng fixed anchor, giữ nguyên A, beta, norm u, noise scale và paired randomness.
- H6 (drift utility): 01 tốt hơn 00 ở cùng fixed-anchor utility.
- H7 (incremental/complementary utility): 11 tốt hơn 10; chỉ claim complementary practical benefit nếu 11 cũng tốt hơn 01 trên endpoint tương ứng. Positive factorial interaction là claim riêng, không suy ra chỉ vì 11 thắng cả hai.
- H8 (inference cost of drift): 11 tốt hơn 10 ở wall-clock budget hoặc đạt cùng target nhanh hơn sau khi tính cả M và P overhead.

Không cần optimum/SOTA; main quality là relative improvement từ initial tour chung, không phải optimality gap. Không claim total lifecycle cost giảm; teacher generation và training là offline cost log riêng. Không claim Riemannian/geodesic optimization: covariance shape SPD có thể định nghĩa local search metric $G=A^{-1}$ nhưng không tính geodesics. Drift là hướng cải thiện trung bình theo **teacher sampling distribution**, không phải gradient thật, policy tối ưu hay calibrated confidence. Cả shape và drift có thể thất bại do representation, teacher coverage, repair hoặc generalization. Kết quả âm/inconclusive hợp lệ.

## 2. Delta so với codebase cũ

| Component | Action trong smoke profile mới |
|---|---|
| TSP adapter, float64 objective, canonical tour | KEEP |
| InstanceEncoder, SolutionEncoder, Decoder, sparse repair, 2-opt | KEEP implementation; chỉ đổi kích thước qua config nếu cần |
| MetricNetwork | MODIFY nhỏ: diagonal + low-rank, trace normalize, không học scale; dùng đúng cùng checkpoint cho 10 và 11 |
| DriftNetwork P | ADD độc lập: bounded vector, train từ normalized first moment; không chia sẻ trainable backbone với M |
| Joint reconstruction + geometry loss | KEEP cho legacy; ADD Stage 1 representation + Stage 2A geometry + Stage 2B drift (independent heads) |
| Offline pool generator | KEEP; bổ sung coverage/stats của anchor/neighbor nếu thiếu |
| Latent normalizer | KEEP công thức/interface nếu phù hợp; freeze và serialize sau stage 1; không cập nhật ở stage 2/inference |
| Latent cache | ADD nhỏ (file riêng hoặc helper hiện có) |
| Gaussian ES | KEEP một loop; proposal provider trả shape factor L và drift u, cùng energy-matched sampler |
| Evaluation | REUSE `representation`, `oracle`, `direction`, `calibrate`, `benchmark` |
| `artifacts.read_config`, checkpoint, resume | EXTEND validation/metadata vừa đủ; không phá legacy |
| Tests | ADD tests nhỏ tập trung vào shape, loss, fairness và budget |

Không rename hàng loạt mode/file. Ví dụ `full_geometry` có thể tiếp tục là tên CLI cho main learned shape trong profile mới; ghi `semantic_mode=learned_shape` trong output. `trace_matched` có thể alias iso nếu learned trace luôn bằng d, nhưng không âm thầm đổi semantics legacy.

## 3. Smoke profile CPU và config

Thêm hoặc giữ `configs/geometry_smoke.yaml` dựa trên bản sao hoặc cơ chế inherit đã được hỗ trợ của `smoke_tsp100.yaml`. Thêm `configs/directional_geometry_smoke.yaml` bằng cùng mechanism, giữ mọi thông số chung giống nhau. Geometry-only không instantiate/chạy drift nếu không cần; directional dùng checkpoint Stage 1/2A tương thích hoặc train đúng protocol đó một lần rồi reuse. Không đưa schema YAML tưởng tượng vào parser; map các giá trị dưới đây sang key thực tế, chỉ mở rộng `read_config` đối với fields mới thật sự cần thiết. Validate config trước khi chạy. Không tạo config override mà code bỏ qua.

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
| target shrinkage α | 0.1 | 90% trace-normalized empirical T + 10% I; fixed mặc định, require 0 < α ≤ 1 |
| representation updates / batch / lr | 600 / 16 / 1e-3 | caps, không phải cam kết đủ hội tụ |
| geometry updates / batch / lr | 300 / 32 / 1e-3 | Stage 2A, AdamW, grad clip 1.0 như cũ |
| drift enabled / hidden W_p | true / 64 | directional profile only; false in legacy + geometry-only |
| drift updates / batch / lr | 300 / 32 / 1e-3 | Stage 2B, AdamW, grad clip 1.0 |
| drift beta | 0.5 | shared fixed primary; require 0 ≤ beta < 1 |
| drift beta grid | [0, 0.25, 0.5, 0.75] | optional validation sensitivity only, not primary tuning |
| direction cosine norm threshold | 1e-6 | diagnostic only, not supervision mask |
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

Directional config fields là semantic contract, không phải tên key đã tồn tại: drift enabled, hidden_dim, max_updates, batch_size, lr, grad_clip, beta và diagnostic grid; target formula ID `normalized_reward_weighted_first_moment_v1`, sampler ID `energy_matched_gaussian_v1`. Parser phải reject unsupported/ignored fields, nonfinite values, beta ngoài [0,1), sigma ≤0, d/r không hợp lệ. Validate `drift` enabled + checkpoint presence trước chạy drift modes. Legacy configs không có các fields này vẫn chạy unchanged. Log resolved config và actual executed fields.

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
| weighted mean `m` / target_direction `u_star` | `[B,d]` each | `[16,32]` | float32, detached; valid rows only |
| drift prediction `u` | `[B,d]` | `[16,32]` | float32, finite, norm ≤1 |
| proposal mean `mu` / noise scale `s` | `[B,d]` / `[B]` | `[16,32]` / `[16]` | normalized units / dimensionless |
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


### 4.8 DriftNetwork P (ADD, independent)

Input `concat(c,z)` `[B,C+d]`, output `u[B,d]`. MLP `Linear(C+d,W_p) -> SiLU -> Linear(W_p,W_p) -> SiLU -> Linear(W_p,d)`; W_p configurable default 64. No shared trainable parameters with M or I/E/D. Use ordinary initialization in hidden layers, zero initialize final linear weight+bias so initial u=0 (gradient through final head nonzero for nonzero target; unlike U Uᵀ). No BatchNorm/dropout required. No learned beta, step-size/volume head, stochastic head or objective network.

```python
# Use actual repository naming and config, not literal widths.
h = torch.cat([c, z], dim=-1)            # [B,C+d]
v = self.net(h)                         # [B,d]
u = v / v.norm(dim=-1, keepdim=True).clamp_min(1.0)
```

Finite inputs/outputs required; projection to closed unit ball preserves magnitude below 1, not unit-vector normalization. Output norm encodes normalized teacher first moment magnitude, not calibrated probability. Zero vectors valid. With C=64,d=32,W_p=64 this architecture has 12,448 parameters; derive dimensions from config, do not hardcode parameter count. Initialize/seed P with independent deterministic RNG stream, so instantiating it cannot alter I/E/D/M initialization, data order or Stage 2A training RNG. Geometry-only mode bypasses P entirely; adding P to checkpoint must not invalidate legacy checkpoint loading by relaxing unrelated strict state checks. Explicit versioned migration or optional component loading; missing drift weights hard error for drift mode, not silent zero fallback.


## 5. Data generation — giữ pool, kiểm soát supervision

Reuse `data/generate_pool.py`, `data/dataset.py`, existing teacher operators và manifest. Không xây online teacher trong solver. Train/val/test split ở instance level, độc lập với RNG search; test không được dùng để generate training targets hay calibrate.

Mỗi anchor có tối đa K unique valid neighbor tours; không cần luôn đủ K. Deduplicate canonical tours; loại anchor itself khỏi neighbor list. Nếu pool generator cũ đã lọc positive neighbors, giữ logic nhưng log candidate attempts/positive count nếu có; không ngụy tạo negatives. Nếu thiếu cải thiện, giữ anchor cho stage 1 nhưng geo target invalid. Không retry vô hạn cho đủ positives.

Anchor quality phải đại diện cho inference: log initial tour objective và 2-opt status; tối thiểu có anchors từ cùng kiểu khởi tạo/refinement như solver. Nếu generator cũ chỉ có random tours, bổ sung một nhóm anchors từ solver initialization (dùng operator/cap hiện có); nếu đã có đủ coverage thì không thêm. Không đổi teacher neighborhood wholesale. Tách thống kê theo anchor quality để phát hiện training-inference mismatch, đặc biệt nếu init 2-opt đã hội tụ và teacher chỉ dùng improving 2-opt.

Offline stats: number of unique anchors, attempts/valid/positive neighbors, positive reward distribution, geo-valid anchor fraction, duplicate rate, teacher operator counts (nếu có), generation runtime; lưu manifest/hash. Nếu gần như không có improving neighbors, dừng geometry experiment và report, không hạ quality của test initial tours để ép kết quả.

Stage 1 được phép train reconstruction trên anchors + valid neighbors từ train pool, cân bằng sampling để anchors không bị bỏ qua; dùng existing batching nếu phù hợp. Không sử dụng reward trong reconstruction. Validation reconstruction sử dụng val tours và không update weights/stats.

## 6. Training — frozen representation, independent Stage 2A/2B

### 6.1 Stage 1: reconstruction only

Reuse `ElasticCO.forward(..., return_encoding=True)` và training loop hiện có. Trainable parameters: I, E, D. Metric và Drift không được optimizer update và không cần forward. Giữ balanced edge BCE hiện có, nhưng kiểm tra đúng normalization:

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

### 6.3 Cache normalized latents, target shape và target direction

Stage 2 không re-encode neighbors mỗi epoch. Với I/E/D frozen và no_grad, duyệt train pool theo instance, reuse V,c, encode anchors và valid neighbors theo chunk. Cũng có thể cache val targets riêng cho checkpoint selection/oracle. Chỉ save tensors cần thiết.

Cache train shape:

| Name | Shape | dtype |
|---|---|---|
| context | `[A,C]` | float32 |
| z_anchor | `[A,d]` | float32 |
| target_shape | `[A,d,d]` | float32 |
| target_direction | `[A,d]` | float32 |
| target_direction_norm | `[A]` | float32 |
| geo_valid | `[A]` | bool |
| instance_id, anchor_id | `[A]` each | int64 hoặc existing stable ID |
| positive_count, raw_trace, reward_sum | `[A]` each | count int64, stats float64/float32 |

Optional audit cache `delta_z[A,K,d]`, `reward[A,K]`, `neighbor_valid[A,K]` (không bắt buộc cho training). Không cache toàn bộ node embeddings/neural distances theo mỗi neighbor. A=1024, d=32: dense target cache khoảng 4 MiB float32, thêm direction + norm khoảng 132 KiB, phù hợp CPU. For invalid anchors use explicit mask and finite placeholder if dense storage requires it; never use placeholders as supervision. Preserve valid zero-direction targets.

Cache manifest gồm representation checkpoint hash, normalizer hash, pool hash, split, target formula versions for shape and direction, d, alpha, tolerance, trace threshold, dtype. Existing shape-only cache may be reused only if fingerprint matches and missing first moments are computed from matching frozen latents/pool; cannot recover signed first moment from shape alone. Mismatch phải rebuild hoặc báo lỗi; không resume stage 2 với cache stale. Cache generated từ train split only cho gradient updates.

### 6.4 Targets: reward-weighted uncentered second moment + normalized first moment

Với anchor `y` và neighbor `y_i`, compute raw relative reward bằng objective float64:

$$r_i=\begin{cases}(f(y)-f(y_i))/\max(f(y),10^{-12}) & \text{valid và } f(y)-f(y_i)>\text{tol}\\0 & \text{otherwise}\end{cases}$$

$$w_i=r_i/\sum_jr_j,\quad\Delta z_i=z_i-z,\quad T=\sum_i w_i\Delta z_i\Delta z_i^\top.$$

Không subtract mean của displacement. Đây là second moment quanh anchor, phù hợp geometry-only zero-mean perturbation model; không chứa signed drift. Giữ target này unchanged để isolate contribution của extension; không subtract mean và không đổi sang centered covariance trong primary factorial arms. `w_i` có shape `[B,K]`, `delta_z[B,K,d]`, output `T[B,d,d]`. Vì K=16 < d=32 và có thể chỉ vài improving neighbors, T thường rank-deficient. Regularize:

$$T^*=(1-\alpha)\frac{dT}{\operatorname{tr}(T)}+\alpha I_d,\qquad \alpha=0.1.$$

T* SPD, trace d. Anchor invalid nếu không có r_i>0, sum rewards không finite/dương, trace T không finite hoặc <=1e-8 (normalized squared units). Mask trước division, không tính KL invalid rows, không dùng `NaN*0`. Không biến invalid targets thành I hoặc zero direction rồi huấn luyện như positive supervision. Non-finite valid latents/costs là data error cần log/fail, không âm thầm bỏ hết.


**Signed first moment (new, same weights and same anchor):**

$$m=\sum_i w_i\Delta z_i,\qquad u^*=\frac{m}{\sqrt{\operatorname{tr}(T)}}.$$

Vì $\|m\|^2\le \sum_iw_i\|\Delta z_i\|^2=\operatorname{tr}(T)$, $0\le\|u^*\|\le1$. Normalize by **raw** trace T, not tr(T*)=d, not centered variance, not ||m||. This preserves sign and relative directional concentration; small norm may reflect conflicting directions, unequal lengths or dispersion, not necessarily absence of improvements. Do not force unit norm or filter valid targets with m=0. If no positive neighbors or raw trace invalid, both targets invalid. Positive reward with identical latent displacement is evidence of representation issues, not direction target. Shape and drift use same valid training anchors and target cache. On eligible inference anchors without teacher improvement, P still predicts from c,z alone; no oracle-validity gating at inference. Out-of-support generalization is a limitation, log coverage by anchor stratum.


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
geo_valid = (reward_sum > 0) & torch.isfinite(reward_sum) & torch.isfinite(tr) & (tr > 1e-8)
m = torch.einsum('bk,bki->bi', w, delta_safe)         # [B,d]
T = T[geo_valid]                                     # [B_valid,d,d]
tr_valid = tr[geo_valid]
T_star = (1-alpha) * T * (d/tr_valid)[:, None, None] + alpha*I
u_star = m[geo_valid] / tr_valid.sqrt()[:, None]      # [B_valid,d]
# Validate finite and norm <= 1 + float tolerance; optional projection
# ONLY for documented tiny roundoff after validation; reject larger violations.
```

Implementation phải validate finiteness của valid inputs riêng. Nếu B_valid=0, skip batch/no optimizer step; log. Stage 2 sampling chỉ lấy valid rows để tránh batches rỗng. Log number/fraction valid anchors theo split và quality stratum.

### 6.5 Stage 2A: geometry-only objective (UNCHANGED)

Train M only; P absent/frozen, no reconstruction loss in this stage. Inputs cached context `[B_g,C]`, normalized anchor `[B_g,d]`, target `[B_g,d,d]`, B_g=32 default. No encoder forward trong hot loop. `M.train()` nhưng I/E/D vẫn `eval()`; nếu parent `model.train()` recursively đổi mode, restore frozen modules ngay sau đó. Target `.detach()`.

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
- After training, save full inference-compatible geometry checkpoint containing unchanged representation and frozen normalizer plus learned M. Reuse this exact selected M in 10, 11 and reversal; do not train a separate M for combined model. Assert hashes or tensor equality for I/E/D/normalizer before/after geometry stage, including buffers. Record all train stages, stage update counts and checkpoint fingerprints.

### 6.6 Stage 2B: signed drift-only objective (directional extension)

Train P only on cached valid rows, I/E/D/normalizer and M frozen/eval (no M forward required). Geometry target is not used in P loss; representation and M checkpoint IDs fixed. Train with AdamW, same weight decay convention as config, batch 32, lr 1e-3, gradient clip 1.0, cap 300 actual optimizer updates. No cosine-only loss, no additional weighting by reward sum (weights already incorporated in target), no joint loss or fine-tuning in this profile.

$$\mathcal L_{dir}=\operatorname{mean}_b\|u_\psi(c_b,z_b)-u_b^*\|_2^2.$$

```python
# valid rows already selected, both [B_g,d]
u = drift(context, z_anchor)
loss_dir = (u - target_direction.detach()).square().sum(-1).mean()
```

Loss sums over latent dims and averages anchors; do not silently use elementwise mean dividing by d. Keep valid zero vectors, no direction norm threshold in training. If no valid rows/split, mark stage unavailable, not PASS; never select a checkpoint on test. Select best validation MSE, deterministic tie → earliest checkpoint; log zero-vector baseline mean squared target norm, train/val MSE, predicted/target norm quantiles, signed cosine for nonzero targets and predictions (threshold 1e-6, report eligible count), vector dot product and gradient norm. Also log per-instance/quality stratum MSE and effective teacher sample size `1/sum(w**2)` where available. Lower MSE than zero baseline is diagnostic, not proof of better search. If zero/collapsed predictions, report; do not force norm or adjust beta based on test.

Save last/best drift checkpoint with P weights, config, representation/normalizer/pool/cache/metric hashes, optimizer/RNG/stage metadata as supported. Assemble full directional inference checkpoint from selected unchanged Stage 1, exact selected Stage 2A and selected P. Verify I/E/D/normalizer/M tensor equality including buffers before and after Stage 2B; no mutable shared parameter storage or optimizer groups containing frozen parameters. Log actual stage runtimes and selected update. If Stage 2B fails or time cap stops, preserve valid geometry checkpoint and label missing directional result; never synthesize one.

### 6.7 Resume and operational constraints

Reuse existing `train.py` entry point. Prefer config-controlled `training.protocol` or existing equivalent with values legacy/joint and geometry_smoke/two_stage. Add only needed CLI flags (e.g. optional stage selector if separate runs are necessary) and implement + test them before documenting commands. Do not promise `--stage` already exists.

One run may orchestrate Stage 1 → validation gate → cache → small oracle diagnostic → Stage 2A → Stage 2B (if directional). Support reuse of selected compatible Stage 1/2A checkpoints from prior geometry-only run, record source/run IDs and fingerprints. Do not charge prior offline work as zero in lifecycle reporting; distinguish reused vs newly executed work. Maintain state `stage`, completed updates, global elapsed time, optimizer state, RNG state if existing resume supports it, pool/cache fingerprints. Existing resume config/manifest checks apply. Do not restart cap or train stage from scratch silently. If exact Stage 2A/2B resume not feasible in small patch, explicitly support restarting the relevant stage as a **new run** with compatible frozen checkpoints, not pretend exact resume. A continuation of same run preserves global elapsed cap; separate runs have separately declared caps. Test cannot resume with a modified lock. Document actual supported behavior. Time cap includes generation/cache/training for run; if separate eval runs, log their durations separately and respect explicit remaining operational budget if requested.

## 7. Inference — one Gaussian ES, energy-matched directional proposals

### 7.1 Proposal mode semantics

Keep existing mode registry in `search/evolution_strategy.py`; adapt names if necessary, report `semantic_mode`. Only new smoke profiles use semantics below. Legacy modes retain exact old behavior. Directional profile main factorial arms:

| Semantic mode | Shape A | Drift u | Usage |
|---|---|---|---|
| `isotropic` (00) | I | 0 | main baseline, no M/P forward |
| `learned_shape` (10; map `full_geometry` if appropriate) | A_phi(c,z) | 0 | original main arm, no P forward |
| `learned_drift` (01) | I | u_psi(c,z) | factorial arm, no M forward |
| `learned_shape_drift` (11) | A_phi(c,z) | u_psi(c,z) | combined factorial arm |
| `reversed_drift` | A_phi(c,z) | -u_psi(c,z) | signed-direction control, fixed-anchor |
| `shuffled_drift` | A_phi(c,z) | norm-matched donor direction | optional fixed-anchor conditioning control |
| `shuffled_shape` | donor A_phi | 0 | fixed-anchor geometry conditioning control |
| `oracle_shape` | T* | 0 | validation diagnostic only |
| `oracle_drift` | I | u* | validation diagnostic only |
| `oracle_shape_drift` | T* | u* | validation diagnostic only |
| `oracle_reversed_drift` | I | -u* | validation sign diagnostic only |
| `trace_matched` | I | 0 | optional alias in smoke, legacy unchanged |
| `diagonal` / `global_trace_matched` / `no_noise` / `ils_double_bridge` | legacy semantics | legacy semantics | optional, not needed for smoke |

All drift-enabled modes use shared fixed beta and same energy formula. All main modes use same sigma, same frozen representation, 10/11/reversed share exact M, 01/11/reversed share exact P. No noise rescaling depending on reward, teacher availability, incumbent quality or mode outcome. Geometry-only profile uses 00/10 and relevant original diagnostics. Disabled component must not incur artificial network overhead. Do not run P merely to multiply output by zero in geometry-only; beta=0 diagnostic must reduce exactly to no-drift semantics (including skip P forward). Missing checkpoint or invalid prediction must error/log rather than silently substitute zero.

Shuffled shape donor assignment: deterministic derangement across eligible fixed anchors (prefer different instances, same split; no outcome-based selection), precompute shape pool and log donor IDs. For optional shuffled drift, keep own norm ||u||, set `u_shuffled = ||u|| * donor_u / ||donor_u||`, with donor norm >1e-6; use deterministic distinct donor assignment without looking at outcomes, log availability. If own norm zero, use zero. If no valid nonzero donor or fewer than two eligible anchors, mark shuffled drift unavailable for that anchor, compare only matched subset and report counts. This preserves drift energy; naive donor-vector shuffling changes energy and is not the primary conditioning control. Shuffled modes diagnostic only, not wall-clock baselines. Oracle uses val-only independent teacher info, never inject teacher tours as candidate solutions. Invalid oracle targets excluded only from matched oracle contrasts; **all** eligible main anchors retained, including no-positive teacher anchors. No oracle mode in held-out benchmark.

Common provider returns `L[d,d]`, `u[d]` for one incumbent (batched API may return `[1,d,d]`, `[1,d]`; squeeze explicit batch dimension only). L lower Cholesky of trace-d A, iso cached identity; u zero for disabled drift. Compute needed M/P and Cholesky once per incumbent, cache along with z, invalidate only when incumbent changes. Reuse one provider/sample/repair path for all smoke modes. Cache correctness and timing scope must be identical where applicable. For direction reversal use same stored A/u, only change sign (do not retrain/recompute different network). Geometry-only and directional checkpoint identities must be audited at evaluator boundary before any main factorial run.

### 7.2 Proposal construction and shared loop

**Energy-matched sampler contract.** With `sigma>0`, `0<=beta<1`, finite `u` in unit ball, L as above:

$$\mu=\sigma\sqrt d\,\beta u,\quad e_{drift}=\beta^2\|u\|^2,\quad s=\sqrt{1-e_{drift}},\quad z'_k=z+\mu+\sigma s L\epsilon_k.$$

`u` is dimensionless; `mu`, perturbations and sigma are normalized latent units. Do not add an extra reference-scale factor. `s` is scalar per anchor (not per coordinate). Validate bound/finiteness in provider/tests. Float roundoff tolerance documented (e.g. 1e-6 for unit ball); do not silently clamp large invalid values. With beta<1 and valid unit ball, s strictly positive; if arithmetic yields materially negative radicand or nonfinite, fail. Use `clamp_min(0)` only after validation as roundoff guard. No norm resampling, no rejection of large proposals, no clipping in main Gaussian. Keep exact original sampling branch for u=0 or beta=0 if needed for bitwise legacy parity. For reverse, use negative u and same s; same paired eps, not negated eps.

```python
# z, u: [d]; L: [d,d]; eps: [q,d]; sigma,beta Python scalars
# Contract assumes prior provider validation. Legacy path not modified.
if not drift_active or beta == 0.0:
    z_prop = z[None, :] + sigma * (eps @ L.T)
else:
    drift_energy = beta**2 * u.square().sum()
    noise_scale = (1.0 - drift_energy).clamp_min(0.0).sqrt()
    mu = sigma * math.sqrt(z.shape[-1]) * beta * u
    z_prop = z[None, :] + mu[None, :] + sigma * noise_scale * (eps @ L.T)
```

Record predicted u norm, drift energy fraction, noise scale, realized perturbation norm statistics in fixed-anchor eval. In timed loop avoid new diagnostic I/O or per-proposal eigendecomposition; include actual P and sampler overhead. All benchmark comparisons use the same selected sigma and beta for applicable modes.

Use **one implementation** of Gaussian ES. Keep current local repair and cut selection policy; verify exact acceptance strategy from old solver. Smoke contract: per generation evaluate up to λ=4 offspring around same incumbent and accept best strict improvement once at generation end. Do not update anchor within a generation. Tie-break consistently by candidate order or existing deterministic canonical rule.

```python
# Logical pseudocode for a SINGLE instance; adapt existing code, no new solver.
# V [1,N,H], c [1,C], y [N] int64, incumbent_cost float64
# normalized z [d], factor L [d,d], drift u [d], eps [q,d]
ledger.start_before_setup()
V, c = encode_instance_once(x)
y, incumbent_cost = initialize_existing_policy(x, init_rng)
ledger.record_initial(y, incumbent_cost)
while ledger.can_start_proposal():
    # reuse cache if same incumbent, else encode and compute factor
    z, L, u = get_cached_latent_and_proposal(y, V, c, proposal_provider)
    q = min(lambda_, remaining_candidate_budget_if_applicable)
    eps = draw_shared_standard_normals(search_rng, shape=(q, d))
    z_prop = sample_proposals(z, L, u, eps, sigma, beta, drift_active)  # [q,d]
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

Randomness: use deterministic separate RNG streams for init, Gaussian noise and repair/cut decisions. Prefer per-instance, per-search-seed, per-generation/slot keyed random draws (stable arithmetic or cryptographic hash, not Python salted hash); mode name must not enter paired RNG key. With same fixed anchor and eps, same cut RNG keys; if cuts depend on logits/current tour, resulting masks may differ — document that as downstream effect, don't change repair behavior. If cut choice purely random, use exactly same masks in direction experiment. No test-time training, no step-size adaptation, no CMA covariance adaptation, no online drift adaptation. Learned drift is frozen and recomputed only when context/incumbent changes.

Dedup: every started proposal counts, even identical tour, rejected or no improvement. Canonicalization for statistics. If existing dedup skips objective/refinement, apply same policy to all modes, log counts; for direction utility duplicate tour still contributes its known objective (incumbent if no-op), not dropped from denominator. No free resampling until unique/improving. Never silently substitute incumbent on invalid decode except if existing defined repair failure policy is applied equally and counted; report failure count, fix unexpected invalid tours.

### 7.3 Candidate vs time budget and observable best solution

Use one budget type per actual solve; no simultaneously stopping on unrelated cap (except safety/hard run limit, mark interrupted). Candidate budget counts started candidate attempts after initial solution (not every objective call inside 2-opt). Keep separate counters for proposals generated/started/finished, objective calls, delta evaluations (if available), unique tours, repair failures, 2-opt steps. **Do not call candidate budget exact objective-evaluation budget.** For objective cache hits, count proposal regardless and distinguish calls vs actual computations.

- Candidate run: setup/init counted in time, not candidate cap; q=min(λ,remaining). Exact cap unless failure/interruption. Record per-proposal best feasible observed so far, generation incumbent separately. Accept partial final generation's best completed improvement. Max budget trajectory yields candidate-prefix best-so-far (not necessarily identical to re-running solver with early stopping if protocol changes batching/acceptance; label accurately).
- Time run: `time.perf_counter()` monotonic timer starts BEFORE feature setup/initialization/model. Include feature setup, init, instance/solution encoding, M/P forward when applicable, factorization, energy scaling/noise, scorer, repair, 2-opt, objective, bookkeeping required by inference. Exclude offline training, test dataset loading outside solve, plotting/report serialization; log scope. If initial feasible solution becomes available only after a deadline, report no solution at that checkpoint or existing earlier feasible init if its actual completion timestamp is recorded. No free precomputed initial tour for end-to-end time comparison. Use same deterministic init seed/policy. Direction experiment may use precomputed anchor by design.
- Check deadline before starting expensive stages/proposals where existing API permits; non-interruptible operations may overrun. Log actual elapsed/overshoot, proposal completion timestamp, count all work done. Only tours whose feasibility and objective evaluation have completed by checkpoint time may appear in best-so-far curve or target success. If an already-completed candidate was awaiting batch acceptance at deadline, it can count as best observed solution if solver can return it; track separately from search incumbent. Do not count results of unfinished candidates or pretend hard real-time cutoff if not guaranteed.
- Record actual cumulative elapsed time per completed proposal, initial tour availability, best observed objective. For multi-budget curves one max-budget run per budget type is enough; read prefixes at specified checkpoints. Do not interpolate future outcomes backward in time. Unreached checkpoints from interrupted runs are missing, not zero.
- Time test: model weights loaded once before timing (same scope), no special offline M/P execution; no fake M/P cost on iso. Warm up every evaluated path using unrelated validation instance(s) before timed runs, same threads, sequential execution, rotate mode order deterministically across instances (or alternate/reverse for two arms), no concurrent training. Disable expensive diagnostic I/O inside solver; log compact in-memory events then flush after timer. Report hardware, versions, thread settings and timing repetitions if available.

## 8. Evaluation protocol — reuse existing experiments

### 8.1 Run order and gates

1. Tiny correctness tests + CPU profile (see §9); inspect repo and verify shared path first.
2. Stage 1 + representation validation; freeze representation/normalizer.
3. Build target cache; small validation oracle shape/drift/reversal diagnostic **before fitting P** (ideally before fitting M as well). Use predeclared pilot sigma/beta per §8.3.
4. Stage 2A M, select val KL; Stage 2B P independently, select val MSE (directional profile only). Verify checkpoint identities.
5. Validation fixed-anchor factorial/reversal + shape conditioning diagnostics; calibrate sigma per §8.5; report main validation contrasts at selected sigma. Optional beta sensitivity separate.
6. End-to-end validation pilot; lock protocol, endpoints, mode list, checkpoint IDs and hyperparameters before test.
7. Held-out fixed-anchor signed test + end-to-end benchmark if resources allow; repeat confirmatory training seeds if resources allow.

Gates are engineering decisions, not guarantees of positive results. If representation fails, stop full benchmark. If oracle signal weak/negative, inspect neighbor alignment, decoder sensitivity, anchor coverage, cut size and sigma only on validation; oracle is not a mathematical upper bound. A small learned pilot remains allowed; do not quietly change protocol to force a win. Time allocation priority: correctness → representation → original RQ1 evidence → signed oracle/reversal/factorial pilot → full factorial candidate/time → extra seeds/diagnostics. Reserve time for artifacts/report. If resources insufficient, report completed subset and missing endpoints explicitly; do not present partial subset as full factorial. Decide whether to run held-out after validation and before viewing test outcomes. A negative validation gate can stop full run, but cannot justify suppressing already observed held-out results. Any changes to target/operator/config require new run or logged validation revision. Do not evaluate on test while selecting checkpoints or tuning.

### 8.2 `representation`

As §6.2. Output per-instance metrics, aggregate and gate status. Include correct/shuffled/zero latent diagnostics and actual checkpoint hash. No inference repair required for edge F1; optionally measure no-noise repaired tour changes separately.

### 8.3 `oracle` (pre-training feasibility diagnostic)

Fixed validation anchors, build T*,u* using independent teacher-neighbor pool (no teacher tours directly used as solver candidates, no selecting teacher neighbors by sampled proposal outcomes). Use same fixed-anchor evaluator and decoder/repair pipeline as §8.4. Compare on common oracle-valid subset:

- iso: L=I,u=0;
- oracle_shape: L=chol(T*),u=0;
- oracle_drift: L=I,u=u*;
- oracle_reversed_drift: L=I,u=-u*;
- oracle_shape_drift: L=chol(T*),u=u*.

Same beta=0.5, shared eps/cut keys, same sigma at each comparison; all energy-matched. Log raw target generation time separately, n_all, n_valid, no-positive/low-trace rates, target norm/teacher coverage and utility contrasts. First pilot: deterministic first 8 validation instances in a seeded fixed ordering, up to 2 anchors each, 8 proposals per mode, sigma grid [0.05,0.1,0.2,0.4] as CPU permits (declare actual subset and grid before run, default all four). Main full validation may use §8.4 settings. Use matched valid subset for all five oracle comparisons; also evaluate iso/learned main arms on all anchors when available. No oracle in practical wall-clock benchmark. Negative oracle vs iso or oracle drift vs reversed is a useful diagnostic, not impossibility proof. Do not directly choose test model from oracle outcomes. If low CPU budget, run small pilot and label as such.

### 8.4 `direction` (primary mechanism experiment)

Fixed incumbent, no acceptance/update/re-encode across proposals. Precompute its V,c,z and mode factor once. Each proposal uses same decoder, sparse repair, same 2-opt cap. Use four factorial arms `isotropic`, `learned_shape`, `learned_drift`, `learned_shape_drift`, plus `reversed_drift`; `shuffled_shape`, optional `shuffled_drift`, and oracle only as diagnostics where defined. Main factorial/reversal comparisons use all eligible anchors (no teacher-positive or predicted-norm filtering). Geometry-only profile uses original 00/10/shape controls. Full val: 32 instances × up to 4 anchors × 32 proposals = up to 4096 per mode; pilot subset 16 instances, can start 8 proposals for profiling. Use shared Gaussian eps per proposal index. Keep exact same anchor list, order, sigma, cut RNG keys across modes. Report actual counts and stratum (inference-like vs other anchors). Primary mechanism metric:

$$u_k=\max(0,(f(y)-f(y_k))/f(y))$$
$$U(y)=\frac1K\sum_{k=1}^K u_k,\quad P_{imp}(y)=\frac1K\sum_{k=1}^K\mathbb1[f(y)-f(y_k)>tol].$$

Here K in formula is number of sampled proposals, not training neighbor count; use `num_proposals` variable in code. Apply tolerance consistently (set u=0 for delta<=tol). Average anchors within each instance, then average paired instance values; do not pool all proposals as independent observations.

Additional diagnostics: best-of-λ utility (partition proposals into non-overlapping groups of 4), duplicate/no-op rate, invalid rate, mean undirected edge symmetric difference or changed-edge count (document convention), normalized perturbation norm mean/squared mean/quantiles, utility before and after 2-opt. If before-refinement objective is not already available, compute it only in direction diagnostic; do not burden benchmark with extra objective calls. Compare 10−00, 01−00, 11−10, 11−01, 10−shuffled_shape, 11−reversed_drift, and oracle contrasts where defined. Use all eligible anchors for main contrasts; only oracle/shuffled availability can restrict their respective diagnostic matched subsets. Record stage times if cheap, but fixed-anchor timing not main end-to-end claim.

**Signed-direction reversal (required to claim H5).** At same anchor use exact same L and u magnitude; compare:

$$\delta^+=\mu+\sigma s L\epsilon,\quad\delta^-=-\mu+\sigma s L\epsilon,\quad D_{sign}(y)=U^+(y)-U^-(y).$$

Paired eps and repair RNG unchanged. Same covariance, mean norms, expected squared radius and norm distribution in law. Zero predictions must contribute valid zero contrast (no filtering). Report paired per-instance differences, CI, norm strata descriptive and proportion of u≈0. H5 needs held-out fixed-anchor reversal, not merely validation or low MSE. Default held-out anchors = one inference-like initial tour per held-out instance with shared init seed; 32 proposals each and frozen sigma/beta. Evaluate four factorial arms plus reversal, no teacher target generation. If not run, label H5 exploratory/not tested. Optional validation diagnostics: shuffled norm-matched drift; same-norm projection of full delta (`delta_fixed=sigma*sqrt(d)*delta/||delta||`) for all compared modes, if nonzero; declare deterministic zero-norm handling (mark unavailable, no free resampling), label non-Gaussian separate. Do not alter primary Gaussian protocol. Same-norm projection does not by itself isolate every property of geometry.

### 8.5 `calibrate` and validation lock

Tune only global σ in primary comparison; beta fixed 0.5, no per-instance/per-mode tuning. Candidate grid [0.05,0.1,0.2,0.4]. Use same val anchors/instances, same seeded noise and operator settings. Choose shared σ by best mean isotropic validation utility (tie → smaller σ) for conservative baseline; use chosen same σ for main learned and iso in both candidate/time protocols. Calibration can use fixed-anchor direction utility to keep CPU cost low. Record all grid results, not only winner. If calibration uses existing end-to-end protocol, predeclare exact metric/budget and use for all candidates; no moving target.

Optional sensitivity: compare each mode at own val-selected σ as separate labeled result, and/or show shared σ grid curves. At selected shared σ, optionally evaluate beta [0,0.25,0.5,0.75] on validation with same anchors and RNG, both drift arms use same beta; primary remains 0.5. Beta=0 equivalence is a control, not a learned-drift result. If alternate beta is selected for a future experiment, declare a separate protocol/lock before test; no silent tuning of primary. Primary uses same σ. No selecting σ based on test. If all σ give no improvement, report degenerate calibration, investigate on val before test.

Lock via existing `--locked-config` mechanism; extend metadata only as needed: resolved config hash, representation+metric+drift checkpoint IDs/hashes (where used), normalized coordinate stats hash, target and sampler formula IDs, sigma, beta, drift enabled flag, mode semantics, initial/repair/2-opt settings, modes, candidate/time checkpoints, seed lists, split IDs/fingerprints, quality target rule, selection metric, protocol version. Reject test overrides that alter locked settings. Test coordinates must be held out; no oracle or shuffled donor selection using objective outcomes on test. For held-out direction, no teacher info needed for main factorial/reversal; generate inference-like initial anchors using frozen init policy; record counts. Lock exact contrast list, endpoint family, bootstrap seed/count, search/init seed lists, order/warmup procedure and missing-data policy.

### 8.6 `benchmark` (primary end-to-end comparison)

Main arms: 00, 10, 01, 11 for directional profile; 00, 10 for geometry-only. No oracle/shuffled/reversed in primary end-to-end benchmark. Pair same instance, init seed, search seed, frozen representation checkpoint, solver settings, budget type. Verify exact shared M/P checkpoint identities and frozen representation; avoid running 10 from separately trained M or different normalizer. Main geometry contrast 10−00, incremental drift 11−10, drift-only 01−00 and geometry conditional on drift 11−01. 16 validation instances pilot, then 64 test instances; training seeds 42/43/44 if feasible (report actual). At least one search seed per training seed; if multiple, predeclare list, average within instance/seed properly. Do not change mode behavior based on which is ahead.

Run candidate cap=256 for curve, primary checkpoint=128. Run independent time cap=2s for curve, primary checkpoint=1s. If CPU resources only allow max 128/1s in pilot, mark truncated config; confirmatory defaults remain locked before test. Report initial/final objective raw float64, relative improvement:

$$RI(t)=100\,(f(y_0)-f(y_{best}(t)))/f(y_0).$$

For time checkpoints before complete shared init, distinguish no-solution/availability rate. RI calculated only against common final initialization when available; avoid dropping slow instances silently. Report paired comparison at each checkpoint along with availability counts, and conditional metrics if any missing. Primary inference evidence requires reasonably complete paired coverage; if setup consumes 1s, report insufficient primary time budget, not artificial success.

**Target-based cost**: predeclare target `f_target = f(y0)*(1-0.01)` (1% improvement from shared initial tour), not a claim of near-optimality. If validation indicates target unreachable, choose one alternative meaningful relative target before lock and explain why; do not retune on test. Record first admissible proposal count and completion time reaching target (0 if initial already qualifies by definition, otherwise actual). Non-reaching runs are right-censored at cap; report success rate, cost among successes (conditional, not unbiased unconditional), and capped cost `min(cost_to_target, budget)` with failure counted at cap. Do not average only successful pairs and claim lower cost. If target too easy/hard and both nearly all success/failure, report limited discriminatory power.

Use same time scope in cost comparisons. Offline teacher/training/cache times separate. Optional reference optimum/best-known later only if actually computed and provenance documented.

### 8.7 Statistics and interpretation

For fixed budget define per-instance paired difference `D_i=RI_learned_i-RI_iso_i` (percentage points), positive favors learned. For direction use `D_i=U_learned_i-U_iso_i` (fraction, convert explicitly if reporting percentage points). Report means, medians, win/tie/loss counts (tolerance declared), 95% paired bootstrap CI resampling **instances**, e.g. 2000 deterministic replicates. Aggregate repeated anchors/search seeds within instance first. With multiple independently trained seeds, report per-seed estimates and across-seed variability; if same test instances reused, do not treat seed×instance×proposal as independent. If pooling seeds, average per-instance across training seeds then bootstrap instances, explicitly conditional on trained models; no overclaim seed-level uncertainty with 3 seeds.

Primary endpoints fixed before test: H1 held-out mean fixed-anchor utility 10−00 (if absent, val diagnostic only); H2 mean paired RI 10−00 at 128 proposals; H3 mean paired RI 10−00 at 1s; H5 held-out signed utility 11−reversed; H7 incremental drift RI 11−10 at 128 proposals; H8 incremental drift RI 11−10 at 1s. H6 fixed-anchor utility 01−00, H4 shuffled shape and additional 11−01 contrasts are secondary; target success/cost and remaining curve points secondary/descriptive. Report exact per-endpoint units, n paired/available, paired bootstrap 95% CI as above; these are marginal intervals, not familywise guarantees. If making formal multi-hypothesis significance claims, predeclare multiplicity correction (e.g. Holm over declared primary tests with valid paired test p-values); otherwise explicitly frame as effect estimates/exploratory evidence, not a suite of independent confirmatory discoveries. No post-test selection. For optional factorial interaction compute `(RI_11−RI_10)−(RI_01−RI_00)` or analogous U on same four-arm paired subset, report CI; do not equate 11 beating both with superadditivity. For wall-clock missing coverage use common available pairs for each contrast with counts; interaction requires all four, no imputed RI for unavailable tours. Do not choose complete cases by quality or future outcomes. Do not choose the most favorable budget after viewing test and present as primary. No requirement to pass an arbitrary 20% speedup. Suggested evidence levels:

| Observed result | Permitted conclusion |
|---|---|
| learned > iso in direction, consistent positive paired effect | geometry improves proposal utility in measured setup |
| positive primary candidate difference, uncertainty excludes 0 and stable seeds | evidence of sample-efficiency improvement |
| positive primary time difference with overhead, or credible target-cost gain without worse success | evidence of inference-time efficiency at tested budget |
| candidate wins, time loses/inconclusive | sample benefit only; no speed claim |
| 10 > shuffled shape | evidence of useful conditioning relative to chosen shuffled control |
| 11 > reversed on held-out fixed anchors | evidence of signed proposal direction in measured decoder/repair pipeline, not true objective gradient |
| 01 > 00 | directional proposal benefit with isotropic shape |
| 11 > 10 but 11 ≤ 01 | incremental drift benefit over geometry; no evidence geometry adds benefit on top of drift |
| 11 > 10 and 11 > 01 at same endpoint | combined practical benefit over each single component, not automatically positive factorial interaction |
| 11 wins candidate but not time vs 10 | incremental sample benefit only, no drift speed claim |
| oracle wins, learned loses | target has diagnostic potential; learned model insufficient |
| no reliable advantage / negative | report inconclusive/negative; hypothesis not supported at tested settings |

One seed + small pilot is exploratory even with positive effect. Do not fabricate CI or call a validation pilot final proof. Report effect size, uncertainty and limitations; no SOTA comparison required.


## 9. Implementation milestones, tests và handoff (REQUIRED)

### 9.1 Minimal patch order and acceptance

Do not invent a parallel solver. Map requirements to actual files/symbols before edit. Prefer small changes in this order: (1) config/model/checkpoint compatibility, (2) target/cache and deterministic independent training stages, (3) proposal provider and sampler, (4) evaluator/lock/ledger, (5) tests and CPU pilots. If existing components absent, document actual mapping and implement only necessary functionality. Keep legacy commands working. Use `git diff` and tests to check unexpected edits; no commit/push or overwriting existing runs unless user asks.

| Area | Mandatory correctness checks (tiny CPU fixtures, deterministic) |
|---|---|
| Config & compatibility | Legacy config/CLI and checkpoint load remain compatible; geometry-only unchanged; new fields consumed and validated; reject drift mode without P weights, stale cache, inconsistent lock; invalid sigma/beta/d/r/alpha rejected |
| Target arithmetic | Hand-computable weighted transitions, masked padding (including NaN in invalid entries), invalid zero reward/zero trace, nonfinite valid data errors; singleton positive displacement gives unit direction; equal opposite displacements give zero u with nonzero shape; sign flip leaves T* unchanged and reverses u*; scaling positive displacements by common positive factor leaves normalized shape/direction unchanged above trace threshold; valid weights sum to 1; trace d, symmetry, SPD, norm ≤1 |
| P output & loss | Batch B=1 and partial batch, arbitrary configured dimensions; finite outputs and bounded norm; zero target/prediction valid; analytical loss equals sum-over-dims then batch mean; nonzero gradient through zero-initialized final head on nonzero target; optimizer update changes only P; M parameters/buffers unchanged |
| M & frozen coordinates | Existing KL identity/numerical/gradient tests, U not initialized all-zero; finite Cholesky; normalizer roundtrip and immutability; verify I/E/D/M and buffers hashes per stage; adding P does not change Stage 1 or 2A seeded behavior/checkpoints on tiny fixture |
| Cache/checkpoint/resume | Cache mismatch on representation/normalizer/pool/target formula/split/alpha etc.; shape-only cache cannot masquerade as signed target cache; invalid rows masked; selected M exact same in 10/11; roundtrip serialization P and full inference; preserve exact resume if supported or explicit new-run fallback; missing component cannot silently pass |
| Sampler deterministic | Hand-check delta for known L,u,eps; arbitrary d, q=1/partial batch; beta=0 and u=0 recover no-drift sample; learned_shape vs directional checkpoint with drift disabled same proposal and repair path; identity/no-drift no M/P calls; 01 no M; 10 no P; 11 both once per incumbent; reverse changes only sign, same s/L/eps; plus/minus paired delta difference 2*mu; invalid radicand/nonfinite u error |
| Sampler moments | Analytical energy identity; seeded Monte Carlo with nonzero u, nonidentity trace-d SPD, positive beta, all four arms and reversal. Use sufficiently large fixed sample (e.g. 65536 eps, chunk if needed); check empirical mean vs mu, covariance vs sigma²s²A, mean squared norm vs d sigma². Use predetermined numerical tolerances or sampling-error-based tolerances (e.g. 5 standard errors + 1e-6 absolute for scalar mean/norm and selected covariance entries); log actual sample size, seed and tolerances. No flaky exact equality for stochastic moments. Verify covariance is reduced when drift energy >0 |
| Shared ES | Same paired init, eps and cut keys across modes at fixed anchor; no mode in RNG keys; same repair/refinement and feasibility checks; factor/P cached per incumbent and refreshed after acceptance; best strict improvement once per generation; partial final generation accepted; no-op/duplicate counts not dropped; same legacy sparse scorer/dense equivalence |
| Budget ledger | Exact candidate count incl duplicate/no-op/failed attempts per existing failure policy; time includes P/metric/setup and noninterruptible overshoot logged; deadline excludes late completions; early solution availability tracked; time checkpoint prefix no interpolation; use fake clock for deterministic tests where possible; no dummy M/P cost on baselines |
| Evaluator & lock | Fixed anchor no updates; oracle-valid subset restriction does not affect main arms; valid zero drift remains in reversal denominator; no test teacher leakage; direction donor norm matched where enabled; exact paired anchor/seed lists; shared sigma/beta; lock reject changes; metric aggregation per instance and missing/censoring behavior tested on synthetic ledger |

Numerical tolerances explicit, not arbitrary empirical success criteria. Do not require positive search utility, speedup or H1–H8 to pass unit tests. If tiny test fails, fix correctness before pilot. If representation or coverage gate fails, report and do not waste full benchmark budget. New tests should fit CPU, no downloads, no GPU, no large generated datasets. Run existing relevant regression tests too; distinguish pre-existing failures from introduced failures if verifiable.

### 9.2 Required artifacts and report

Reuse existing artifact paths/manifest conventions. Minimum outputs (names illustrative; map to actual repo):

- resolved geometry-only and directional configs, protocol/version, seed lists and split/pool/cache/checkpoint hashes;
- selected/last representation, M and P artifacts as applicable, training metrics, freeze checks, stage timings, stop reason and actual update counts;
- data/target coverage by split and anchor quality; representation gate; oracle results with matched n_valid/n_all; direction fit and zero baseline diagnostics;
- validation sigma grid and selected sigma, fixed beta, optional beta sensitivity separate; lock with all declared modes, checkpoints and contrasts;
- per-instance/anchor/proposal or compact sufficient-statistics records for direction/reversal and per-instance budget curves; paired aggregate effect sizes, CIs and coverage; actual hardware/thread/version/timing scope; failure/overshoot/duplicate counts;
- final implementation report: changed files/symbols, actual commands (only flags verified by CLI/help), test command/results incl failures, artifact paths, completed/skipped stages and reason, actual runtime vs cap, known limitations. Distinguish `implemented`, `tested`, `pilot`, `not run`, `failed`, `inconclusive`. Never mark a missing run PASS. No fake numbers, no claim of SOTA, no claim of empirical improvement without measured results.

### 9.3 Definition of done

**Implementation done** only if shared-path code, compatibility, target/sampler math, train/cache/checkpoint integration, evaluation and tests above are implemented and relevant tests actually pass (or explicit blockers reported as incomplete). **Smoke evidence** requires actual representation gate + at least a paired validation pilot, with coverage and timing, not merely passing unit tests. **Directional claim** requires measured factorial and reversal contrasts, held-out if claiming generalization; **time-efficiency claim** requires timed evidence including overhead. A negative/inconclusive smoke result is valid science, not a failed software implementation. If time cap prevents full completion, stop cleanly, keep artifacts, provide exact next commands for the user to run; do not extend cap automatically.

## 10. Explicit non-goals and research limitations

- No joint representation/geometry/drift fine-tuning, learned scale, adaptive beta/sigma, multimodal proposal, RL/flow/diffusion, additional solver, extra teacher operator redesign, benchmark-driven retuning or external datasets in this smoke revision.
- Uncentered T includes mmᵀ: the combined sampler can emphasize the same axis through both components. This is intentional to preserve RQ1 controls; do not claim exact moment matching. A future centered-covariance variant is separate, not a substitute for 10/11 here.
- Positive-only teacher targets estimate an improvement-biased first moment, not the complete feasible-neighbor distribution or actual latent objective gradient. Sparse K=16, conflicting modes, decoder bottleneck and post-2opt may weaken directional transfer. Log utility before/after refinement where feasible. Valid zero target is informative; invalid anchor is missing supervision, not a zero-gradient label.
- Expected squared radius is matched, not complete radial distribution or stochastic entropy. Reversal isolates sign with equal covariance/radial law; factorial comparisons establish controlled proposal utility under stated pipeline, not pure geometric causality. Separate same-norm diagnostic optional.
- This plan specifies changes to a repository not inspected by the plan author. Codex must verify actual symbols/schema/behavior and report discrepancies rather than asserting existing implementation. Scope is CPU TSP50 proof-of-concept; TSP100 legacy preserved. Do not interpret one seed or small pilot as confirmatory generalization.

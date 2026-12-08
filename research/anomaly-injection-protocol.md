# Anomaly injection protocol: AddGraph, NetWalk, StrGNN, TADDY (Bitcoin OTC/Alpha)

> Research cho issue #3 (anthinh-io/bitcoin-temporal-gnn). Ngày: 2026-12-08.
> Nguồn chính: các paper và code chính thức (commit SHA ghi ở mục Sources).
> Ký hiệu: **[verified]** = đã đọc trực tiếp trong paper hoặc code, hoặc đã tự chạy lại; **[unverified]** = suy luận, chưa kiểm chứng được.

## TL;DR

- Tất cả các work đều dùng **cùng một họ protocol, bắt nguồn từ NetWalk (KDD'18)**: sort edge theo thời gian, lấy **50% edge đầu làm train (sạch, không có anomaly)**, 50% sau làm test, rồi **inject anomaly chỉ vào test** với tỉ lệ **1%, 5%, 10%**.
- **Fake edge = cặp node chọn ngẫu nhiên đều (uniform) trong toàn bộ tập node**, loại self-loop và loại mọi cặp đã tồn tại ở *bất kỳ đâu* trong dataset. Riêng code TADDY thêm điều kiện "hai node thuộc hai cluster khác nhau" (spectral clustering, k=42).
- **Timestamp**: fake edge không có timestamp riêng. Nó được chèn vào **vị trí ngẫu nhiên trong edge stream của test**, nên snapshot của nó là snapshot chứa vị trí đó.
- **Rating/weight bị bỏ hoàn toàn.** TADDY bỏ cột rating ngay khi đọc CSV, graph được chuyển thành **undirected, unweighted** (mọi weight = 1). Edge inject cũng có weight = 1. Không work nào gán rating cho fake edge.
- **AddGraph chưa từng được chính tác giả chạy trên Bitcoin.** Số AddGraph trên Bitcoin chỉ có trong **TADDY Table 3**. Vì vậy, để so sánh được với số đã công bố, cần **tái hiện đúng pipeline `0_prepare_data.py` + `codes/AnomalyGeneration.py::anomaly_generation` của TADDY** (seed=1, train_per=0.5, snapshot size theo code).

## 1. Bảng protocol theo từng work

| | NetWalk (KDD'18) | AddGraph (IJCAI'19) | StrGNN (CIKM'21) | TADDY (TKDE'21) |
|---|---|---|---|---|
| Chạy trên Bitcoin? | Không (UCI, arXiv hep-th, Digg, DBLP) [verified] | **Không** (chỉ UCI, Digg) [verified] | Có (Alpha, OTC) [verified] | Có (Alpha, OTC) [verified] |
| Train/test split | 50% edge đầu theo thời gian là train, 50% còn lại là test [verified, paper §5.1] | 50% / 50% [verified, paper §4.2] | "first 50% edges" là train [verified, paper §4.3] | "first 50% of timestamps" là train (paper); code dùng `train_num = floor(0.5*m)` **theo số edge** [verified] |
| Inject vào đâu | Chỉ test ("testing edges ... injected 1%, 5% and 10%") [verified] | Chỉ test ("injected ... into the test data") [verified] | Chỉ test [verified, paper và file `.npz`] | Chỉ test; "the training data is totally clean" [verified] |
| Tỉ lệ | 1/5/10% (static), 5% (streaming) | 1/5/10% (static, Table 1); **chỉ 5%** cho dynamic (Fig. 2) | 1/5/10% | 1/5/10% |
| Cách sinh fake edge | MATLAB: cặp (i,j) uniform có hoàn lại, sắp i<j, bỏ self-loop, `setdiff` với toàn bộ data [verified code] | "follow the approach used in [Yu et al., 2018]" = NetWalk [verified]; không có code chính thức | "follow the approach used in [Yu et al., 2018]" [verified]; **không release code inject** [verified] | Cặp uniform, **chỉ giữ cặp khác cluster** (SpectralClustering k=42 trên toàn graph), bỏ self-loop, bỏ cặp đã có [verified code] |
| Số anomaly | `floor(p * |test|)` [verified] | (theo NetWalk) [unverified chi tiết] | `.npz` email: 10 anomaly / 1227 normal (p=1%), 59 / 1227 (p=5%) [verified, tự load file] | `floor(p * |test|)` [verified] |
| Vị trí / timestamp | `randsample` vị trí trong stream test dài `|test|+k` [verified] | (theo NetWalk) | Gắn `test_neg_id` = id snapshot [verified] | `np.random.choice(len, k, replace=False)` vị trí trong stream test [verified] |
| Snapshot size | 1k/10k/6k/30k (UCI/hep-th/Digg/DBLP) | 1,000 (UCI), 6,000 (Digg) | Không nêu cho Bitcoin [unverified] | Paper: OTC 1,000, Alpha 2,000. **Code: `btc_alpha`: 1000, `btc_otc`: 2000** (ngược nhau) [verified] |
| Weight/rating | Unweighted | Định nghĩa `w ∈ R+`, unweighted thì w=1; thí nghiệm dùng graph unweighted | Adjacency `(T,N,N)`; binary hay không [unverified] | Bỏ rating, `wei = np.ones_like(...)` cho cả train lẫn test [verified] |
| Directed? | Fake edge canonical i<j (undirected) | — | Adjacency được symmetrize (`net[j,i]=1`) [verified, `Main.py`] | Undirected: swap sao cho `x0<x1`, rồi dedup [verified] |
| Train có negative? | Không (unsupervised, clustering) | Có: negative sampling Bernoulli theo degree, **giữ nguyên w** của edge gốc, margin loss [verified paper §3.3] | Có: train_neg = train_pos (tỉ lệ 1:1), "context-dependent negative sampling" [verified `.npz` + paper] | Có: thay ngẫu nhiên 1 đầu của edge bằng node bất kỳ (`DynADModel.negative_sampling`) [verified] |

### Ghi chú chi tiết theo từng work

**NetWalk.**
- `NetWalk_matlab/framework/anomaly_generation.m` (trong `NetWalk_matlab.zip`) là bản khớp với paper:
  - L31–37: chia train/test theo thứ tự edge.
  - L41: `fake_edges = [datasample(1:n, m)' datasample(1:n, m)']`.
  - L42–45: canonical i<j, bỏ self-loop, `setdiff(fake_edges, data, 'rows','stable')`.
  - L47: `anomaly_num = floor(anomaly_percent * length(test))`.
  - L53–57: anomaly được chèn vào vị trí ngẫu nhiên.
- Bản Python `src/framework/anomaly_generation.py` chỉ là **demo, không phải protocol của paper**:
  - L59: spectral clustering k=3.
  - L76: hardcode `anomaly_num = 12`.
  - L85: `anomaly_pos = np.random.choice(100, anomaly_num, replace=False)+200`.
  - `src/NetWalk_anomaly.py` L63 còn đặt `anomaly_percent = 0.2` và `init_percent` mặc định 0.8.
  - **Không dùng bản Python để tái hiện.**
- Paper §5.1 trích dẫn "[7]" cho phương pháp anomaly injection. [7] có lẽ là Akoglu et al. 2015 (survey), giống cách StrGNN và AddGraph trích dẫn [unverified].

**AddGraph.**
- §4.1: "we follow the approach used in [Yu et al., 2018] to inject anomalous edges".
- §4.2: "We injected 1%, 5%, and 10% of the anomalous data into the test data". Thí nghiệm dynamic: "After anomaly injection with proportion of 5%, we split the training data and test data into snapshots".
- §3.1: "assume that all edges ... t < T_train are normal".
- Số baseline trong Table 1 là "reported by [Yu et al., 2018]" (ví dụ NetWalk UCI 0.7758/0.7647/0.7226 trùng với NetWalk Table 2) [verified]. Nghĩa là AddGraph so với số copy từ paper khác, không chạy lại baseline.
- Không có code chính thức. Repo không chính thức `Ljiajie/Addgraph` có file `framwork/anomaly_generation.py`, có vẻ port từ NetWalk [unverified nội dung].

**StrGNN.**
- Repo `KnowledgeDiscovery/StrGNN` chỉ ship data email đã xử lý sẵn (`detection/data/email0.0{1,5,10}.npz`), **không có script inject**. File `email0.10.npz` trong repo có kích thước 0 byte (GitHub API trả về `size = 0`) [verified].
- Khi load `email0.01.npz` / `email0.05.npz`:
  - train_pos = train_neg = 1546 edge, nằm ở snapshot 5–13.
  - test_pos = 1227, test_neg = 10 (1%) hoặc 59 (5%), nằm ở snapshot 15–19.
  - Như vậy anomaly chỉ nằm trong test, còn train dùng negative sample tỉ lệ 1:1.
- Số NetWalk trên Bitcoin trong StrGNN Table 2 (Alpha 0.8385/0.8357/0.8350; OTC 0.7785/0.7694/0.7534) giống hệt TADDY Table 3, nên TADDY đã copy số này [verified so sánh bảng].

**TADDY.** Đây là pipeline duy nhất có code public chạy trên Bitcoin, nên nêu chi tiết.
- `0_prepare_data.py`:
  - L19–29: đọc CSV, `edges[edges[:,3].argsort()]` (sort theo time), rồi `edges[:, 0:2]`. **Rating (cột 2) và timestamp bị bỏ ở đây.**
  - L31–36: swap để `x0 < x1` (undirected).
  - L38: bỏ self-loop.
  - L39–41: dedup, giữ lần xuất hiện đầu.
  - L43: re-index node về 0..N-1.
  - L72: `anomaly_generation(train_per, anomaly_per, edges, n, m, seed=1)`.
  - L81–118: cắt thành snapshot. `lab` = 0 cho train, lấy từ `synthetic_test[:,2]` cho test; `wei = np.ones_like(row)` cho cả hai.
  - L132: `snap_size_dict = {'uci':1000, 'digg':6000, 'btc_alpha':1000, 'btc_otc':2000}`.
- `codes/AnomalyGeneration.py::anomaly_generation` (L7–70):
  - L15–21: split train/test.
  - L27–29: `SpectralClustering(42, affinity='precomputed', ...)` trên adjacency của **toàn bộ** graph (gồm cả test).
  - L34–39: cặp uniform `np.random.choice(n, m)`, chỉ giữ `labels[x0-1] != labels[x1-1]`.
  - L41: `processEdges` bỏ self-loop, canonical i<j, bỏ cặp có trong data.
  - L45: `anomaly_num = floor(p*|test|)`.
  - L52: vị trí ngẫu nhiên không lặp.
  - L62–63: ghép normal và anomaly vào stream.
  - Hàm `anomaly_generation2` (L72) là bản không clustering ("The actual generation method used for Netwalk (shown in matlab version)"), nhưng `0_prepare_data.py` gọi `anomaly_generation` (bản có clustering).
- Paper §5.1.1 mô tả khác code: "For each snapshot G_t in the test set, we randomly link p_A·m_t pairs of disconnected nodes". Code làm theo cách **toàn cục**: tổng số anomaly là p·|test|, vị trí ngẫu nhiên. Vì vậy tỉ lệ anomaly trong từng snapshot chỉ xấp xỉ p.
- Evaluation (`DynADModel.evaluate`): AUC tính cho từng snapshot test, cộng thêm "TOTAL AUC" gộp mọi snapshot. Paper ghi "average AUC on all test timestamps". Chưa rõ Table 3 dùng con số nào [unverified].

## 2. Rating/weight của edge inject

- **Không work nào dùng rating của Bitcoin.** Cả 4 work coi graph là unweighted. Riêng TADDY và StrGNN còn chuyển graph thành undirected. Fake edge chỉ là cặp (u, v), không có rating, và weight = 1 giống edge thật.
- Vì vậy, để so sánh được, **rating phải bị bỏ** (weight = 1 cho mọi edge, kể cả edge inject).
- Nếu sau này luận văn muốn dùng rating làm feature (ngoài phạm vi tái hiện), cần gán rating cho fake edge. Mọi cách gán đều tạo shortcut:
  - Rating thật lệch mạnh về dương: chỉ 6.35% (Alpha) và 10.01% (OTC) edge có rating âm [verified, tự đếm trên CSV SNAP].
  - Nếu gán uniform −10..10, model sẽ phát hiện anomaly qua rating thay vì qua cấu trúc.
  - Phương án ít bias nhất là **sample từ phân phối rating thực của train** [unverified, đề xuất của tôi, không có trong work nào].
  - Kết quả có rating phải báo cáo riêng, không so với các bảng đã công bố.

## 3. Train/test split và timestamp

- Sort theo timestamp, lấy `floor(0.5·m)` edge đầu (sau preprocess) làm train, phần còn lại làm test.
- Train sạch (label 0). Anomaly chỉ có trong test.
- Timestamp gốc chỉ dùng để **sắp thứ tự**. Snapshot được cắt theo **số edge cố định**, không theo thời gian thực.
- Fake edge "mang" timestamp của vị trí chèn trong stream. Nếu pipeline của mình cần cột timestamp, gán timestamp của edge thật liền trước (hoặc nội suy). Cách này tương đương về mặt snapshot [unverified, đề xuất của tôi].
- Lưu ý: TADDY dùng `argsort()` mặc định (quicksort, **không stable**). Alpha chỉ có 1,647 timestamp khác nhau trên 24,186 edge, nên thứ tự các edge trùng timestamp phụ thuộc implementation [verified số timestamp; ảnh hưởng thực tế unverified]. OTC có 35,592 timestamp khác nhau nên không bị ảnh hưởng.
- Tỉ lệ thực: vì anomaly = floor(p·|test_normal|), tỉ lệ anomaly trong test là p/(1+p) ≈ 0.99% / 4.76% / 9.09%.

### Số liệu khi chạy lại preprocess của TADDY trên CSV SNAP [verified, tự chạy bằng numpy, logic giống L19–44 và AnomalyGeneration L15–45]

| Dataset | Raw (SNAP) | Sau preprocess TADDY (undirected, dedup) | Train | Test normal | Anomaly 1% / 5% / 10% | Snapshot (size theo code) train + test |
|---|---|---|---|---|---|---|
| Bitcoin-Alpha | 3,783 node, 24,186 edge | 3,783 node, **14,124** edge | 7,062 | 7,062 | 70 / 353 / 706 | 7 + 7 (7 + 8 với 10%), size 1000 |
| Bitcoin-OTC | 5,881 node, 35,592 edge | 5,881 node, **21,492** edge | 10,746 | 10,746 | 107 / 537 / 1,074 | 5 + 5 (5 + 6 với 5% và 10%), size 2000 |

File CSV trong repo TADDY (`data/raw/soc-sign-bitcoin{alpha,otc}.csv`) **giống hệt từng byte** với file tải từ SNAP (đã kiểm tra bằng `cmp`) [verified]. Các số trên vì vậy chính là output của code TADDY.

**Khác biệt cần lưu ý (paper vs code):** TADDY Table 2 ghi Alpha có 3,777 node / 24,173 edge và OTC có 5,881 / 35,588. Các số này gần với số raw (directed), **không khớp** với kết quả của code (undirected dedup ra 14,124 / 21,492). Tôi đã thử thêm các biến thể (directed, bỏ self-loop, chỉ lấy rating dương) nhưng không biến thể nào ra đúng 24,173 / 35,588. Chưa rõ Table 2 được tính từ đâu [unverified].

### Các điểm "quirk" trong code TADDY [verified code, ảnh hưởng thực tế unverified]

- Node đã được re-index về 0-based, nhưng `edgeList2Adj` và `labels[x-1]` vẫn trừ 1. Ma trận có kích thước (N−1)×(N−1). Node 0 rơi vào index −1 = N−2, trùng với index của node cuối cùng (N−1, trừ 1 thành N−2). Kết quả: node 0 và node cuối cùng bị gộp làm một. Ảnh hưởng nhẹ đến điều kiện "khác cluster".
- Spectral clustering chạy trên toàn bộ graph, kể cả test. Điều này chỉ dùng để sinh anomaly, không phải dùng cho model.
- Fake edge có thể nối tới node chỉ xuất hiện ở phần sau của stream, hoặc chưa từng xuất hiện trước thời điểm chèn.
- Seed cố định = 1, nên chỉ có **một** realization của injection.

## 4. Số đã công bố để so sánh (AUC, TADDY Table 3 [verified])

| Method | Alpha 1% | Alpha 5% | Alpha 10% | OTC 1% | OTC 5% | OTC 10% |
|---|---|---|---|---|---|---|
| NetWalk | 0.8385 | 0.8357 | 0.8350 | 0.7785 | 0.7694 | 0.7534 |
| **AddGraph** | **0.8665** | **0.8403** | **0.8498** | **0.8352** | **0.8455** | **0.8592** |
| StrGNN | 0.8574 | 0.8667 | 0.8627 | 0.9012 | 0.8775 | 0.8836 |
| TADDY | 0.9451 | 0.9341 | 0.9423 | 0.9455 | 0.9340 | 0.9425 |

- Số NetWalk và StrGNN trùng với StrGNN Table 2. Số AddGraph trên Bitcoin **chỉ xuất hiện trong TADDY**.
- Repo TADDY không có code AddGraph, nên không rõ TADDY đã chạy AddGraph bằng implementation nào [unverified].

**Nguồn gốc từng hàng trong TADDY Table 3 [verified bằng cách so bảng]:**

| Hàng | Nguồn gốc | Mức độ so sánh được |
|---|---|---|
| AddGraph trên UCI/Digg (0.8083/0.8090/0.7688; 0.8341/0.8470/0.8369) | Copy từ AddGraph Table 1, tức setting **"graphs without timestamps"**: biến thể static, không có window, không phải model dynamic | Không cùng setting |
| NetWalk và StrGNN trên Bitcoin | Copy từ StrGNN Table 2. StrGNN không release script preprocess hay inject | Chỉ tham khảo ("loosely comparable"), có thể không cùng pipeline với `0_prepare_data.py` |
| AddGraph và TADDY trên Bitcoin | Có vẻ là kết quả TADDY tự chạy bằng `0_prepare_data.py` [unverified] | **Mục tiêu so sánh chặt** |

- Kết quả dynamic duy nhất của chính AddGraph là Fig. 2: UCI và Digg, 5%, AUC theo từng snapshot. Các số 1/5/10% trong Table 1 đều là static.
- Nếu muốn sanity-check implementation AddGraph trên UCI, đối chiếu với Fig. 2 (5%, dynamic) và Table 1 (static).

## 5. Protocol khuyến nghị (để so sánh được với số đã công bố)

1. **Dùng nguyên pipeline của TADDY** làm chuẩn, vì đây là nguồn duy nhất có số AddGraph trên Bitcoin. Tốt nhất là gọi lại hoặc port **nguyên văn** `0_prepare_data.py::preprocessDataset/generateDataset` và `codes/AnomalyGeneration.py::anomaly_generation` (commit `dfe15dd`), rồi kiểm tra port bằng cách so khớp các con số ở mục 3:
   - sort theo timestamp → bỏ rating → undirected `(min, max)` → bỏ self-loop → dedup, giữ lần đầu → re-index;
   - `train_per = 0.5` (theo số edge);
   - `anomaly_per ∈ {0.01, 0.05, 0.10}`, `seed = 1`, fake edge khác cluster (k=42);
   - chèn anomaly vào vị trí ngẫu nhiên trong test;
   - weight = 1 cho mọi edge;
   - snapshot size **theo code**: Alpha 1000, OTC 2000. Ghi rõ trong luận văn rằng paper TADDY viết ngược lại.
2. Train AddGraph với giả định train sạch, đúng như paper (§3.1). Negative sampling Bernoulli theo degree và selective sampling như §3.3.
3. Báo cáo AUC cho từng snapshot test, cả trung bình theo snapshot lẫn AUC gộp, vì chưa rõ TADDY Table 3 dùng con số nào.
   - So sánh chặt với hàng **AddGraph** và **TADDY** trên Bitcoin ở mục 4.
   - Hàng NetWalk và StrGNN trên Bitcoin chỉ dùng tham khảo.
4. Phần bổ sung (không dùng để so sánh trực tiếp): chạy nhiều seed (ví dụ 5 seed) để có mean ± std, và biến thể `anomaly_generation2` (uniform, không clustering, giống MATLAB NetWalk) để đo độ nhạy theo cách sinh anomaly.
5. Rating: không dùng trong phần tái hiện. Nếu làm biến thể có rating thì tách thành thí nghiệm riêng (xem mục 2).

## Sources

- AddGraph (Zheng et al., IJCAI-19), file local `papers/0614.pdf`: §3.1, §3.3, §4.1–4.2, Table 1, Fig. 2.
- NetWalk (Yu et al., KDD'18), https://dl.acm.org/doi/pdf/10.1145/3219819.3220024: §5 "Evaluation", §5.1 "Identifying Anomalies", Table 2, Table 3. Đọc qua kết quả search full-text.
- NetWalk code, https://github.com/chengw07/NetWalk @ `2aef4f3712fabc36e5d57fdcc0ce57ed31797719`:
  - `NetWalk_matlab.zip` → `NetWalk_matlab/framework/anomaly_generation.m` L31–60
  - https://github.com/chengw07/NetWalk/blob/2aef4f3712fabc36e5d57fdcc0ce57ed31797719/src/framework/anomaly_generation.py#L59-L94
  - https://github.com/chengw07/NetWalk/blob/2aef4f3712fabc36e5d57fdcc0ce57ed31797719/src/NetWalk_anomaly.py#L62-L70
- StrGNN (Cai et al., CIKM'21), arXiv https://arxiv.org/abs/2005.07427: §3 (negative sampling), §4.1, §4.3, Table 2.
- StrGNN code, https://github.com/KnowledgeDiscovery/StrGNN @ `b0302cb4b915d5f2dd1d55c5a999096c962eaa38`: `README.md`, `detection/Main.py` L70–94, `detection/data/email0.01.npz`, `email0.05.npz`.
- TADDY (Liu et al., TKDE'21), arXiv https://arxiv.org/abs/2106.09876: §5.1.1, §5.1.3, §5.1.4, Table 2, Table 3.
- TADDY code, https://github.com/yixinliu233/TADDY_pytorch @ `dfe15ddbbc179ed0ca9a96482fe1696dfbcb5bcd`:
  - https://github.com/yixinliu233/TADDY_pytorch/blob/dfe15ddbbc179ed0ca9a96482fe1696dfbcb5bcd/0_prepare_data.py#L8-L140
  - https://github.com/yixinliu233/TADDY_pytorch/blob/dfe15ddbbc179ed0ca9a96482fe1696dfbcb5bcd/codes/AnomalyGeneration.py#L7-L214
  - https://github.com/yixinliu233/TADDY_pytorch/blob/dfe15ddbbc179ed0ca9a96482fe1696dfbcb5bcd/codes/DynADModel.py#L53-L88
  - https://github.com/yixinliu233/TADDY_pytorch/blob/dfe15ddbbc179ed0ca9a96482fe1696dfbcb5bcd/codes/DynamicDatasetLoader.py#L163-L183
- SNAP datasets: https://snap.stanford.edu/data/soc-sign-bitcoin-alpha.html, https://snap.stanford.edu/data/soc-sign-bitcoin-otc.html. Các số đếm ở mục 2–3 do tôi tự chạy trên file CSV.
- AddGraph không chính thức (chưa kiểm chứng): https://github.com/Ljiajie/Addgraph @ `29196fa`.

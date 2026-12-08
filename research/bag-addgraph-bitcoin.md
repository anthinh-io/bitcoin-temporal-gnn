# AddGraph trên Bitcoin trong benchmark BAG (AAAI-26)

Issue: [#10](https://github.com/anthinh-io/bitcoin-temporal-gnn/issues/10). Câu hỏi: BAG có công bố
AUC của AddGraph trên Bitcoin-Alpha/OTC không? Nếu có thì có dùng được làm reference thứ hai cho
RQ1 (bên cạnh TADDY Table 3) không?

## Kết luận

- **BAG không công bố con số AUC nào của AddGraph trên Bitcoin-Alpha hay Bitcoin-OTC.** Bài báo
  (9 trang, không có appendix) không có bảng số cho edge-level với synthetic anomaly. Kết quả
  synthetic chỉ có ở dạng hình:
  - **Figure 2**: boxplot AUROC/AUPRC cho mỗi model, gộp 21 kết quả (7 dataset × 3 tỉ lệ anomaly).
    Không tách được Bitcoin ra.
  - **Figure 4**: chỉ dataset bit-otc, gồm GAT/AddGraph/JODIE/TGN, với **AUPRC, Recall@K, F1**.
    **Không có AUROC.** Đọc từ hình, AUPRC của AddGraph khoảng 0.07 / 0.25 / 0.42 ở 1% / 5% / 10%
    **[chưa xác minh: đọc bằng mắt từ hình, không phải số công bố]**.
- Repo `frhuaaa/BAG` không có file kết quả, log, branch kết quả hay issue nào chứa số.
- **Không dùng được BAG làm reference số cho RQ1.** Protocol của BAG cũng khác protocol của dự án ở
  hầu hết các bước (xem bảng dưới), nên kể cả khi chạy lại code của BAG thì kết quả cũng không so
  sánh trực tiếp được với TADDY Table 3.
- Giá trị còn lại của BAG: đây là **một implementation AddGraph công khai, truy vết được** (khác với
  implementation không rõ nguồn gốc đằng sau TADDY Table 3). Tuy nhiên nó là bản re-implementation
  đã đơn giản hóa và lệch khỏi paper gốc ở nhiều điểm (xem mục 3). Chỉ nên coi là tài liệu tham khảo
  khi tự implement, không phải baseline chuẩn.

## 1. Nguồn đã đọc

| Nguồn                                                       | Ghi chú                                                                                                                    |
| ----------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| Paper BAG, AAAI-26, vol. 40(17), tr. 14892–14900            | PDF chính thức: https://ojs.aaai.org/index.php/AAAI/article/download/38510/42472 (trang: https://ojs.aaai.org/index.php/AAAI/article/view/38510) |
| Repo `frhuaaa/BAG` @ `57a3c40`                              | https://github.com/frhuaaa/BAG/tree/57a3c40e6bde0181a0ab45cec02b67080cdfd8f3 (2 commit, cả hai ngày 2026-04-20; 1 branch `master`; 0 issue) |
| Paper AddGraph gốc (IJCAI-19)                               | https://www.ijcai.org/proceedings/2019/0614.pdf                                                                            |

Tìm trên arXiv, Semantic Scholar và OpenReview không ra bản preprint hay bản mở rộng nào có thêm bảng
số. Semantic Scholar: https://www.semanticscholar.org/paper/f51ba1dc0864f54aae35f8e6c62f46cc20ca5200

Dưới đây `BAG/<file>#Lx` là viết tắt của
`https://github.com/frhuaaa/BAG/blob/57a3c40e6bde0181a0ab45cec02b67080cdfd8f3/<file>#Lx`.

## 2. So sánh data protocol: BAG và dự án

| Bước                  | Dự án (TADDY pipeline @ dfe15dd)                         | BAG                                                                                                                                                       | Nguồn BAG                                                                                                                                |
| --------------------- | -------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| Preprocessing         | Undirected, bỏ self-loop, bỏ duplicate edge (giữ lần đầu) | Giữ nguyên directed edge, **không** dedup, **không** bỏ self-loop. Chỉ sort theo timestamp và reindex node                                                | [prepare_data.py#L69-L79](https://github.com/frhuaaa/BAG/blob/57a3c40e6bde0181a0ab45cec02b67080cdfd8f3/prepare_data.py#L69-L79)          |
| Kích thước            | Alpha 3,783 / 14,124; OTC 5,881 / 21,492                 | Alpha 3,783 / 24,186; OTC 5,881 / 35,592 (raw SNAP)                                                                                                        | Paper Table 2                                                                                                                            |
| Split                 | 50% train sạch, 50% test, không có validation            | Chia theo thời gian 50 / 20 / 30 (train / val / test)                                                                                                     | Paper §4.2; [prepare_data.py#L87-L88](https://github.com/frhuaaa/BAG/blob/57a3c40e6bde0181a0ab45cec02b67080cdfd8f3/prepare_data.py#L87-L88) |
| Snapshot              | Theo số edge (1,000 Alpha / 2,000 OTC), incremental      | **Số snapshot cố định**: 10 / 4 / 6 cho train / val / test. Mỗi snapshot là một lát edge riêng, không cộng dồn                                              | Paper §4.2; [prepare_data.py#L255-L266](https://github.com/frhuaaa/BAG/blob/57a3c40e6bde0181a0ab45cec02b67080cdfd8f3/prepare_data.py#L255-L266) |
| Clustering cho anomaly | Spectral clustering k=42                                 | Spectral clustering **k=12** (`n_init=6`), "following the TADDY anomaly injection strategy"                                                                | [prepare_data.py#L118-L148](https://github.com/frhuaaa/BAG/blob/57a3c40e6bde0181a0ab45cec02b67080cdfd8f3/prepare_data.py#L118-L148)       |
| Chèn anomaly          | Chỉ vào test; **thêm** edge                              | Chèn vào **cả val và test**. Mỗi anomaly **thay thế** một edge thật tại timestamp được chọn (tổng số edge giữ nguyên). Tập fake edge cố định (seed 0)       | [prepare_data.py#L151-L178](https://github.com/frhuaaa/BAG/blob/57a3c40e6bde0181a0ab45cec02b67080cdfd8f3/prepare_data.py#L151-L178)       |
| Node feature          | (theo TADDY)                                             | Vector toàn 1, 172 chiều. AddGraph của BAG không dùng feature này: history khởi tạo bằng toàn 1                                                            | [prepare_data.py#L268](https://github.com/frhuaaa/BAG/blob/57a3c40e6bde0181a0ab45cec02b67080cdfd8f3/prepare_data.py#L268)                 |
| Metric                | AUC tính trên từng snapshot test rồi lấy trung bình      | AUROC tính **gộp** trên toàn bộ edge test (concat mọi snapshot). Có thêm AUPRC, Rec@K, F1                                                                 | [detectors/edge/DTDG.py#L101-L119](https://github.com/frhuaaa/BAG/blob/57a3c40e6bde0181a0ab45cec02b67080cdfd8f3/detectors/edge/DTDG.py#L101-L119) |
| Chọn epoch            | (theo TADDY)                                             | Lấy test score tại epoch có **val AUPRC cao nhất**, early stopping với patience 50                                                                          | Paper §4.2; [load_config.py#L59](https://github.com/frhuaaa/BAG/blob/57a3c40e6bde0181a0ab45cec02b67080cdfd8f3/load_config.py#L59), [detectors/edge/DTDG.py#L86-L95](https://github.com/frhuaaa/BAG/blob/57a3c40e6bde0181a0ab45cec02b67080cdfd8f3/detectors/edge/DTDG.py#L86-L95) |

Chỉ có ba điểm giống nhau: (a) ý tưởng chèn anomaly là cặp node thuộc hai cluster khác nhau, (b) ba
tỉ lệ 1/5/10%, (c) train không có anomaly. Mọi bước còn lại đều khác, và nhiều bước trong số đó ảnh
hưởng trực tiếp tới AUC (số edge, cách cắt snapshot, k, cách tính AUC gộp hay theo từng snapshot).

## 3. Implementation AddGraph trong BAG

Code: [models/dtdg/dtdg.py#L86-L120](https://github.com/frhuaaa/BAG/blob/57a3c40e6bde0181a0ab45cec02b67080cdfd8f3/models/dtdg/dtdg.py#L86-L120)
và [detectors/edge/DTDG.py#L9-L119](https://github.com/frhuaaa/BAG/blob/57a3c40e6bde0181a0ab45cec02b67080cdfd8f3/detectors/edge/DTDG.py#L9-L119).
Đây là bản BAG tự viết lại, không phải code của tác giả AddGraph.

- **Kiến trúc**: `GCNConv` → CAB (`nn.MultiheadAttention`, 2 head, cửa sổ w=3) → `nn.GRU`. Đúng
  khung GCN + attention + GRU của paper gốc.
- **Hyperparameter**: hidden 32, lr 1e-3, 200 epoch, patience 50, weight decay 1e-4
  ([load_config.py#L21](https://github.com/frhuaaa/BAG/blob/57a3c40e6bde0181a0ab45cec02b67080cdfd8f3/load_config.py#L21),
  [#L74-L132](https://github.com/frhuaaa/BAG/blob/57a3c40e6bde0181a0ab45cec02b67080cdfd8f3/load_config.py#L74-L132)).
- **Loss**: margin pairwise loss với margin 0.6, dùng cho dataset không có nhãn
  ([load_config.py#L103](https://github.com/frhuaaa/BAG/blob/57a3c40e6bde0181a0ab45cec02b67080cdfd8f3/load_config.py#L103),
  [detectors/utils.py#L37-L38](https://github.com/frhuaaa/BAG/blob/57a3c40e6bde0181a0ab45cec02b67080cdfd8f3/detectors/utils.py#L37-L38)).
- **Những điểm lệch khỏi paper gốc** (đối chiếu với [IJCAI-19 §3.2–3.3](https://www.ijcai.org/proceedings/2019/0614.pdf)):
  - Negative sampling dùng `torch_geometric.utils.negative_sampling` (uniform). Paper gốc dùng
    **selective negative sampling** theo phân phối Bernoulli dựa trên bậc của node.
  - Scorer là MLP 2 lớp dùng chung cho mọi model, áp lên tích Hadamard của hai embedding
    ([detectors/utils.py#L7-L22](https://github.com/frhuaaa/BAG/blob/57a3c40e6bde0181a0ab45cec02b67080cdfd8f3/detectors/utils.py#L7-L22)).
    Paper gốc dùng score function một lớp riêng, có tham số a, b và hyperparameter β, μ.
  - Khi đánh giá trên val/test, hidden state được khởi tạo lại từ vector toàn 1
    ([detectors/edge/DTDG.py#L103](https://github.com/frhuaaa/BAG/blob/57a3c40e6bde0181a0ab45cec02b67080cdfd8f3/detectors/edge/DTDG.py#L103)).
    Trạng thái học được từ các snapshot train không được mang sang.
- **Seed và số lần chạy**: mặc định `--trials 1`, seed lấy từ `range(3407, 10000, 10)`
  ([benchmark.py#L9](https://github.com/frhuaaa/BAG/blob/57a3c40e6bde0181a0ab45cec02b67080cdfd8f3/benchmark.py#L9),
  [load_config.py#L11](https://github.com/frhuaaa/BAG/blob/57a3c40e6bde0181a0ab45cec02b67080cdfd8f3/load_config.py#L11)).
  Paper không nói đã chạy bao nhiêu trial **[chưa xác minh]**.
- Lỗi nhỏ trong README: ví dụ ghi `--datasets 3` cho bitcoin_otc, nhưng theo bảng ID thì 3 là
  `email_dnc`, còn `bit_otc` là 6.

## 4. Kiểm tra các lỗi đã biết trong literature

- **Copy số của TADDY / đặt nhầm số Digg vào cột Bitcoin**: không áp dụng cho BAG, vì BAG không công
  bố số nào trên Bitcoin.
- Ghi chú phụ, phát hiện trong lúc tìm kiếm: **GeneralDyG (AAAI-25) Table 1** đặt dòng ADDGRAPH trên
  Bitcoin-Alpha là AUC 83.41 / 84.70 / 83.69. Đây đúng là bộ số Digg của paper AddGraph gốc
  (0.8341 / 0.8470 / 0.8369, Table 1). Bitcoin-OTC trong bảng đó là 86.00 / 84.98 / 84.77, không rõ
  lấy từ đâu. Nguồn: https://ojs.aaai.org/index.php/AAAI/article/download/35508/37663 (trang 22005;
  đã đọc từ PDF, layout text bị lệch dòng nên đã đối chiếu theo cột TADDY = 94.51).
- Cũng gặp trong lúc tìm kiếm: DyGADBench (KDD-26) chạy AddGraph trên cả hai dataset Bitcoin, 3 lần
  chạy mỗi cấu hình, nhưng dùng nhiều kiểu anomaly khác nhau và chỉ báo cáo số gộp
  (https://dl.acm.org/doi/10.1145/3770855.3817594). Có thể tách thành ticket riêng nếu cần thêm
  reference **[chưa xác minh: chưa đọc kỹ]**.

## 5. Hệ quả cho RQ1

- TADDY arXiv v2 Table 3 vẫn là reference số duy nhất cho AddGraph trên Bitcoin theo đúng protocol
  của dự án.
- BAG có thể được trích trong thesis như một ví dụ cho thấy kết quả DTDG phụ thuộc mạnh vào cách cắt
  snapshot. Bản thân paper BAG nói DTDG "requires adjustment of the number of snapshots for each
  dataset" (§5.1). BAG cũng chỉ ra rằng AUROC dễ quá lạc quan khi dữ liệu mất cân bằng (§5.1), đây là
  lý do để báo cáo thêm AUPRC bên cạnh AUC.

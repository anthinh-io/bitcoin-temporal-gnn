# EvolveGCN: ghi chú đọc

Ghi chú này là nguồn cho phần EvolveGCN trong báo cáo `docs/attention-temporal-gcn.md`. Mỗi khẳng định trong báo cáo có một dòng ở bảng bên dưới.

- **Bài:** Pareja và cộng sự, "EvolveGCN: Evolving Graph Convolutional Networks for Dynamic Graphs", AAAI 2020, bản arXiv:1902.10191v3, 18/11/2019.
- **PDF:** `papers/1902.10191v3.pdf`. Số trang là số trang PDF.
- **Nơi công bố:** trang 1 ghi "Copyright c 2020, Association for the Advancement of Artificial Intelligence".

## Đối tượng, bài toán và ý tưởng chính

| Khẳng định | Trích nguyên văn | Trang |
|---|---|---|
| Đối tượng là đồ thị thay đổi theo thời gian, cho dưới dạng một đồ thị ở mỗi bước thời gian. | "at time step t, the input data consists of the pair" (ma trận kề và đặc trưng node của bước t) | 2 |
| Cách làm phổ biến trước đó: học biểu diễn node rồi đưa qua RNN. | "Existing approaches typically resort to node embeddings and use a recurrent neural network (RNN, broadly speaking) to regulate the embeddings and learn the temporal dynamics." | 1 |
| Cách đó cần biết node trong toàn bộ khoảng thời gian. | "These methods require the knowledge of a node in the full time span (including both training and testing) and are less applicable to the frequent change of the node set." | 1 |
| Ý tưởng chính: dùng RNN để làm tiến hoá tham số của GCN. | "The proposed approach captures the dynamism of the graph sequence through using an RNN to evolve the GCN parameters." | 1 |
| Trọng tâm là bản thân mô hình, không phải biểu diễn node, nên node được phép thay đổi. | "This approach effectively performs model adaptation, which focuses on the model itself rather than the node embeddings. Hence, change of nodes poses no restriction." | 2 |
| Ba bài toán: dự đoán liên kết, phân loại cạnh, phân loại node. | "We evaluate the proposed approach on tasks including link prediction, edge classification, and node classification." | 1 |

## Kiến trúc và các bước

| Khẳng định | Trích nguyên văn | Trang |
|---|---|---|
| Mỗi bước thời gian có một GCN, nối với nhau qua RNN trên trọng số của từng lớp. | "each time step contains one GCN indexed by time"; Hình 1 | 3 |
| Mỗi lớp: cập nhật ma trận trọng số trước, rồi tích chập bằng ma trận mới. | Mã giả EGCU-H và EGCU-O: dòng 2 tính trọng số của bước t từ bước t − 1, dòng 3 gọi GCONV | 4 |
| EvolveGCN-H: trọng số là trạng thái ẩn của GRU, đầu vào là biểu diễn node. | "The input information naturally is the node embeddings" | 3 |
| EvolveGCN-O: trọng số là đầu ra của LSTM, không dùng biểu diễn node. | "In this version, node embeddings are not used at all." | 3 |
| Khi nào dùng phiên bản nào. | "When node features are informative, the -H version may be more effective"; "if the node features are not much informative but the graph structure plays a more vital role, the -O version focuses on the change of the structure and may be more effective" | 5 |

## Công thức và ký hiệu

Trang PDF 3–5. Báo cáo đánh số biểu diễn sau lớp l là Z^(l), nên đầu vào của lớp l là Z^(l−1); bài dùng H^(l) cho đầu vào và H^(l+1) cho đầu ra.

| Nội dung | Chỗ trong bài | Ký hiệu trong bài | Ký hiệu trong báo cáo |
|---|---|---|---|
| Phiên bản -H | mục 3.2, 3.4 | W_t^(l) = GRU(H_t^(l), W_{t−1}^(l)) | W_t^(l) = GRU(Z̄_t^(l−1), W_{t−1}^(l)) |
| Rút gọn biểu diễn node cho -H | mục 3.4, hàm summarize | summarize(H_t^(l), #col(W_{t−1}^(l)))^T | Z̄_t^(l−1) |
| Phiên bản -O | mục 3.2, 3.5 | W_t^(l) = LSTM(W_{t−1}^(l)) | như bài |
| Lớp GCN với trọng số mới | công thức 1 | H_t^(l+1) = GCONV(A_t, H_t^(l), W_t^(l)) | Z_t^(l) = GCN_1(Z_t^(l−1); W_t^(l)), chạy trên G^t |

## Dữ liệu và cách đánh giá

| Khẳng định | Trích nguyên văn | Trang |
|---|---|---|
| Thực nghiệm có Bitcoin-OTC và Bitcoin-Alpha. | "BC-OTC is a whotrusts-whom network of bitcoin users trading on the platform"; "BC-Alpha is created in the same manner as is BC-OTC" | 5 |
| Hai tập này dùng cho dự đoán liên kết và phân loại cạnh. | "Three data sets are used for experimentation for this task: BC-OTC, BC-Alpha, and Reddit." (phân loại cạnh); Bảng 2 có cột BC-OTC và BC-Alpha (dự đoán liên kết) | 6, 7 |

## Điểm mạnh, điểm yếu và khoảng trống

| Khẳng định | Trích nguyên văn | Trang |
|---|---|---|
| Mạnh: node không cần có mặt trong toàn bộ thời gian. | "it handles more flexibly dynamic data, because a node does not need to be present all time around" | 8 |
| Mạnh: phân loại cạnh trên cả hai mạng Bitcoin tốt hơn GCN và GCN-GRU. | "In all cases, the two EvolveGCN versions outperform GCN and GCN-GRU." | 7 |
| Yếu: dự đoán liên kết trên hai mạng Bitcoin kém các phương pháp dựa trên autoencoder. | "For BC-OTC and BC-Alpha, EvolveGCN also outperforms the two GCN related baselines, but it is inferior to DynGEM and dyngraph2vec." | 7 |
| Yếu: giảm chất lượng khi có sự kiện mới chưa từng học. | "Even dynamic models are not able to perform reliably, because the emerging event has not been learned." (mọi phương pháp, tập Elliptic) | 7 |
| Khoảng trống: không có trạng thái riêng của từng node theo thời gian, không chấm điểm bất thường cho Edge. | Nhận xét từ mục 3 và mục 4 của bài. | 3–7 |

## Lưu ý

- Không bài toán nào trong ba bài toán trên là phát hiện Edge anomaly bằng Injected anomaly. Đây là nhận xét khi đọc mục 4.2 của bài, bài không tự nêu điều này.
- Báo cáo không viết công thức bên trong của LSTM và của phép rút gọn biểu diễn node, chỉ mô tả bằng lời.

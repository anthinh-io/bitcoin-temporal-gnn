# StrGNN: ghi chú đọc

Ghi chú này là nguồn cho phần StrGNN trong báo cáo `docs/attention-temporal-gcn.md`. Mỗi khẳng định trong báo cáo có một dòng ở bảng bên dưới.

- **Bài:** Cai và cộng sự, "Structural Temporal Graph Neural Networks for Anomaly Detection in Dynamic Graphs", arXiv:2005.07427v2, 25/05/2020.
- **PDF:** `papers/2005.07427v2.pdf`. Số trang là số trang PDF.
- **Nơi công bố:** PDF chỉ ghi là bản arXiv. Báo cáo không ghi hội nghị nào.

## Đối tượng, bài toán và ý tưởng chính

| Khẳng định | Trích nguyên văn | Trang |
|---|---|---|
| Đối tượng là Edge trong đồ thị động. | "In this work, we focus on the anomalous edge detection in dynamic graphs." | 1 |
| Hạn chế của các phương pháp trước: tập trung vào biểu diễn node, bỏ qua thay đổi cấu trúc của đồ thị con. | "Previous network embedding based methods have been mostly focusing on learning good node representations, whereas largely ignoring the subgraph structural changes related to the target nodes in dynamic graphs." | 1 |
| Bất thường có thể là đối tượng (node), quan hệ (Edge) hoặc đồ thị con (dùng trong phần Cơ sở lý thuyết). | "identifying objects, relationships, or subgraphs, whose "behaviors" significantly deviate from underlying majority of the network" | 1 |
| Phải xét các đồ thị trước đó, không chỉ một thời điểm. | "The anomalous edges cannot be determined by the graph from a single timestamp. The detection procedure must take the previous graphs into consideration" | 2 |
| Ý tưởng chính: theo dõi thay đổi cấu trúc quanh Edge trong một cửa sổ thời gian rồi phân loại Edge. | "The key idea of our proposed method is to capture structural changes centered on the target edge in a given time window and determine the category (i.e., anomaly or normal) of the target edge based on the structural changes." | 2 |
| Ví dụ của bài: nếu vùng quanh Edge không có tương tác nào trước đó thì Edge mới đáng ngờ; nếu tương tác ngày càng nhiều thì Edge mới hợp lý. | "the interactions between nodes of the subgraph (i.e., gray nodes) become more frequent. Therefore, the target edge in Figure 1 (A) is reasonable to be a normal edge"; "there is no interactions between the neighbors of the subgraph from timestamp t - 3 to t - 1. Therefore, the target edge at timestamp t is more likely to be an anomalous edge" | 1 |
| Trích đồ thị con quanh Edge từ từng Snapshot. | "ESG extracts a h-hop enclosing subgraph centered on the target edge from each graph snapshot." | 2 |
| Dùng GCN và một phép gộp để có đặc trưng kích thước cố định. | "GSFE module leverages Graph Convolution Neural Network and pooling technologies to extract fixed-size feature from each subgraph." | 2 |
| SortPooling sắp node theo mức độ quan trọng và giữ K node đầu. | "sort the nodes in the enclosing subgraph based on their importance and select the feature from the top K nodes" | 4 |
| GRU nắm bắt yếu tố thời gian. | "TDN employs the Gated recurrent units (GRUs) to capture the temporal dependency for anomaly detection." | 2 |
| Không cần học biểu diễn riêng cho từng node, nên ít nhạy với node mới. | "node embedding is not required to learn and StrGNN is not sensitive to the edge and vertex changes (such as new nodes) in the dynamic graphs" | 2 |

## Kiến trúc và các bước

| Khẳng định | Trích nguyên văn | Trang |
|---|---|---|
| Ba thành phần: trích đồ thị con, trích đặc trưng, phát hiện theo thời gian. | "ESG (Enclosing Subgraph Generation), GSFE (Graph Structural Feature Extraction), and TDN (Temporal Detection Network)" | 2 |
| Đồ thị con gồm các node cách một trong hai đầu không quá h bước, lấy ở thời điểm hiện tại và w thời điểm trước. | Định nghĩa 1 và 2 (diễn lại): d(i, x) ≤ h hoặc d(i, y) ≤ h, với t − w ≤ i ≤ t | 3 |
| Node được gán nhãn theo khoảng cách tới hai đầu của Edge. | "1) which edge is the target edge in the current subgraph, and 2) the contribution of each node in identifying the category of each edge"; công thức 1 | 3 |
| Trạng thái cuối của GRU đi qua mạng kết nối đầy đủ để phân loại Edge. | "is employed to analyze the category of the target edge"; "is a fully connected network" | 4 |
| Huấn luyện trọn khối từ đầu tới cuối. | "the whole process of StrGNN can be trained end-to-end" | 2 |
| GRU không có attention (điểm khác AddGraph). | Công thức 4–7 là GRU chuẩn, đầu vào là đặc trưng của đồ thị con. | 4 |

## Công thức và ký hiệu

Báo cáo đổi một số ký hiệu để không trùng nhau. Số công thức là số trong bài, trang PDF 3–4.

| Nội dung | Công thức trong bài | Ký hiệu trong bài | Ký hiệu trong báo cáo |
|---|---|---|---|
| Nhãn của node | 1 | f(i, x_t, y_t), d(i, x^t), d_sum, w | ℓ(n), δ_i(n), δ(n), ω |
| Lớp GCN trên đồ thị con | 2 | G(X, A) | Z^s, gọi bằng tên kỹ thuật |
| Mức quan trọng của node trong SortPooling | 3 (một lớp GCN với đầu ra một chiều) | S(H_i, A), K | κ^s = GCN_1(Z^s), M |
| GRU | 4–7 | Ĥ_t, h_t | Ẑ^s, h^s |
| Hàm mất mát cross entropy | 8 | y^t, g(h_t) | y, ŷ = MLP(h^t) |

Các chỗ báo cáo diễn giải thêm:

- Công thức 1 in d_sum / 2. Báo cáo viết phép làm tròn xuống, vì nhãn được đổi thành vector one-hot nên phải là số nguyên, và công thức có thêm phần dư d_sum % 2.
- Công thức 7 in h_t = z_t ∘ h_{t−1} + (1 − z_t) ∘ h'_t, ngược vai trò cổng cập nhật so với công thức GRU trong báo cáo. Hai dạng tương đương khi đổi z_t thành 1 − z_t, nên báo cáo chỉ gọi tên GRU.
- Bài chỉ ghi y^t là "the category of edge". Quy ước 1 là bất thường là của báo cáo.
- Edge bất thường để huấn luyện: "we replace one of the nodes, say x_a with a randomly sampled node x' in the graph" (trang 4).

## Dữ liệu và cách đánh giá

| Khẳng định | Trích nguyên văn | Trang |
|---|---|---|
| Thực nghiệm có Bitcoin-Alpha và Bitcoin-OTC. | "The Bitcoin-alpha and Bitcoin-otc [...] datasets are collected from two Bitcoin platform named Alpha and OTC, respectively." | 4 |
| NetWalk là một mốc so sánh. | "We compare StrGNN with four network embedding based baselines." Bốn mốc: DeepWalk, Node2Vec, Spectral Clustering, NetWalk. | 5 |
| Tiêm 1%, 5%, 10% Injected anomaly vào tập kiểm tra theo NetWalk. | "Since the anomalous edges do not exist in the six benchmark datasets, we follow the approach used in [Yu et al., 2018] to inject 1%, 5%, 10% anomalous edges in the test dataset" | 5 |
| Nửa đầu số Edge để huấn luyện, phần còn lại để kiểm tra. | "We use the first 50% edges as the training dataset, and the rest as the test dataset." | 5 |

## Số NetWalk và StrGNN trên Bitcoin

Bảng 2 của bài, trang PDF 6, AUC:

| Phương pháp | Alpha 1% | Alpha 5% | Alpha 10% | OTC 1% | OTC 5% | OTC 10% |
|---|---|---|---|---|---|---|
| NetWalk | 0,8385 | 0,8357 | 0,8350 | 0,7785 | 0,7694 | 0,7534 |
| StrGNN | 0,8574 | 0,8667 | 0,8627 | 0,9012 | 0,8775 | 0,8836 |

Bài không nêu kích thước Snapshot, số lần chạy hay độ lệch chuẩn cho bảng này.

## Điểm mạnh, điểm yếu và khoảng trống

| Khẳng định | Trích nguyên văn | Trang |
|---|---|---|
| Mạnh: hơn cả bốn mốc trên sáu tập dữ liệu. | "StrGNN outperforms all four baseline methods on all the benchmark datasets" | 5 |
| Mạnh: được thử trên mạng doanh nghiệp thật với các cuộc tấn công do người thí nghiệm thực hiện ("by executing 9 different types of attacks"), ngoài Injected anomaly. | "we apply it to detect malware attacks in the enterprise environment"; "82 attack records"; AUC 0,99 ở Bảng 3 | 6 |
| Yếu: mở rộng đồ thị con tốn thêm nhiều chi phí mà kết quả gần như không đổi. | "StrGNN with 2-hop or 3-hop subgraph achieves similar performance as 1-hop but requiring way more computational cost." | 5 |
| Yếu: phải trích một đồ thị con cho từng Edge ở từng Snapshot của cửa sổ. | Nhận xét từ "ESG extracts a h-hop enclosing subgraph centered on the target edge from each graph snapshot." Bài không báo cáo thời gian chạy. | 2 |
| Khoảng trống: không có attention, và không có phép thử riêng cho đóng góp của GRU. | Nhận xét khi đọc mục 4: bài chỉ khảo sát h, w và tỉ lệ huấn luyện. | 5–6 |

## Lưu ý

- AddGraph không nằm trong bốn mốc so sánh.
- Trang 5 có một câu cụt: "framework, using an extended temporal GCN with an attention-based GRU." Câu này không có tên mô hình và không có trích dẫn, nên báo cáo không dùng.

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

## Dữ liệu và cách đánh giá

| Khẳng định | Trích nguyên văn | Trang |
|---|---|---|
| Thực nghiệm có Bitcoin-Alpha và Bitcoin-OTC. | "The Bitcoin-alpha and Bitcoin-otc [...] datasets are collected from two Bitcoin platform named Alpha and OTC, respectively." | 4 |
| NetWalk là một mốc so sánh. | "We compare StrGNN with four network embedding based baselines." Bốn mốc: DeepWalk, Node2Vec, Spectral Clustering, NetWalk. | 5 |
| Tiêm 1%, 5%, 10% Injected anomaly vào tập kiểm tra theo NetWalk. | "Since the anomalous edges do not exist in the six benchmark datasets, we follow the approach used in [Yu et al., 2018] to inject 1%, 5%, 10% anomalous edges in the test dataset" | 5 |

## Lưu ý

- AddGraph không nằm trong bốn mốc so sánh.
- Trang 5 có một câu cụt: "framework, using an extended temporal GCN with an attention-based GRU." Câu này không có tên mô hình và không có trích dẫn, nên báo cáo không dùng.

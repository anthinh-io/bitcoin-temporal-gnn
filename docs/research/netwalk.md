# NetWalk: ghi chú đọc

Ghi chú này là nguồn cho phần NetWalk trong báo cáo `docs/attention-temporal-gcn.md`. Mỗi khẳng định trong báo cáo có một dòng ở bảng bên dưới.

- **Bài:** Yu và cộng sự, "NetWalk: A Flexible Deep Embedding Approach for Anomaly Detection in Dynamic Networks", KDD 2018, https://doi.org/10.1145/3219819.3220024.
- **PDF:** `papers/3219819.3220024.pdf`. Số trang là số trang in trên bài (2672–2681).

## Đối tượng, bài toán và ý tưởng chính

| Khẳng định | Trích nguyên văn | Trang |
|---|---|---|
| Đối tượng là node và Edge bất thường trong mạng thay đổi theo thời gian, phát hiện theo thời gian thực. | "it is crucial to detect structural anomalies, such as vertices and edges whose "behaviors" deviate from underlying majority of the network, in a real-time fashion" | 2672 |
| Bất thường có thể là node, Edge hoặc nhóm node (dùng trong phần Cơ sở lý thuyết). | "Our goal is to detect anomalous vertices, edges and communities (group of vertices) at any given time-stamp t" | 2673 |
| Hạn chế của các phương pháp trước: biểu diễn node không cập nhật được khi mạng thay đổi. | "existing methods for network embedding can not update the representation dynamically as new vertices or edges keep feeding" | 2673 |
| Học biểu diễn node từ các bước đi ngẫu nhiên. | "we decompose the network into a set of network walks each of which contains a list of vertices selected by a random walk" | 2674 |
| Dùng autoencoder: các node trên cùng một bước đi có biểu diễn gần nhau, và đầu vào phải được khôi phục lại. | "jointly minimizes the pairwise distance of vertex representations of each walk derived from the dynamic networks, and the deep autoencoder reconstruction error serving as a global regularization" | 2672 |
| Biểu diễn được cập nhật khi mạng thay đổi. | "learning network representations which can be updated dynamically as the network evolves" | 2672 |
| Phát hiện bất thường bằng phân cụm. | "a clustering-based technique is employed to incrementally and dynamically detect network anomalies" | 2672 |
| Anomaly score là khoảng cách tới tâm cụm gần nhất. | "The anomaly score for each point is reported as its closest distance to any cluster centers." | 2677 |

## Kiến trúc và các bước

| Khẳng định | Trích nguyên văn | Trang |
|---|---|---|
| Sinh các bước đi ngẫu nhiên có độ dài cố định từ mỗi node. | "a collection of l-hop walks starting from vertex"; Bảng 1: "number of network walks per vertex" | 2674 |
| Biểu diễn Edge là tích từng phần tử của biểu diễn hai node. | "we use the Hadamard operator which has shown good performance in edge encoding" | 2676 |
| Giữ cho mỗi node một danh sách nhỏ các node lân cận được chọn ngẫu nhiên. | "we design a reservoir-based algorithm to maintain a compact record which consists of a set of "neighbors" for each vertex, and the walks are updated based on the reservoir for each vertex" | 2676 |
| Không phải lưu toàn bộ mạng. | "does not require to store the entire network" | 2674 |
| Khi có Edge mới, sinh thêm các bước đi có chứa Edge đó và huấn luyện tiếp. | "We will then continue to train the model with the updated network walk set in a warm-start fashion." | 2677 |
| Tâm cụm được cập nhật khi có Edge mới. | "When new edges stream in, we need to update cluster centers accordingly." | 2677 |

## Công thức và ký hiệu

Báo cáo đổi một số ký hiệu để không trùng nhau. Số công thức là số trong bài.

| Nội dung | Chỗ trong bài | Ký hiệu trong bài | Ký hiệu trong báo cáo |
|---|---|---|---|
| Kéo các node trên cùng một bước đi lại gần nhau | công thức 4, trang 2675 | J_Clique, f^(n_l/2)(x_p) | J_walk, z_n |
| Sai số khôi phục | công thức 3, trang 2674 | J_AE, f^(n_l)(x_p), x_p | J_rec, ô_n, o_n |
| Hàm mất mát đầy đủ | công thức 6, trang 2675 | hệ số γ/2, β, λ/2 | η_1, η_2, η_3 |
| Biểu diễn Edge | mục 3.3, trang 2676 | f(v) ∘ f(u) | z_ij = z_i ⊙ z_j |
| Anomaly score | mục 4, trang 2677 | ‖c − f(·)‖_2, khoảng cách tới tâm cụm gần nhất | min trên ν ∈ C của ‖z_ij − ν‖_2 |

Báo cáo gộp hệ số 1/2 của sai số khôi phục vào J_rec, và mô tả hai thành phần còn lại (độ thưa theo công thức 5, độ lớn của trọng số) bằng lời.

## Vai trò trong cách đánh giá

| Khẳng định | Trích nguyên văn | Trang |
|---|---|---|
| Không có nhãn thật nên phải tiêm Injected anomaly. | "Due to the challenges in collecting data with ground-truth anomalies, we use anomaly injection method to create the anomalous edges [7]." | 2678 |
| Tỉ lệ tiêm là 1%, 5%, 10%. | "The testing edges of all datasets are injected 1%, 5% and 10% anomalies, respectively." | 2679 |
| AddGraph dùng NetWalk làm mốc so sánh và làm theo cách tiêm này. | "we follow the approach used in [Yu et al., 2018] to inject anomalous edges into two datasets"; "We compare AddGraph with three anomaly detection methods", trong đó có NetWalk | AddGraph, 4423 (`papers/0614.pdf`) |
| StrGNN dùng NetWalk làm mốc so sánh và làm theo cách tiêm này. | Xem `strgnn.md`, phần "Dữ liệu và cách đánh giá". | StrGNN, PDF 5 |

## Điểm mạnh, điểm yếu và khoảng trống

| Khẳng định | Trích nguyên văn | Trang |
|---|---|---|
| Mạnh: sinh bước đi nhanh hơn bản lưu toàn bộ mạng, AUC không giảm (chỉ đo trên UCI Messages với 5% bất thường). | "the average AUC score of NetWalk is 0.7329 which is higher than NetWalks (0.7307)"; "the walk generation time of NetWalks is 5.0 to 10.2 times longer than NetWalk" | 2679 |
| Mạnh: AUC cao hơn mọi mốc trên bốn tập dữ liệu. | "NetWalk obtains a higher AUC than other baselines on all datasets" | 2679 |
| Yếu: không phân biệt được bất thường với khởi đầu của một cụm mới. | "1) the vertex or edge corresponds to an anomaly; 2) the vertex or edge marks the start of a new cluster in the network stream. It is difficult to distinguish these two cases unless we receive more streaming data afterwards." | 2677 |
| Yếu: bước đi dài làm giảm AUC vì buộc mọi node trên bước đi giống nhau. | "which is too restrictive for longer walks" | 2680 |
| Khoảng trống: học biểu diễn và chấm điểm là hai bước rời nhau. | "two-phases clustering" (AddGraph nói về NetWalk, `papers/0614.pdf`) | AddGraph, 4421 |
| Khoảng trống: chưa nắm bắt hành vi dài hạn và ngắn hạn của node. | "they cannot capture the long-term and short-term patterns of nodes" (AddGraph nói về CAD và NetWalk) | AddGraph, 4420 |

## Lưu ý

- NetWalk dẫn cách tiêm từ tài liệu [7] của bài. Báo cáo gọi đây là quy trình "theo NetWalk" vì AddGraph và StrGNN đều trích NetWalk cho bước này.
- Thực nghiệm của bài dùng UCI Messages, arXiv hep-th, Digg và DBLP (trang 2678), không có Bitcoin-Alpha/OTC.

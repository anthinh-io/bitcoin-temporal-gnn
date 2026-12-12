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

## Dữ liệu và cách đánh giá

| Khẳng định | Trích nguyên văn | Trang |
|---|---|---|
| Thực nghiệm có Bitcoin-OTC và Bitcoin-Alpha. | "BC-OTC is a whotrusts-whom network of bitcoin users trading on the platform"; "BC-Alpha is created in the same manner as is BC-OTC" | 5 |
| Hai tập này dùng cho dự đoán liên kết và phân loại cạnh. | "Three data sets are used for experimentation for this task: BC-OTC, BC-Alpha, and Reddit." (phân loại cạnh); Bảng 2 có cột BC-OTC và BC-Alpha (dự đoán liên kết) | 6, 7 |

## Lưu ý

- Không bài toán nào trong ba bài toán trên là phát hiện Edge anomaly bằng Injected anomaly. Đây là nhận xét khi đọc mục 4.2 của bài, bài không tự nêu điều này.
- Bài có hai phiên bản, EvolveGCN-H và EvolveGCN-O (trang 3 và 4), chưa đưa vào báo cáo.

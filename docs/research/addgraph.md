# AddGraph: ghi chú đọc

Ghi chú này là nguồn cho phần AddGraph ở mục Công trình liên quan và cho công thức ở mục Phương pháp trong báo cáo `docs/attention-temporal-gcn.md`. Mỗi khẳng định trong báo cáo có một dòng ở bảng bên dưới.

- **Bài:** Zheng và cộng sự, "AddGraph: Anomaly Detection in Dynamic Graph Using Attention-based Temporal GCN", IJCAI-19.
- **PDF:** `papers/0614.pdf`. Số trang là số trang in trên bài (4419–4425).

## Đối tượng, bài toán và ý tưởng chính

| Khẳng định | Trích nguyên văn | Trang |
|---|---|---|
| Đối tượng là Edge anomaly trong đồ thị động. | "The goal of this paper is to detect anomalous edges" | 4421 |
| Động cơ: các phương pháp trước chưa nắm bắt được cả hành vi dài hạn lẫn ngắn hạn của node. | "they cannot capture the long-term and short-term patterns of nodes" (nói về CAD và NetWalk) | 4420 |
| Ý tưởng chính: kết hợp trạng thái ẩn cho hành vi dài hạn với thông tin cửa sổ cho hành vi ngắn hạn. | "using an extended temporal GCN with an attention-based GRU, which can combines the hidden states for long-term behavior patterns and the window information containing the short-term patterns of the nodes" | 4420 |
| Học biểu diễn và chấm điểm trong một mô hình, thay vì hai bước rồi phân cụm. | "we build an end-to-end semi-supervised learning model to detect anomalous edges rather than two-phases clustering" | 4421 |
| Không dùng nhãn bất thường, giả định Edge lúc huấn luyện là bình thường. | "We do not need the labelled data for anomaly in the training phase, but assume that all edges in sets at the initial timestamps are normal" | 4421 |

## Dữ liệu và khoảng trống

| Khẳng định | Trích nguyên văn | Trang |
|---|---|---|
| Chỉ thử trên UCI Message và Digg, không có Bitcoin. | "We evaluate our framework on two datasets and the details of these two datasets are shown in Table 2." (Bảng 2: UCI Message, Digg) | 4423 |
| UCI Message là mạng tin nhắn giữa các sinh viên. | "UCI Message is a directed network containing messages among an online community at University of California, Irvine." Chi tiết "sinh viên" lấy từ bài NetWalk: "an online community of students at the University of California, Irvine". | 4423; NetWalk, 2678 |
| Digg là mạng trả lời bình luận trên trang tin tức. | "Digg is a response network of Digg, a social news site." | 4423 |
| Dùng NetWalk làm mốc so sánh. | "We compare AddGraph with three anomaly detection methods." Ba mốc: GOutlier, CM-Sketch, NetWalk. | 4423 |
| Làm theo cách tiêm của NetWalk. | "we follow the approach used in [Yu et al., 2018] to inject anomalous edges into two datasets" | 4423 |
| Bài cho rằng attention giúp mô hình nhận ra thay đổi trong cửa sổ. | "The attention mechanism enables our framework to notice the changes of nodes during the window period." | 4424 |
| Không có phép thử riêng cho đóng góp của attention: phần khảo sát chỉ đổi số lớp, số chiều và tỉ lệ huấn luyện. | "including L for the total number of layers in GCN, d for the size of dimension of hidden state, and the training ratio of the entire dataset" | 4424 |
| Kết quả có thể giảm khi xuất hiện nhiều node mới. | "The decline on the last snapshot may be due to the fact that too many new nodes emerge in the test phase, which are not processed before." | 4424 |

## Số AddGraph trên Bitcoin do bài khác công bố

Bài TADDY (Liu và cộng sự, arXiv:2106.09876v2, `papers/2106.09876v2.pdf`), Bảng 3, trang PDF 10, dòng AddGraph, AUC:

| Tập dữ liệu | 1% | 5% | 10% |
|---|---|---|---|
| Bitcoin-Alpha | 0,8665 | 0,8403 | 0,8498 |
| Bitcoin-OTC | 0,8352 | 0,8455 | 0,8592 |

Bài TADDY không nêu bản cài đặt, số seed hay số epoch đã dùng cho dòng này (phần thiết lập thực nghiệm, mục 5.1 của bài). Bài có nêu kích thước Snapshot: 2.000 Edge cho Bitcoin-Alpha và 1.000 Edge cho Bitcoin-OTC, ngược với thực nghiệm của báo cáo.

## Công thức và ký hiệu

Báo cáo đổi một số ký hiệu để không trùng nhau. Số công thức là số trong bài, trang 4421–4422.

| Nội dung | Công thức trong bài | Ký hiệu trong bài | Ký hiệu trong báo cáo |
|---|---|---|---|
| GCN trên trạng thái của Snapshot trước | 1 (chi tiết 2–4, là GCN chuẩn với ReLU) | Current^t | C^t |
| Contextual attention | 5–10 | r, Q_h, short, Short^t | q, Q, s, S^t |
| GRU | 11 (chi tiết 12–15, là GRU chuẩn có bias ở hai cổng) | P^t, R^t | p^t, r^t (chỉ ở công thức chuẩn) |
| Anomaly score | 16 | f(i, j, w), có nhân trọng số w của Edge | f(i, j, t), với w = 1 |
| Lấy Negative sample theo bậc | mục 3.3 | d_i / (d_i + d_j) | deg(i) / (deg(i) + deg(j)) |
| Margin loss | 17 | L^t | L^t |
| Loss đầy đủ và L2 | 18, 19 | L_reg | tổng bình phương mọi tham số trong Θ |

Hai chỗ in sai trong bài, báo cáo dùng dạng đúng:

- Dưới công thức 16, sigmoid được in là 1/(1 + e^x). Hàm này giảm theo x, trái với ý nghĩa của điểm bất thường. Dạng đúng là 1/(1 + e^(−x)).
- Dòng 10 của Algorithm 1 in dấu cộng trước điểm của Negative sample. Công thức 17 và phần giải thích ngay sau đó dùng dấu trừ.

Hai chi tiết bài không nêu rõ, báo cáo ghi theo cách đã chạy:

- Cửa sổ của contextual attention ở các Snapshot đầu tiên: các vị trí còn thiếu được điền bằng H^0.
- Bậc dùng khi lấy Negative sample: đếm trong Snapshot đang xét.

## So mô hình đã chạy với bài

Bảng này là nguồn cho các ô "Ghi chú cài đặt" trong báo cáo. "Không nêu" nghĩa là không tìm thấy trong bài.

| Điểm | Bài AddGraph | Mô hình đã chạy | Loại |
|---|---|---|---|
| Cắt Snapshot | "the snapshot size is set to 1,000 and 6,000 for UCI Message and Digg respectively" (trang 4423) | Số Edge cố định, 1.000 và 2.000 | Không nêu đơn vị |
| Trạng thái ban đầu H^0 | "We randomly generate an initial vector for each node as its content feature." (trang 4423) | Đều trong [−0,1; 0,1], cố định, không học | Không nêu đủ |
| Dropout | "The dropout rate is 0.2" (trang 4423); phần đồ thị động: "The rest parameters are with the same values as above" (trang 4424) | 0 | Khác |
| Số lớp GCN, số chiều | "The number of GCN layers is set to 3", 100 chiều cho UCI Message (trang 4423) | 3 và 100 | Giống |
| Cửa sổ ω | Là tham số của Algorithm 1, không có giá trị | 3 | Không nêu |
| Các vị trí còn thiếu của cửa sổ | Không nêu | Điền bằng H^0 | Không nêu |
| GRU | Công thức 11–15 (trang 4422) | Như bài | Giống |
| Gradient giữa các Snapshot | Không nêu | Không truyền ngược qua Snapshot | Không nêu |
| Trọng số của Edge | "For unweighted graphs, w is always 1" (trang 4421) | 1 | Giống |
| Xác suất thay node | d_i / (d_i + d_j) (trang 4422) | Như bài, bậc đếm trong Snapshot | Giống, cách đếm bậc không nêu |
| Node thay thế và loại mẫu trùng | Không nêu cách chọn; công thức 17 chỉ ghi Negative sample không thuộc Snapshot | Đều trong các node đã xuất hiện; loại cặp trùng Edge thật từ đầu chuỗi đến Snapshot đang xét | Cách chọn: không nêu. Loại mẫu trùng: chặt hơn bài |
| Thuật toán tối ưu | Chỉ nêu tốc độ học 0,001 (trang 4423) | Adam, một bước mỗi Snapshot | Không nêu |
| Điều kiện dừng | "until Convergence" (Algorithm 1, trang 4421), không nêu tiêu chí | 100 epoch | Khác |
| Loại cặp khi kiểm tra | "The sampled edge pair is discarded if f(i, j, w) > f(i', j', w)" (trang 4422) | Như bài, chỉ ở giai đoạn kiểm tra | Giống |
| Thứ tự chấm điểm và cập nhật khi kiểm tra | "we maintain the model incrementally as each snapshot at timestamp t arrives" (trang 4423) | Chấm trước, cập nhật sau | Không nêu chi tiết |

Bài không ghi đơn vị của kích thước Snapshot. Báo cáo hiểu là số Edge. Phép tính từ Bảng 2 (trang 4423) và Hình 2 (trang 4424) chỉ ủng hộ cách hiểu này một phần:

- Digg: 85.155 Edge, nửa sau cộng 5% Injected anomaly, chia cho 6.000 được khoảng 7,5. Hình có 7 Snapshot.
- UCI Message: 13.838 Edge, tính tương tự với 1.000 được khoảng 7,3. Hình chỉ có 6 Snapshot.

## Lưu ý

- "Không có phép thử riêng cho attention" là nhận xét khi đọc toàn bộ mục 4 của bài, bài không tự nêu điều này. Thí nghiệm trên đồ thị không có thời gian dùng "a simplified version without window information" (trang 4423), nhưng không so với bản đầy đủ trên cùng một thiết lập.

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

## Điểm mạnh và điểm yếu

| Khẳng định | Trích nguyên văn | Trang |
|---|---|---|
| Mạnh: hơn các mốc trên gần như mọi Snapshot. | "AddGraph beats baselines on almost all snapshots except the last one in Digg" | 4424 |
| Mạnh: học biểu diễn và chấm điểm trong một mô hình. | Xem "end-to-end semi-supervised learning model" ở trên. | 4421 |
| Yếu: nhiều lớp GCN đưa vào thông tin không cần thiết. | "When there are too many layers, GCN may capture useless information of remote neighbors, which reduces the accuracy of the framework." | 4424 |
| Yếu: chỉ được đánh giá bằng Injected anomaly. | "the ground-truth for the test phase is difficult to obtain" | 4423 |
| Không nêu số lần chạy hay độ lệch chuẩn. | Nhận xét khi đọc mục 4 của bài. | 4423–4425 |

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

Bảng này là nguồn cho bảng "Khác biệt so với bài AddGraph" trong báo cáo, và giữ cả những điểm báo cáo không đưa vào bảng. "Không nêu" nghĩa là không tìm thấy trong bài.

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

## Lý do của từng lựa chọn

Báo cáo chỉ giữ lý do của những điểm có trong bảng khác biệt.

- **Cắt Snapshot theo số Edge:** mức hoạt động của hai mạng Bitcoin rất không đều. Trên Bitcoin-Alpha, tháng 6/2011 có 2.424 Rating, cả năm 2015 có 362. Kích thước 1.000 và 2.000 lấy theo mã nguồn của TADDY.
- **H^0 cố định:** nếu H^0 được học, node chỉ có ở tập kiểm tra sẽ có vector chưa từng được học. H^0 không phải tham số được học, nên không nằm trong phần điều chuẩn L2, như trong bài.
- **Dropout 0:** với tỉ lệ 0,2, mô hình dựa vào nhiễu do dropout để tách Edge thật khỏi Negative sample. Tín hiệu đó mất khi tắt dropout lúc kiểm tra. Bằng chứng chi tiết có một seed.
- **Hàm kích hoạt:** ReLU sau mọi lớp GCN, kể cả lớp cuối, như bài.
- **Cửa sổ 3:** cần ít nhất 2 Snapshot để có gì mà chọn lọc; tập huấn luyện Bitcoin-OTC chỉ có 5 Snapshot. Giá trị 3 không được tinh chỉnh. Vị trí thiếu điền bằng H^0 để công thức dùng được từ Snapshot đầu.
- **GRU:** chỉ hai cổng có bias, như bài.
- **Không lần ngược qua Snapshot:** mỗi Snapshot có một lần cập nhật riêng, và chi phí mỗi bước không tăng theo độ dài chuỗi.
- **Trọng số của Edge bằng 1:** Rating có điểm, nhưng Edge anomaly được định nghĩa theo cấu trúc, không theo mức độ tin cậy.
- **Thay đầu có bậc cao:** một nửa số người dùng nhận không quá 2 Rating, người nhận nhiều nhất có hàng trăm. Thay đầu có bậc cao giữ lại đầu ít Edge, nên node ít hoạt động cũng có mặt trong Negative sample.
- **Node thay thế lấy trong các node đã xuất hiện:** node chưa xuất hiện chỉ có trạng thái ban đầu nên có thể bị nhận ra quá dễ.
- **Loại mẫu trùng với mọi Snapshot trước:** một quan hệ từng có thật không nên làm ví dụ đối chiếu. Mẫu trùng được chọn lại node thay thế.
- **Adam:** tự điều chỉnh bước cập nhật cho từng tham số; một lần cập nhật mỗi Snapshot.
- **Dừng ở 100 epoch:** để các lần chạy so sánh được với nhau; không có tập riêng để chọn thời điểm dừng.
- **Loại cặp chỉ khi kiểm tra:** tập huấn luyện được giả định là sạch.
- **Chấm trước, cập nhật sau:** điểm của một Edge không bị ảnh hưởng bởi việc đã học từ chính Edge đó. Nhãn của Injected anomaly chỉ dùng để đo kết quả.

## Lưu ý

- "Không có phép thử riêng cho attention" là nhận xét khi đọc toàn bộ mục 4 của bài, bài không tự nêu điều này. Thí nghiệm trên đồ thị không có thời gian dùng "a simplified version without window information" (trang 4423), nhưng không so với bản đầy đủ trên cùng một thiết lập.

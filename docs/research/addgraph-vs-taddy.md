# AddGraph ↔ TADDY: bản đồ đối chiếu

## Mục tiêu
Trả lời: AddGraph (`papers/0614.pdf`, IJCAI-19) và TADDY (`papers/2106.09876v2.pdf`) có mối liên hệ như thế nào?

## Phạm vi
- Trong: trích dẫn, bài toán, dạng dữ liệu và giao thức (snapshot, tiêm bất thường, chia tập), kiến trúc và cơ chế thời gian, hàm mất mát và lấy mẫu âm, dữ liệu/thước đo, AddGraph trong vai baseline của TADDY.
- Ngoài: không bàn lại notebook tái hiện AddGraph, dropout.
- Không: sửa notebook, commit, Colab, GitHub.

## Câu hỏi và nguồn
| # | Câu hỏi | Nguồn | Cách lấy (pdftotext / pdftoppm) | Trạng thái |
|---|---------|-------|---------------------------------|------------|
| Q1 | TADDY trích AddGraph ở đâu, mô tả và phê bình AddGraph thế nào? | TADDY: Introduction, Related Work, Baselines, References | pdftotext | xong |
| Q2 | Bài toán và thiết lập (không giám sát, tập huấn luyện coi là bình thường) giống/khác nhau thế nào? | Abstract, Problem Definition cả hai | pdftotext | xong |
| Q3 | Giao thức dữ liệu: cắt snapshot, tiêm bất thường, chia train/test | AddGraph: Experiments; TADDY §5.1 | pdftotext | xong |
| Q4 | Kiến trúc và cơ chế thời gian (GCN + GRU-attention vs Transformer; đặc trưng nút) | Hình kiến trúc cả hai | pdftoppm | xong |
| Q5 | Hàm mất mát, lấy mẫu âm, cách tính điểm bất thường | AddGraph: phần huấn luyện; TADDY §4.4 | pdftotext | xong |
| Q6 | Dữ liệu và thước đo chung? | Bảng dataset, bảng kết quả cả hai | pdftoppm | xong: chung UCI, Digg, AUC |
| Q7 | Số AUC của AddGraph trong TADDY Table 3 có khớp bảng gốc của AddGraph không? | AddGraph bảng kết quả; TADDY Table 3 | pdftoppm | xong: khớp từng chữ số với Table 1 bản không thời gian |

## Bằng chứng

Số trang theo file PDF. AddGraph tr. 1–7 tương ứng trang kỷ yếu 4419–4425. [Bài viết] là điều bài báo viết; [Suy luận] là nhận định của người đối chiếu.

### Q1: Trích dẫn
- [Bài viết] TADDY trích AddGraph là [10] (L. Zheng et al., IJCAI 2019; tr. 12) ở năm chỗ:
  - Phần mở đầu xếp AddGraph vào nhóm deep learning end-to-end (tr. 1).
  - Phần mở đầu phê bình AddGraph ở hai điểm (tr. 2): AddGraph dùng "random initialized features" cho nút nên không biểu diễn được vai trò cấu trúc hay thời gian; AddGraph dùng GCN cho không gian rồi GRU cho thời gian, tách hai loại thông tin nên "missing the coupled spatial-temporal features".
  - Related Work mô tả AddGraph là "GCN … structural features extractor, and a GRU-attention module … short-term and long-term" (tr. 2 §2.1).
  - AddGraph nằm trong danh sách baseline (tr. 9 §5.1.2).
  - TADDY tiền xử lý dữ liệu "following previous works [9], [10]" (tr. 8 §5.1.1).
- [Bài viết] AddGraph (2019) ra trước TADDY nên không thể trích TADDY. AddGraph trích NetWalk và dùng NetWalk làm baseline (tr. 2, 3, 5).

### Q2: Bài toán và thiết lập
- [Bài viết] Hai bài cùng bài toán: cho mỗi cạnh e ∈ E_t trên chuỗi snapshot G = {G_t}, tính điểm bất thường f(e) (AddGraph tr. 3 §3.1; TADDY tr. 3 §3, Định nghĩa 1–2). Định nghĩa của TADDY gần như chép lại AddGraph, kể cả lỗi chính tả "graph steam".
- [Bài viết] Hai bài cùng giả định: không dùng nhãn khi huấn luyện, coi mọi cạnh trong giai đoạn huấn luyện là bình thường, nhãn chỉ dùng khi kiểm tra (AddGraph tr. 3; TADDY tr. 3–4).
- [Bài viết] Cách gọi khác nhau: AddGraph tự gọi là "semi-supervised" (tr. 1–2), còn TADDY gọi thiết lập này là "unsupervised … following the previous works [9], [10], [13]" (tr. 3).
- [Bài viết] AddGraph có trọng số cạnh w (f nhân với w, tr. 4 Eq. 16). TADDY dùng ma trận kề nhị phân (tr. 3).

### Q3: Giao thức dữ liệu
- [Bài viết] Cả hai chia 50% đầu làm tập huấn luyện, 50% sau làm tập kiểm tra. Cả hai tiêm bất thường theo cách của NetWalk, tỉ lệ 1%, 5%, 10% (AddGraph tr. 5; TADDY tr. 8–9).
- [Bài viết] Kích thước snapshot của TADDY trùng AddGraph trên hai tập chung: UCI 1.000 cạnh, Digg 6.000 cạnh (AddGraph tr. 5; TADDY tr. 9 §5.1.4).
- [Bài viết] Khác biệt về thời điểm tiêm bất thường:
  - AddGraph: "After anomaly injection with proportion of 5%, we split the training data and test data into snapshots" (tr. 5), tức tiêm trước rồi mới cắt snapshot.
  - TADDY: với mỗi snapshot kiểm tra G_t, tiêm p_A · m_t cạnh bất thường (tr. 9), tức tiêm theo từng snapshot.
- [Bài viết] AddGraph có hai bộ thí nghiệm:
  - "graphs without timestamps": bản rút gọn không có thông tin cửa sổ, tỉ lệ 1%/5%/10%, kết quả ở Table 1 (tr. 5).
  - "dynamic graphs": chỉ chạy tỉ lệ 5%, kết quả AUC theo từng snapshot vẽ trong Figure 2 (tr. 5–6).
- [Bài viết] Trong thí nghiệm động, AddGraph cập nhật mô hình dần ở pha kiểm tra: "maintain the model incrementally as each snapshot … arrives" (tr. 5). TADDY chấm điểm cạnh kiểm tra bằng mô hình đã huấn luyện, chạy lại dòng 6–9 của Algorithm 1 (tr. 8).

### Q4: Kiến trúc và cơ chế thời gian (AddGraph tr. 3 Fig. 1; TADDY tr. 5 Fig. 2)
- [Bài viết] Các bước của AddGraph (tr. 3–4 Eq. 1–15):
  - Current_t = GCN_L(H_{t−1}) trên snapshot G_t.
  - Short_t = CAB(H_{t−ω}, …, H_{t−1}): attention theo ngữ cảnh trên ω trạng thái ẩn gần nhất.
  - H_t = GRU(Current_t, Short_t).
  - Trạng thái ẩn H_t mang lịch sử dài hạn, tổng hợp cho toàn bộ nút qua các snapshot.
  - Đặc trưng nút là "randomly generate an initial vector for each node" (tr. 5).
- [Bài viết] TADDY không có trạng thái ẩn mang qua các snapshot. Với mỗi cạnh, TADDY lấy mẫu cấu trúc con trên τ snapshot, mã hóa nút bằng diff + dist + temp, cho qua Transformer rồi mean pooling (tr. 4–7).
- [Suy luận] Hai bài đối xứng nhau:
  - AddGraph xử lý cả đồ thị một lần mỗi snapshot và giữ trạng thái kiểu RNN, nhưng tách không gian (GCN) với thời gian (GRU).
  - TADDY trộn không gian và thời gian trong cùng một lớp attention, nhưng chỉ nhìn cục bộ quanh cạnh và chỉ trong τ ≤ 4 snapshot.
  - Hai phê bình của TADDY (tr. 2) nhắm đúng hai điểm thiết kế này của AddGraph: đặc trưng nút ngẫu nhiên và tách GCN với GRU.

### Q5: Hàm mất mát, lấy mẫu âm, điểm bất thường
- [Bài viết] Cách tính của AddGraph:
  - Điểm bất thường: f(i,j,w) = w · σ(β(‖a ⊙ h_i + b ⊙ h_j‖²₂ − μ)) (tr. 4 Eq. 16).
  - Lấy mẫu âm theo phân phối Bernoulli: thay i với xác suất d_i/(d_i+d_j), thay j với xác suất d_j/(d_i+d_j) (tr. 4 §3.3).
  - Margin loss: max{0, γ + f(pos) − f(neg)} (tr. 4 Eq. 17).
  - "Selective": bỏ cặp nếu f(pos) > f(neg).
  - Có thêm L2 regularization (Eq. 18–19).
  - AddGraph giải thích vì sao không dùng cross entropy: cạnh lấy mẫu "may be still normal" (tr. 4).
- [Bài viết] Algorithm 1 dòng 10 của AddGraph in "γ + f(i,j,w) + f(i′,j′,w)", tức dấu cộng, không khớp với dấu trừ của Eq. 17 (tr. 3, đã kiểm bằng ảnh trang).
- [Bài viết] Cách làm của TADDY:
  - Lấy mẫu âm đều: chọn cặp nút ngẫu nhiên, bảo đảm cặp đó không có trong tập cạnh huấn luyện.
  - Tầng FC + Sigmoid tính điểm.
  - Dùng chính BCE (cạnh thật nhãn 0, cạnh âm nhãn 1), tức đúng loại loss mà AddGraph tránh (tr. 7 §4.4).

### Q6: Dữ liệu và thước đo
- [Bài viết] AddGraph dùng 2 tập: UCI Message (1.899 nút, 13.838 cạnh) và Digg (30.360 nút, 85.155 cạnh) (tr. 5 Table 2). TADDY dùng lại đúng hai tập này với cùng số liệu thống kê, thêm Email-DNC, Bitcoin-Alpha, Bitcoin-OTC, AS-Topology (tr. 8 Table 2).
- [Bài viết] Cả hai đo bằng AUC (AddGraph tr. 5; TADDY tr. 9).
- [Bài viết] AddGraph không chạy trên Bitcoin-Alpha hay Bitcoin-OTC.

### Q7: Số AUC của AddGraph trong TADDY
- [Bài viết] AddGraph Table 1, "graphs without timestamps" (tr. 5), tỉ lệ 1% / 5% / 10%:
  - UCI: 0,8083 / 0,8090 / 0,7688
  - Digg: 0,8341 / 0,8470 / 0,8369
- [Bài viết] TADDY Table 3, dòng AddGraph (tr. 10): UCI 0,8083 / 0,8090 / 0,7688; Digg 0,8341 / 0,8470 / 0,8369. Trùng cả 6 ô, đúng đến 4 chữ số.
- [Bài viết] Dòng NetWalk cũng trùng: TADDY Table 3 (UCI 0,7758 / 0,7647 / 0,7226; Digg 0,7563 / 0,7176 / 0,6837) khớp AddGraph Table 1. Đây là số AddGraph lấy lại từ bài NetWalk (tr. 5).
- [Bài viết] TADDY không nói số này lấy từ đâu. TADDY cũng không nói đây là bản AddGraph rút gọn không có thông tin cửa sổ.
- [Suy luận] Rất có thể TADDY chép số từ AddGraph Table 1 chứ không chạy lại, vì trùng cả 12 ô. Nếu vậy, trên UCI và Digg, "AddGraph" trong TADDY là bản không dùng thông tin thời gian, theo giao thức của AddGraph (tiêm trước rồi cắt), không theo giao thức TADDY tự mô tả (tiêm theo từng snapshot).
- [Suy luận] AddGraph không có số công bố trên Email-DNC, Bitcoin-Alpha, Bitcoin-OTC, AS-Topology. Vì vậy các số AddGraph ở những tập này trong TADDY Table 3 phải do TADDY tự tạo ra, ví dụ Bitcoin-Alpha 0,8665 / 0,8403 / 0,8498 và Bitcoin-OTC 0,8352 / 0,8455 / 0,8592. TADDY không mô tả cấu hình đã dùng.

## Quy ước
- Mỗi kết luận ghi nguồn (trang/mục).
- Tách rõ "bài báo viết" và "suy luận".

## Điểm dừng
1. User duyệt bản đồ này.
2. Trích xuất → điền cột Trạng thái + ghi chú bằng chứng.
3. User xem từng phần trước khi viết kết luận.

## Kết quả

**Kết luận:** TADDY xây trực tiếp trên AddGraph. Hai bài có cùng bài toán, cùng giả định, cùng giao thức dữ liệu (chia 50/50, tiêm bất thường theo NetWalk, snapshot 1.000/6.000 cạnh trên UCI/Digg), cùng thước đo AUC. TADDY phê bình hai điểm thiết kế của AddGraph và thay chúng bằng mã hóa nút cùng một Transformer duy nhất. Tuy vậy, dòng "AddGraph" trong bảng kết quả của TADDY trên UCI và Digg trùng từng chữ số với bản AddGraph **không dùng thời gian** trong bài gốc. Vì vậy khoảng cách TADDY ghi nhận so với AddGraph trên hai tập này không phải so với bản AddGraph động.

### Bài báo viết
1. **TADDY trích AddGraph ở 5 chỗ** và dùng AddGraph làm baseline. TADDY phê bình AddGraph ở hai điểm: đặc trưng nút khởi tạo ngẫu nhiên, và tách GCN (không gian) với GRU (thời gian) (Q1).
2. **Cùng bài toán, cùng giả định.** Định nghĩa của TADDY gần như chép lại AddGraph, kể cả lỗi "graph steam". AddGraph tự gọi thiết lập này là "semi-supervised", TADDY gọi là "unsupervised". AddGraph có trọng số cạnh, TADDY dùng ma trận kề nhị phân (Q2).
3. **Giao thức gần như trùng, khác ở thứ tự tiêm bất thường** (Q3):
   - AddGraph tiêm 5% trước rồi mới cắt snapshot.
   - TADDY tiêm p_A · m_t cạnh vào từng snapshot kiểm tra.
   - AddGraph cập nhật mô hình dần ở pha kiểm tra; TADDY chấm điểm bằng mô hình đã huấn luyện.
4. **Cơ chế thời gian đối lập** (Q4):
   - AddGraph giữ trạng thái ẩn H_t của mọi nút qua các snapshot (GCN, rồi CAB trên ω trạng thái gần nhất, rồi GRU).
   - TADDY không có trạng thái; với mỗi cạnh, TADDY lấy mẫu cấu trúc con trên τ ≤ 4 snapshot rồi cho qua Transformer.
5. **Loss khác hẳn** (Q5):
   - AddGraph: margin loss, lấy mẫu âm theo Bernoulli có chọn lọc. AddGraph tránh cross entropy vì cạnh lấy mẫu âm "may be still normal".
   - TADDY: chính BCE, lấy mẫu âm đều.
   - Algorithm 1 dòng 10 của AddGraph in dấu "+", lệch với dấu "−" của Eq. 17.
6. **Dữ liệu chung chỉ có UCI và Digg, thước đo chung là AUC.** AddGraph không chạy trên Bitcoin-Alpha hay Bitcoin-OTC (Q6).
7. **12 ô AddGraph và NetWalk** trên UCI và Digg trong TADDY Table 3 trùng với AddGraph Table 1 ("graphs without timestamps", bản rút gọn không có thông tin cửa sổ). TADDY không ghi nguồn của các số này (Q7).

### Suy luận
- Rất có thể TADDY chép số AddGraph và NetWalk trên UCI và Digg từ AddGraph Table 1 chứ không chạy lại. Nếu vậy, các số đó theo giao thức của AddGraph (tiêm trước rồi cắt), không theo giao thức TADDY tự mô tả.
- Các số AddGraph trên Email-DNC, Bitcoin-Alpha, Bitcoin-OTC và AS-Topology do TADDY tự tạo ra nhưng không có cấu hình đi kèm. Trên Bitcoin-Alpha các số đó là 0,8665 / 0,8403 / 0,8498, trên Bitcoin-OTC là 0,8352 / 0,8455 / 0,8592 (TADDY tr. 10). Vì vậy không đối chiếu được chúng với bài AddGraph gốc.
- Bài AddGraph gốc chỉ cho kết quả động ở tỉ lệ 5%, dưới dạng hình AUC theo từng snapshot (Figure 2). Không có số AUC trung bình nào của AddGraph động để so trực tiếp với cột trong TADDY Table 3.
- Hai thiết kế đối xứng nhau:
  - AddGraph nhìn cả đồ thị và giữ trạng thái dài hạn, nhưng tách không gian với thời gian.
  - TADDY trộn không gian và thời gian trong attention, nhưng chỉ nhìn cục bộ và ngắn hạn.

### Lưu ý
- Kết luận ở Q7 dựa trên việc trùng số đến 4 chữ số. TADDY không xác nhận hay phủ nhận việc chép số.
- Bản trình bày trực quan: `docs/research/addgraph-vs-taddy.html`.

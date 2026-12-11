# TGN ↔ TADDY: bản đồ đối chiếu

## Mục tiêu
Trả lời: TGN (2006.10637v3) và TADDY (2106.09876v2) có mối liên hệ như thế nào?

## Phạm vi
- Trong: trích dẫn, bài toán, dạng dữ liệu, cơ chế thời gian, dữ liệu/thước đo, baseline.
- Ngoài: không bàn lại AddGraph/dropout
- Không: sửa notebook, commit, Colab, GitHub.

## Câu hỏi và nguồn
| # | Câu hỏi | Nguồn | Cách lấy (pdftotext / pdftoppm) | Trạng thái |
|---|---------|------------------------|---------------------------------|------------|
| Q1 | TADDY có trích dẫn TGN? Ở đâu? | TADDY: Related Work, References | pdftotext | xong: không trích dẫn |
| Q2 | Bài toán khác nhau thế nào? | Abstract, Problem Definition cả hai | pdftotext | xong |
| Q3 | Liên tục vs snapshot | TGN §2–3; TADDY §3 | pdftotext | xong |
| Q4 | Cơ chế thời gian (memory vs Transformer) | Hình kiến trúc | pdftoppm | xong |
| Q5 | Dữ liệu/thước đo chung? | Bảng dataset, bảng kết quả | pdftoppm | xong: không chung |
| Q6 | TGN có làm baseline trong TADDY? | Bảng kết quả TADDY | pdftoppm | xong: không |

## Bằng chứng

Trang theo số trang PDF. [Bài viết] = điều bài báo viết; [Suy luận] = nhận định của người đối chiếu.

### Q1: Trích dẫn
- [Bài viết] TADDY có 51 tài liệu tham khảo (tr. 12–13). Không có TGN, TGAT, JODIE, DyRep hay Kazemi et al. Tìm "TGN", "TGAT", "JODIE", "DyRep", "Temporal graph network" trong toàn văn TADDY: 0 kết quả.
- [Bài viết] TADDY [44] "R. A. Rossi and N. K. Ahmed, The network data repository…" (tr. 13) là Ryan A. Rossi, nguồn dữ liệu Email-DNC. Đây không phải Emanuele Rossi, tác giả TGN.
- [Bài viết] Chiều ngược lại: TGN (6/2020) trích NetWalk (Yu et al., 2018; tham khảo tr. 13). TGN xếp NetWalk vào nhóm phương pháp snapshot rời rạc dùng bước đi ngẫu nhiên (tr. 1 §1; tr. 6 §4). NetWalk là baseline [9] của TADDY.
- [Bài viết] Tài liệu được cả hai bài trích: NetWalk, DeepWalk, node2vec, GCN (Kipf & Welling 2017), Transformer (Vaswani et al. 2017).

### Q2: Bài toán
- [Bài viết] TGN học biểu diễn trên đồ thị động, theo kiểu encoder–decoder. Encoder sinh embedding nút z_i(t), decoder dùng cho từng tác vụ (tr. 2 §3). Các tác vụ: dự đoán liên kết tương lai (tự giám sát) và phân loại nút động (bán giám sát), ở cả bối cảnh transductive và inductive (tr. 1 Abstract; tr. 5 §3.2; tr. 7 §5).
- [Bài viết] TADDY chấm điểm bất thường f(e) cho từng cạnh trong mỗi snapshot (tr. 3 §3, Định nghĩa 2). Thiết lập không giám sát: tập huấn luyện coi mọi cạnh là bình thường, nhãn chỉ dùng khi kiểm tra (tr. 3–4 §3).
- [Bài viết] Hai bài cùng dùng negative sampling với BCE. TADDY gắn cạnh thật nhãn 0, cạnh âm nhãn 1 làm "giả bất thường" (tr. 7 §4.4). TGN huấn luyện link prediction trên chuỗi tương tác theo thứ tự thời gian (tr. 5 §3.2).
- [Suy luận] Hai bài gần nhau về mục tiêu huấn luyện: đều phân biệt cạnh thật với cạnh ngẫu nhiên. Khác nhau ở đầu ra: TGN dự đoán xác suất cạnh sẽ xuất hiện, TADDY dùng điểm đó làm điểm bất thường.

### Q3: Liên tục và snapshot
- [Bài viết] TGN phân biệt DTDG (chuỗi snapshot) với CTDG (danh sách sự kiện có dấu thời gian). TGN chọn CTDG và cho rằng cách snapshot "unsuitable" khi cạnh có thể xuất hiện vào bất kỳ lúc nào (tr. 1–2 §1–2).
- [Bài viết] TADDY: "we model a dynamic graph as a graph stream represented by a series of discrete snapshots" (tr. 3 §3, Định nghĩa 1). Kích thước snapshot cố định theo số cạnh: 1.000 với UCI và Bitcoin-OTC, 2.000 với Email-DNC và Bitcoin-Alpha, 6.000 với Digg và AS-Topology (tr. 9 §5.1.4).
- [Suy luận] Theo cách phân loại của TGN, TADDY thuộc nhóm DTDG mà TGN coi là hạn chế. TADDY không bàn về CTDG.

### Q4: Cơ chế thời gian (Hình: TGN tr. 5 Fig. 2; TADDY tr. 5 Fig. 2)
- [Bài viết] TGN: mỗi nút có memory s_i(t) được cập nhật sau mỗi sự kiện. Quy trình: message function → message aggregator → memory updater (GRU/LSTM) (tr. 2–4 §3.1). Embedding module, ví dụ temporal graph attention, dùng MultiHeadAttention theo Vaswani trên lân cận theo thời gian, cộng mã hóa thời gian φ(t − t_j) kiểu Time2Vec/TGAT (tr. 4 Eq. 5–9). Raw Message Store giúp memory nhận gradient mà không rò rỉ thông tin (tr. 5 Fig. 2, §3.2).
- [Bài viết] TADDY: không có memory. Với mỗi cạnh đích, TADDY lấy mẫu top-k nút ngữ cảnh bằng khuếch tán PPR trên τ snapshot gần nhất (tr. 4–5 §4.1). Mỗi nút được mã hóa bằng tổng ba thành phần: rank khuếch tán, khoảng cách tới cạnh đích, và thời gian tương đối linear(t − i) (tr. 6 §4.2, Eq. 5–8). Mã hóa đưa vào Transformer, rồi mean pooling ra embedding cạnh (tr. 6–7 §4.3). τ chọn trong khoảng 1–4 (tr. 9 §5.1.4).
- [Bài viết] TADDY ghi mình là "the first transformer-based method for dynamic graph learning … to the best of our knowledge" (tr. 2 §1).
- [Bài viết] Ablation của TADDY: bỏ mã hóa thời gian chỉ làm AUC thay đổi nhẹ (UCI 0,8399, Alpha 0,9326, OTC 0,9021; đầy đủ là 0,8370, 0,9423, 0,9262). Bỏ mã hóa khoảng cách làm AUC rơi về khoảng 0,50 (tr. 11 Table 4).
- [Suy luận] Cả hai đều dùng multi-head attention kèm mã hóa thời gian tương đối (t − t_j trong TGN, t − i trong TADDY). TGN chỉ chú ý trên lân cận và giữ lịch sử dài hạn trong memory. TADDY chú ý trên tập nút gom từ τ snapshot và không có trạng thái lưu qua các bước. Vì vậy câu "first transformer-based" của TADDY không tính tới TGN/TGAT (6/2020), dù hai bài này đã dùng attention kiểu Transformer trên đồ thị động.

### Q5: Dữ liệu và thước đo
- [Bài viết] TGN dùng Wikipedia, Reddit, Twitter (tr. 7 §5; phụ lục tr. 15), chia 70/15/15 theo thời gian, lấy trung bình 10 lần chạy. Thước đo: Average Precision cho link prediction (tr. 7 Table 2), ROC AUC cho phân loại nút (tr. 7 Table 3).
- [Bài viết] TADDY dùng UCI Messages, Digg, Email-DNC, Bitcoin-Alpha, Bitcoin-OTC, AS-Topology (tr. 8 Table 2), chia 50/50 theo timestamp. Bất thường được tiêm vào tập kiểm tra với tỉ lệ 1%, 5%, 10% theo NetWalk. Thước đo: ROC-AUC (tr. 9 §5.1.1, §5.1.3).
- [Bài viết] Không có tập dữ liệu chung. "bitcoin" xuất hiện 0 lần trong TGN.

### Q6: Baseline
- [Bài viết] Baseline của TADDY: node2vec, Spectral Clustering, DeepWalk, NetWalk, AddGraph, StrGNN (tr. 9 §5.1.2; tr. 10 Table 3). Không có TGN.
- [Bài viết] TADDY trên Bitcoin-Alpha (1% / 5% / 10%): 0,9451 / 0,9341 / 0,9423. Trên Bitcoin-OTC: 0,9455 / 0,9340 / 0,9425 (tr. 10 Table 3).
- [Bài viết] Baseline của TGN: GAE, VGAE, DeepWalk, Node2Vec, GAT, GraphSAGE, CTDNE, Jodie, TGAT, DyRep (tr. 7 §5). DeepWalk và node2vec là baseline chung của hai bài, nhưng mỗi bài dùng cho một tác vụ khác nhau.
- [Suy luận] Hai bài không so sánh trực tiếp với nhau. Muốn đặt TGN cạnh TADDY trên Bitcoin-Alpha/OTC thì phải tự chạy TGN theo giao thức của TADDY (snapshot, tiêm bất thường, AUC). Kết quả TGN trong bài gốc không đem ra so được.

## Quy ước
- Mỗi kết luận ghi nguồn (trang/mục).
- Tách rõ "bài báo viết" và "suy luận".

## Điểm dừng
1. User duyệt bản đồ này.
2. Trích xuất → điền cột Trạng thái + ghi chú bằng chứng.
3. User xem từng phần trước khi viết kết luận.

## Kết quả

**Kết luận:** TGN và TADDY là hai nhánh nghiên cứu song song về đồ thị động. Không bài nào nhắc tới bài kia. TADDY ra sau một năm nhưng không trích dẫn TGN. Hai bài không dùng chung tập dữ liệu, thước đo hay baseline đáng kể nào, nên không có kết quả nào so được trực tiếp. Hai bài nối với nhau ở hai chỗ: NetWalk, và một điểm kỹ thuật chung là multi-head attention kèm mã hóa thời gian tương đối.

### Bài báo viết
1. **Không có quan hệ trích dẫn trực tiếp.** TADDY không trích TGN, TGAT, JODIE hay DyRep (Q1). TGN ra trước nên không thể trích TADDY.
2. **Khác bài toán.** TGN học biểu diễn nút để dự đoán liên kết tương lai và phân loại nút động. TADDY chấm điểm bất thường cho từng cạnh, không giám sát (Q2).
3. **Khác dạng đồ thị.** TGN làm trên CTDG (chuỗi sự kiện có dấu thời gian) và cho rằng cách snapshot không phù hợp khi cạnh có thể xuất hiện vào bất kỳ lúc nào. TADDY làm trên DTDG: chuỗi snapshot cắt theo số cạnh cố định (Q3).
4. **Khác cách giữ lịch sử.** TGN có memory cho mỗi nút, cập nhật sau từng sự kiện. TADDY không có trạng thái; với mỗi cạnh, TADDY lấy mẫu lại cấu trúc con trên τ ≤ 4 snapshot gần nhất. Ablation của TGN: memory giúp tăng khoảng 4% AP. Ablation của TADDY: bỏ mã hóa thời gian chỉ làm AUC đổi nhẹ, còn bỏ mã hóa khoảng cách thì AUC rơi về khoảng 0,5 (Q4).
5. **Không chung dữ liệu, thước đo hay giao thức.** TGN: Wikipedia, Reddit, Twitter; đo AP và AUC; chia 70/15/15. TADDY: 6 tập, trong đó có Bitcoin-Alpha và Bitcoin-OTC; đo AUC; chia 50/50 và tiêm 1%, 5%, 10% bất thường (Q5).
6. **TGN không phải baseline của TADDY.** Hai bài chỉ dùng chung DeepWalk và node2vec làm baseline, mỗi bài cho một tác vụ khác nhau (Q6).
7. **Điểm nối là NetWalk.** TGN trích NetWalk như một phương pháp snapshot. TADDY dùng NetWalk làm baseline và lấy cách tiêm bất thường từ NetWalk (Q1, Q5).

### Suy luận
- Theo cách phân loại của TGN, TADDY thuộc nhóm DTDG, nhóm mà TGN cho là hạn chế.
- TADDY tự nhận là "the first transformer-based method for dynamic graph learning" (tr. 2). Câu này không tính tới TGN và TGAT, hai bài năm 2020 đã dùng attention kiểu Transformer trên đồ thị động.
- Mục tiêu huấn luyện của hai bài gần nhau: đều phân biệt cạnh thật với cạnh ngẫu nhiên bằng BCE. Khác nhau ở cách dùng đầu ra: TGN dùng làm xác suất cạnh, TADDY dùng làm điểm bất thường.
- Muốn so TGN với TADDY trên Bitcoin thì phải tự chạy TGN theo giao thức của TADDY: snapshot theo số cạnh, chia 50/50, tiêm bất thường kiểu NetWalk, đo AUC. Mốc cần vượt là các AUC của TADDY ở tỉ lệ bất thường 1% / 5% / 10%: Bitcoin-Alpha 0,9451 / 0,9341 / 0,9423; Bitcoin-OTC 0,9455 / 0,9340 / 0,9425 (TADDY tr. 10 Table 3).

### Lưu ý
- Với cùng mô hình TADDY đầy đủ trên Bitcoin-OTC ở 10%, Table 3 ghi AUC 0,9425 (tr. 10), còn Table 4 ghi 0,9262 (tr. 11). Bài báo không giải thích chênh lệch này.
- Bản trình bày trực quan: `docs/research/tgn-vs-taddy.html`.

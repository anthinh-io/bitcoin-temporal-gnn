# Kết quả edge anomaly detection đã công bố trên Bitcoin-Alpha / Bitcoin-OTC (tham chiếu cho việc tái lập AddGraph)

Câu hỏi (issue #2): Những công trình nào đã công bố kết quả edge anomaly detection trên Bitcoin-Alpha/OTC (StrGNN, TADDY và các bài chạy lại AddGraph)? AddGraph đạt bao nhiêu trên hai dataset này (metric, injection rate, data split)?

Ngày nghiên cứu: 2026-12-08. Mọi con số dưới đây được trích trực tiếp từ PDF gốc (arXiv / trang tác giả) bằng `pdftotext -raw`, trừ những chỗ ghi **[chưa xác minh]**.

## TL;DR

- **Bài AddGraph gốc (IJCAI-19) không có Bitcoin.** Chỉ dùng UCI Message và Digg (Table 1, Table 2 của bài).
- **StrGNN (CIKM'21, arXiv 2005.07427) có Bitcoin nhưng KHÔNG có AddGraph** trong bảng kết quả (cả bản arXiv v2 lẫn bản CIKM).
- **Nguồn gốc duy nhất của AddGraph-trên-Bitcoin là TADDY arXiv v2 (27/10/2021, TKDE), Table 3**: AUC Bitcoin-Alpha 0.8665 / 0.8403 / 0.8498, Bitcoin-OTC 0.8352 / 0.8455 / 0.8592 (anomaly 1% / 5% / 10%). Bản v1 của TADDY (06/2021) chưa có dòng AddGraph. TADDY không nói là tự chạy lại hay lấy từ đâu.
- Các bài sau (WhENDS 2025, TGF/Latapy 2026) **chép nguyên** các số này. GADY và GeneralDyG có dòng AddGraph cho Bitcoin nhưng **nhập nhầm số Digg của AddGraph** (xem mục "Sai lệch"), nên không dùng được.
- Như vậy, mọi số AddGraph trên Bitcoin đều đến từ bài của người khác chạy lại (re-run), và thực chất chỉ có **một nguồn độc lập: TADDY v2**.

## 1. Bảng tổng hợp (metric: ROC-AUC; injection 1% / 5% / 10%)

| Work (venue) | Dataset | Injection | AddGraph AUC (theo bài đó) | AUC của chính work | Nguồn số AddGraph |
|---|---|---|---|---|---|
| AddGraph (IJCAI-19) | — | — | Không có Bitcoin | — | — |
| StrGNN (CIKM-21), Table 2 | Bitcoin-Alpha | 1/5/10% | Không có dòng AddGraph | 0.8574 / 0.8667 / 0.8627 | — |
| StrGNN (CIKM-21), Table 2 | Bitcoin-OTC | 1/5/10% | Không có dòng AddGraph | 0.9012 / 0.8775 / 0.8836 | — |
| TADDY (TKDE-21, arXiv v2), Table 3 | Bitcoin-Alpha | 1/5/10% | **0.8665 / 0.8403 / 0.8498** | 0.9451 / 0.9341 / 0.9423 | Lần đầu xuất hiện; không ghi nguồn |
| TADDY (TKDE-21, arXiv v2), Table 3 | Bitcoin-OTC | 1/5/10% | **0.8352 / 0.8455 / 0.8592** | 0.9455 / 0.9340 / 0.9425 | Lần đầu xuất hiện; không ghi nguồn |
| WhENDS (arXiv 2509.17400), Table 2 | Bitcoin-Alpha | 1/5/10% | 0.8665 / 0.8403 / 0.8498 | 0.9736 / 0.9610 / 0.9416 | Trùng TADDY (chép lại) |
| WhENDS (arXiv 2509.17400), Table 2 | Bitcoin-OTC | 1/5/10% | 0.8352 / 0.8455 / 0.8592 | 0.9721 / 0.9728 / 0.9713 | Trùng TADDY (chép lại) |
| TGF / Latapy (arXiv 2603.01841), Table III | Bitcoin-Alpha | 1/5/10% | 0.8665 / 0.8403 / 0.8498 | TGF comb.: 0.9820 / 0.9942 / 0.9923 | Trùng TADDY (chép lại) |
| TGF / Latapy (arXiv 2603.01841), Table III | Bitcoin-OTC | 1/5/10% | 0.8352 / 0.8455 / 0.8592 | TGF comb.: 0.9908 / 0.9867 / 0.9863 | Trùng TADDY (chép lại) |
| GADY (arXiv 2310.16376), Table 1 | Bitcoin-OTC | 1/5/10% | 0.8341 / 0.8470 / 0.8369 ⚠ | GADY(GAN): 0.9819 / 0.9854 / 0.9839 | ⚠ Đây là số Digg của AddGraph |
| GeneralDyG (AAAI-25, arXiv 2412.16447), Table 1 | Bitcoin-Alpha | 1/5/10% | 83.41 / 84.70 / 83.69 ⚠ (AP 13.21 / 13.01 / 14.28) | 94.01 / 95.41 / 96.28 | ⚠ Đây là số Digg của AddGraph |
| GeneralDyG (AAAI-25, arXiv 2412.16447), Table 1 | Bitcoin-OTC | 1/5/10% | 86.00 / 84.98 / 84.77 (AP 16.04 / 15.21 / 14.21) | 94.66 / 94.86 / 95.59 | Không rõ nguồn; không khớp số nào đã biết |

Các baseline đi kèm cũng hữu ích làm mốc "sanity check" (lấy từ TADDY v2 Table 3; các bài sau đều chép):

| Method | Alpha 1% | Alpha 5% | Alpha 10% | OTC 1% | OTC 5% | OTC 10% |
|---|---|---|---|---|---|---|
| node2vec | 0.6910 | 0.6802 | 0.6785 | 0.6951 | 0.6883 | 0.6745 |
| Spectral Clustering | 0.7401 | 0.7275 | 0.7167 | 0.7624 | 0.7376 | 0.7047 |
| DeepWalk | 0.6985 | 0.6874 | 0.6793 | 0.7423 | 0.7356 | 0.7287 |
| NetWalk | 0.8385 | 0.8357 | 0.8350 | 0.7785 | 0.7694 | 0.7534 |
| **AddGraph** | **0.8665** | **0.8403** | **0.8498** | **0.8352** | **0.8455** | **0.8592** |
| StrGNN | 0.8574 | 0.8667 | 0.8627 | 0.9012 | 0.8775 | 0.8836 |
| TADDY | 0.9451 | 0.9341 | 0.9423 | 0.9455 | 0.9340 | 0.9425 |

Ghi chú về RustGraph (TKDE 2023): hai bài trích lại cho số khác nhau ở Bitcoin-Alpha 1% (WhENDS: 0.9447, TGF: 0.9477). Đây là dấu hiệu lỗi chép số trong mảng này. Bài gốc RustGraph (DOI 10.1109/TKDE.2023.3328645) **[chưa xác minh]**, vì không có bản mở.

## 2. Evaluation setup của từng work

### AddGraph (IJCAI-19), bài gốc — để đối chiếu
- Dataset: chỉ UCI Message (1,899 node / 13,838 edge) và Digg (30,360 / 85,155) (Table 2).
- Table 1 ("AUC results for anomalous scores on graphs **without timestamps**") là biến thể đơn giản hoá không dùng window: train 50% đầu, test 50% sau, inject 1/5/10%. UCI: 0.8083 / 0.8090 / 0.7688; Digg: 0.8341 / 0.8470 / 0.8369.
- Thí nghiệm dynamic đầy đủ chỉ được vẽ ở Figure 2 (inject 5%, snapshot size 1,000 cho UCI và 6,000 cho Digg), không có bảng số.
- Quan trọng: các số AddGraph mà TADDY và các bài sau dùng cho UCI/Digg chính là Table 1 (bản "without timestamps"). Vì vậy không rõ số Bitcoin trong TADDY được chạy bằng biến thể nào của AddGraph.

### StrGNN (Cai et al., CIKM-21; arXiv 2005.07427 v2)
- Split: "We use the first 50% **edges** as the training dataset, and the rest as the test dataset" (Mục 3.3 bản CIKM).
- Injection: theo NetWalk, 1%, 5%, 10% anomalous edges trong tập test. Metric: AUC.
- Thống kê sau preprocess (CIKM Table 1): Bitcoin-alpha 3,783 vertex / **14,124 edge / 63 timestamp**; Bitcoin-otc 5,881 vertex / **21,492 edge / 63 timestamp**. Graph được dựng theo timestamp ("one graph per timestamp"), không theo snapshot cố định số cạnh.
- Mô hình: window w = 5, h = 1 hop, 50 epoch.
- Baselines trong bảng: SedanSpot, CM-Sketch (chỉ bản CIKM), Node2Vec, Spectral Clustering, DeepWalk, NetWalk. **Không có AddGraph.** Bản arXiv còn sót một mảnh câu mô tả AddGraph ("framework, using an extended temporal GCN with an attention-based GRU"), nhưng Table 2 không có dòng AddGraph.

### TADDY (Liu et al., IEEE TKDE 2021; arXiv 2106.09876 v2)
- Dataset (Table 2, sau khi bỏ cạnh lặp): Bitcoin-Alpha **3,777 node / 24,173 edge** (avg deg 12.80); Bitcoin-OTC **5,881 node / 35,588 edge** (avg deg 12.10). Lưu ý: bản `-layout` của PDF bị lệch dòng, phải đọc bản raw.
- Split: "the first 50% of timestamps is denoted as training set, while the latter 50% as test set" (Mục 5.1.3). Training data hoàn toàn sạch.
- Injection: 1%, 5%, 10%. Theo bài báo là "for each snapshot G_t in the test set, we randomly link p_A·m_t pairs of disconnected nodes as anomalous edges". Theo code thì khác một chút, xem bên dưới.
- Snapshot size (Mục 5.1.4): **1,000 cho UCI và Bitcoin-OTC; 2,000 cho Email-DNC và Bitcoin-Alpha**; 6,000 cho Digg và AS-Topology.
- Metric: ROC-AUC, lấy trung bình trên các test timestamp. TADDY train 100 epoch cho UCI và hai bộ Bitcoin.
- Các baseline trên Bitcoin (node2vec, Spectral, DeepWalk, NetWalk, StrGNN) **giống hệt** StrGNN Table 2. Như vậy chúng được chép từ StrGNN, vốn dùng protocol khác (50% edges, 63 timestamp, số cạnh khác). Chỉ các dòng AddGraph và TADDY có thể được coi là chạy theo protocol của TADDY, và đó cũng chỉ là suy luận.
- Lịch sử phiên bản: arXiv v1 (18/06/2021) có 4 dataset và **không có dòng AddGraph** (Table 2, gain trên Bitcoin là 6.57%). v2 (27/10/2021) thêm Email-DNC, AS-Topology và **dòng AddGraph** (Table 3, gain 6.42%). Bản TKDE chính thức **[chưa xác minh]** có thể khác v2.

**Code chính thức TADDY (github.com/yixinliu233/TADDY_pytorch), chính là "công thức" để tái lập protocol:**
- `0_prepare_data.py`: đọc `soc-sign-bitcoin{alpha,otc}.csv` và sort theo cột time. Đưa cạnh về dạng vô hướng (min, max), bỏ self-loop, bỏ cạnh trùng (giữ lần xuất hiện đầu), rồi re-index node.
- `snap_size_dict = {'uci':1000, 'digg':6000, 'btc_alpha':1000, 'btc_otc':2000}`. ⚠ **Ngược với bài báo** (bài báo ghi Alpha 2,000, OTC 1,000). Cần quyết định theo bên nào và ghi rõ.
- `train_per=0.5`: 50% **cạnh** đầu (sau sort thời gian) là train, rồi cắt thành các snapshot có `snap_size` cạnh. Vì snapshot có kích thước cố định nên "50% timestamps" và "50% cạnh" gần như tương đương.
- `codes/AnomalyGeneration.py::anomaly_generation` (seed = 1):
  - Chạy Spectral Clustering (k = 42) trên toàn graph, sinh cặp node ngẫu nhiên thuộc hai cluster khác nhau, rồi loại các cặp đã tồn tại.
  - Số anomaly bằng `floor(anomaly_per × #test edges)` cho **toàn bộ tập test**. Các anomaly được chèn vào vị trí ngẫu nhiên trong luồng test, sau đó luồng mới được cắt snapshot.
  - Cách làm này giống NetWalk, nhưng khác câu chữ "per snapshot" trong bài báo.
- Repo không có code baseline (không có AddGraph).

### WhENDS (Xu et al., arXiv 2509.17400)
- Train 50% snapshot đầu, test 50% còn lại. Inject 1/5/10%. Metric AUC-ROC. Snapshot size "following previous work": 1,000 cho UCI và OTC, 2,000 cho Alpha (theo bài TADDY). Dùng node2vec làm feature, theo RustGraph.
- Table 1 của bài ghi Bitcoin-Alpha 3,777/24,173 và Bitcoin-OTC 5,881/35,588 (giống TADDY).
- Số của AddGraph, StrGNN, TADDY và các baseline khác trùng TADDY v2, tức là chép lại chứ không chạy lại.

### TGF (Latapy, arXiv 2603.01841)
- Table III gộp số "state-of-the-art" (SedanSpot … RustGraph, SLADE) trên 6 dataset. Phần AddGraph, StrGNN, TADDY trùng TADDY v2.
- Bài nhấn mạnh rằng anomaly ngẫu nhiên kiểu injection rất dễ phát hiện bằng feature đơn giản: TGF đạt khoảng 0.98–0.99 trên Bitcoin. Đây là cảnh báo về độ khó của benchmark.

### GADY (Lou et al., arXiv 2310.16376)
- Theo cách TADDY dựng test set (spectral clustering rồi ghép cặp khác cluster). Training ratio 0.5. Metric AUC và AP. Chỉ có Bitcoin-OTC.

### GeneralDyG (Yang et al., AAAI-25, arXiv 2412.16447)
- "The settings for Bitcoin-Alpha and Bitcoin-OTC are identical to those used in TADDY". Inject 1/5/10%. Metric AUC và AP (%).
- Có thêm AP cho mọi baseline, nên AP có thể đã được chạy lại. Tuy vậy, AUC của node2vec, DeepWalk, StrGNN, TADDY trùng TADDY.

## 3. Sai lệch phát hiện được (không dùng làm target)

1. **GADY, Table 1, cột "Bitcoin-OTC":**
   - AddGraph = 0.8341 / 0.8470 / 0.8369, đúng bằng số **Digg** của AddGraph (AddGraph Table 1, TADDY Table 3).
   - node2vec, Spectral, DeepWalk trong cột này cũng là số Digg. Chỉ NetWalk, StrGNN, TADDY là số OTC thật.
   - Phụ lục của GADY ghi Bitcoin-OTC "5,881 nodes and 35,588 edges". Con số này khớp với TADDY Table 2, nhưng xem điểm 3 về các thống kê bị tráo.
2. **GeneralDyG, Table 1, AddGraph trên Bitcoin-Alpha:** 83.41 / 84.70 / 83.69 cũng là số **Digg** của AddGraph. Số OTC (86.00 / 84.98 / 84.77) không khớp nguồn nào đã biết, nên coi là **không rõ nguồn gốc**.
3. **Thống kê dataset không nhất quán giữa các bài:**
   - StrGNN: Alpha 3,783/14,124, OTC 5,881/21,492.
   - TADDY: Alpha 3,777/24,173, OTC 5,881/35,588.
   - SNAP gốc: Alpha 3,783 node / 24,186 edge; OTC 5,881 node / 35,592 edge.
   - Hai bài dùng preprocessing khác nhau. StrGNN có vẻ gộp theo timestamp, hoặc dùng bản đã lọc **[chưa xác minh lý do]**.
4. **Snapshot size của TADDY:** bài báo và code ngược nhau cho Alpha và OTC (xem mục 2).
5. **RustGraph Alpha 1%:** 0.9447 (WhENDS) so với 0.9477 (TGF).

## 4. Các work khác đã kiểm tra nhưng không cung cấp số AddGraph-on-Bitcoin dùng được

- **BAG: Benchmarking Anomaly Detection on Dynamic Graphs (AAAI-26):** repo github.com/frhuaaa/BAG liệt kê AddGraph (model 13) và `bit_alpha`, `bit_otc`. Không truy cập được PDF (lỗi 520), nên số liệu **[chưa xác minh]**. Đây là ứng viên tiềm năng cho một lần chạy lại AddGraph độc lập; nên kiểm tra thủ công.
- **IJCAI-26 "Unsupervised Anomaly Detection in Dynamic Graphs via Compatibility Modeling and Boundary Learning" (BAD):** dùng nhãn thật suy ra từ rating (−10..+10), test bằng 15% interaction cuối, và không có AddGraph. Protocol khác hẳn nên không so sánh được.
- **DP-DGAD (arXiv 2508.00664):** có Bitcoin nhưng không có AddGraph.
- **RustGraph (TKDE 2023):** chưa truy cập bài gốc **[chưa xác minh]**. Theo các bài trích lại, bài này không thêm số AddGraph mới.

## 5. Kết luận: target nào tốt nhất cho việc tái lập

1. **Target chính:** dòng AddGraph trong **TADDY arXiv v2, Table 3**.
   - Bitcoin-Alpha: **0.8665 / 0.8403 / 0.8498**.
   - Bitcoin-OTC: **0.8352 / 0.8455 / 0.8592**.
   - Đều là AUC ở 1% / 5% / 10% anomaly.
   - Protocol tương ứng: data-prep và injection của TADDY (code chính thức), train 50% đầu, snapshot cố định. Cần chọn và ghi rõ snapshot size: theo bài báo (Alpha 2,000, OTC 1,000) hay theo code (Alpha 1,000, OTC 2,000). Nên chạy cả hai nếu có thời gian.
   - Đây là nguồn độc lập duy nhất. Mọi bài sau (WhENDS, TGF) chỉ chép lại.
2. **Mốc phụ:** StrGNN và TADDY tự báo cáo (Alpha khoảng 0.86 / 0.94, OTC khoảng 0.88–0.90 / 0.94). Dùng để định vị kết quả tái lập trong khoảng hợp lý. Lưu ý các số StrGNN dùng protocol khác (50% edge, 63 timestamp).
3. **Kỳ vọng hợp lý:** AddGraph trên Bitcoin vào khoảng **0.83–0.87 AUC**, cao hơn NetWalk (0.77–0.84) và thấp hơn TADDY (khoảng 0.94).
   - Vì nguồn gốc số không rõ (TADDY không nói đã chạy lại thế nào, biến thể AddGraph nào, bao nhiêu seed), sai lệch khoảng ±0.02–0.03 nên được coi là chấp nhận được.
   - Kết quả nên được báo cáo kèm mean ± std qua nhiều seed.
4. **Không dùng** số AddGraph-Bitcoin của GADY và GeneralDyG làm target (lỗi chép số Digg / không rõ nguồn).
5. **Xác nhận:** số AddGraph trên Bitcoin **chỉ đến từ re-run của bài khác**. Bài AddGraph gốc không có Bitcoin, và StrGNN không có AddGraph.

## Sources

- AddGraph (Zheng et al., IJCAI-19): PDF local `papers/0614.pdf`; https://www.ijcai.org/proceedings/2019/0614.pdf (Table 1, Table 2, Figure 2, Mục 4).
- StrGNN arXiv v2: https://arxiv.org/abs/2005.07427 (Table 2, Mục 4.3).
- StrGNN bản CIKM'21 (trang tác giả): https://zhengzhangchen.github.io/publication/StrGNN_CIKM21.pdf (Table 1, Table 2, Mục 3.3); DOI https://doi.org/10.1145/3459637.3481955.
- TADDY arXiv v2: https://arxiv.org/abs/2106.09876 (Table 2, Table 3, Mục 5.1.1–5.1.4); v1: https://arxiv.org/abs/2106.09876v1 (Table 2, không có AddGraph).
- TADDY code: https://github.com/yixinliu233/TADDY_pytorch (`0_prepare_data.py`, `codes/AnomalyGeneration.py`, `1_train.py`).
- GADY: https://arxiv.org/abs/2310.16376 (Table 1, Appendix Datasets).
- GeneralDyG: https://arxiv.org/abs/2412.16447 (Table 1, Experimental Design).
- WhENDS: https://arxiv.org/abs/2509.17400 (Table 1, Table 2, Mục 5.1).
- TGF (Latapy): https://arxiv.org/abs/2603.01841 (Table III).
- DP-DGAD: https://arxiv.org/abs/2508.00664.
- BAG (AAAI-26): https://ojs.aaai.org/index.php/AAAI/article/view/38510; https://github.com/frhuaaa/BAG **[PDF chưa truy cập được]**.
- BAD (IJCAI-26): https://ijcai.org/proceedings/2026/322.
- RustGraph: https://doi.org/10.1109/TKDE.2023.3328645; https://github.com/aubreygjh/RustGraph **[bài gốc chưa xác minh]**.
- SNAP datasets: https://snap.stanford.edu/data/soc-sign-bitcoin-alpha.html, https://snap.stanford.edu/data/soc-sign-bitcoin-otc.html.

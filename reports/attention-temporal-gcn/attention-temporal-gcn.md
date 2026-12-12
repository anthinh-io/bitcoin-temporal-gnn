# NGHIÊN CỨU MẠNG NƠ-RON ĐỒ THỊ (GNN) TRONG PHÁT HIỆN BẤT THƯỜNG TRÊN ĐỒ THỊ ĐỘNG SỬ DỤNG ATTENTION-BASED TEMPORAL GCN

## 1. Tóm tắt

Báo cáo nghiên cứu bài toán phát hiện Edge anomaly trên đồ thị động, với dữ liệu là hai mạng tin cậy Bitcoin-Alpha và Bitcoin-OTC. Hướng tiếp cận là AddGraph[^addgraph], một mô hình Attention-based Temporal GCN: GCN học biểu diễn node trong từng Snapshot, contextual attention và GRU đưa thông tin của các Snapshot trước vào trạng thái node, và một hàm Anomaly score chấm điểm từng Edge. Báo cáo trình bày kiến trúc, cách huấn luyện không cần nhãn, và kết quả tái hiện mô hình trên hai tập dữ liệu.

## 2. Giới thiệu

Trên một đồ thị thay đổi theo thời gian, một Edge anomaly là một Edge không khớp với cấu trúc đang tiến hoá của đồ thị, chẳng hạn hai người dùng vốn ở hai cộng đồng tách biệt bỗng đánh giá nhau. Mạng tin cậy Bitcoin là bối cảnh phù hợp: người dùng giao dịch ẩn danh nên dựa vào Rating của nhau để quyết định có tin một đối tác hay không, nên một Edge anomaly là tín hiệu đáng xem xét khi đánh giá độ tin cậy. Báo cáo đi lần lượt qua công trình liên quan (mục 3), cơ sở lý thuyết (mục 4), phương pháp gồm định nghĩa bài toán, kiến trúc và huấn luyện (mục 5), thực nghiệm (mục 6) và kết luận (mục 7).

## 3. Công trình liên quan

StrGNN[^strgnn] trích một đồ thị con bao quanh từng Edge, dùng GCN với SortPooling để lấy đặc trưng cấu trúc của đồ thị con đó, rồi dùng GRU (GCN và GRU được giới thiệu ở §4.2) để nắm sự thay đổi theo thời gian. EvolveGCN[^evolvegcn] dùng RNN làm tiến hoá chính các tham số của GCN qua từng Snapshot, thay vì làm tiến hoá biểu diễn node. NetWalk[^netwalk] mã hoá các bước đi ngẫu nhiên trên đồ thị bằng autoencoder, cập nhật biểu diễn khi đồ thị thay đổi, rồi phát hiện bất thường bằng phân cụm; NetWalk cũng là mốc so sánh của cả AddGraph và StrGNN, và StrGNN tiêm Injected anomaly theo cách làm của bài này.

## 4. Cơ sở lý thuyết

### 4.1. Đồ thị động và snapshot

Đồ thị động là đồ thị có node và Edge thay đổi theo thời gian; có thể xem nó như một Event stream gồm các Edge nối tiếp nhau theo thời điểm, hoặc như một chuỗi Snapshot, mỗi Snapshot là đồ thị tạo bởi một khối Edge liên tiếp.

### 4.2. GCN, GRU và attention

GCN[^gcn] tính biểu diễn của một node bằng cách gộp đặc trưng của chính nó với đặc trưng của các node lân cận. GRU[^gru] xử lý dữ liệu dạng chuỗi bằng các cổng quyết định giữ lại bao nhiêu trạng thái cũ và nhận bao nhiêu thông tin mới. Attention[^attention] gộp nhiều vector thành một tổng có trọng số, trong đó trọng số được học thay vì đặt sẵn.

### 4.3. Phát hiện bất thường

Trên đồ thị, bất thường có thể là một node, một Edge hoặc một đồ thị con lệch khỏi phần còn lại; khi không có nhãn bất thường, một cách học là tạo ra các mẫu âm và huấn luyện mô hình phân biệt chúng với dữ liệu thật.

## 5. Phương pháp

### 5.1. Định nghĩa bài toán và ký hiệu

Đồ thị động được xem như một chuỗi Snapshot $\mathcal{G} = \{G^1, G^2, \dots, G^T\}$, trong đó $G^t = (V^t, E^t)$ là đồ thị tạo bởi khối Edge thứ $t$ của luồng Edge. Với mỗi Edge $(i, j) \in E^t$, mô hình cần trả về một Anomaly score $f(i, j, t) \in \mathbb{R}$, điểm càng cao thì Edge càng bất thường.

### 5.2. Kiến trúc

Ở mỗi Snapshot $t$, GCN tính biểu diễn node từ cấu trúc của $G^t$ và trạng thái ẩn $H^{t-1}$. Contextual attention gộp các trạng thái ẩn trong cửa sổ $\omega$ Snapshot gần nhất, rồi GRU kết hợp biểu diễn hiện tại với phần gộp đó để ra trạng thái ẩn mới $H^t$. Hàm Anomaly score dùng $H^t$ của hai node đầu mút để chấm điểm mỗi Edge.

### 5.3. Huấn luyện

AddGraph học mà không cần nhãn bất thường: mỗi Edge thật được ghép với một Negative sample, tạo bằng cách thay một đầu mút theo phân phối Bernoulli dựa trên bậc node. Hàm margin loss buộc Anomaly score của Negative sample cao hơn của Edge thật ít nhất một khoảng $\gamma$, kèm regularization $L_2$ với hệ số $\lambda$.

## 6. Thực nghiệm

### 6.1. Dữ liệu và phân tích khám phá

Bitcoin-Alpha và Bitcoin-OTC là hai mạng tin cậy của người dùng trên hai sàn giao dịch Bitcoin, do Kumar và cộng sự công bố[^kumar2016][^rev2] và lưu trên SNAP. Mỗi Rating là một đánh giá có thời điểm của một người dùng về một người dùng khác, với điểm từ −10 (hoàn toàn không tin) đến +10 (hoàn toàn tin); Edge là cặp người dùng có ít nhất một Rating giữa hai bên, theo chiều nào cũng được. Bảng sau lấy từ notebook `notebooks/bitcoin_preprocessing.ipynb`.

|  | Bitcoin-Alpha | Bitcoin-OTC |
|---|---|---|
| Số node | 3.783 | 5.881 |
| Số Rating | 24.186 | 35.592 |
| Số Edge | 14.124 | 21.492 |
| Mật độ | 0,00197 | 0,00124 |
| Rating đầu tiên | 08/11/2010 | 08/11/2010 |
| Rating cuối cùng | 22/01/2016 | 25/01/2016 |
| Số ngày | 1.901 | 1.903 |

### 6.2. Thiết lập thực nghiệm

Thực nghiệm dùng cả hai tập: nửa đầu luồng Edge làm tập train, nửa sau làm tập test, và mỗi tập được cắt thành các Edge-count snapshot (1.000 Edge với Bitcoin-Alpha, 2.000 Edge với Bitcoin-OTC). Vì dữ liệu không có nhãn bất thường thật, 1%, 5% hoặc 10% Injected anomaly được tiêm vào tập test theo quy trình của NetWalk[^netwalk], và mô hình được đo bằng AUC, với 5 seed cho mỗi cấu hình. Code tiền xử lý dữ liệu và tiêm Injected anomaly được port từ repo TADDY[^taddy].

### 6.3. Kết quả

AUC được tính trên từng Snapshot của tập test rồi lấy trung bình. Ở epoch 100, trung bình qua 5 seed của AUC này với AddGraph (nhánh attention) là 0,6102, 0,5972 và 0,5968 trên Bitcoin-Alpha, và 0,7023, 0,7192 và 0,7089 trên Bitcoin-OTC, lần lượt với 1%, 5% và 10% Injected anomaly.

### 6.4. Thảo luận

Độ lệch chuẩn giữa 5 seed của AUC theo Snapshot ở epoch 100 là 0,0783–0,0962 trên Bitcoin-Alpha và 0,1520–0,1682 trên Bitcoin-OTC, nên các con số ở §6.3 cần được đọc cùng độ dao động này.

## 7. Kết luận

Báo cáo đã trình bày AddGraph, một mô hình kết hợp GCN, contextual attention và GRU để phát hiện Edge anomaly trên đồ thị động, và tái hiện mô hình trên Bitcoin-Alpha và Bitcoin-OTC với AUC ở epoch 100 khoảng 0,60 và 0,70–0,72. Các phiên bản sau của báo cáo sẽ đặt kết quả này cạnh các mốc so sánh và phân tích nguyên nhân của độ dao động giữa các seed.

[^addgraph]: Li Zheng, Zhenpeng Li, Jian Li, Zhao Li, Jun Gao. "AddGraph: Anomaly Detection in Dynamic Graph Using Attention-based Temporal GCN". Proceedings of the Twenty-Eighth International Joint Conference on Artificial Intelligence (IJCAI-19), tr. 4419–4425, 2019.

[^strgnn]: Lei Cai, Zhengzhang Chen, Chen Luo, Jiaping Gui, Jingchao Ni, Ding Li, Haifeng Chen. "Structural Temporal Graph Neural Networks for Anomaly Detection in Dynamic Graphs". arXiv:2005.07427v2, 2020.

[^evolvegcn]: Aldo Pareja, Giacomo Domeniconi, Jie Chen, Tengfei Ma, Toyotaro Suzumura, Hiroki Kanezashi, Tim Kaler, Tao B. Schardl, Charles E. Leiserson. "EvolveGCN: Evolving Graph Convolutional Networks for Dynamic Graphs". AAAI 2020 (bản arXiv:1902.10191v3).

[^netwalk]: Wenchao Yu, Wei Cheng, Charu C. Aggarwal, Kai Zhang, Haifeng Chen, Wei Wang. "NetWalk: A Flexible Deep Embedding Approach for Anomaly Detection in Dynamic Networks". KDD '18: The 24th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining, tr. 2672–2681, 2018. https://doi.org/10.1145/3219819.3220024

[^gcn]: Thomas N. Kipf, Max Welling. "Semi-Supervised Classification with Graph Convolutional Networks". ICLR 2017 (arXiv:1609.02907).

[^gru]: Junyoung Chung, Caglar Gulcehre, KyungHyun Cho, Yoshua Bengio. "Empirical Evaluation of Gated Recurrent Neural Networks on Sequence Modeling". NIPS 2014 Deep Learning and Representation Learning Workshop (arXiv:1412.3555).

[^attention]: Dzmitry Bahdanau, Kyunghyun Cho, Yoshua Bengio. "Neural Machine Translation by Jointly Learning to Align and Translate". ICLR 2015 (arXiv:1409.0473).

[^kumar2016]: Srijan Kumar, Francesca Spezzano, V.S. Subrahmanian, Christos Faloutsos. "Edge Weight Prediction in Weighted Signed Networks". IEEE 16th International Conference on Data Mining (ICDM), tr. 221–230, 2016.

[^rev2]: Srijan Kumar, Bryan Hooi, Disha Makhija, Mohit Kumar, V.S. Subrahmanian, Christos Faloutsos. "REV2: Fraudulent User Prediction in Rating Platforms". Proceedings of the Eleventh ACM International Conference on Web Search and Data Mining (WSDM), tr. 333–341, 2018.

[^taddy]: Yue Tan (chủ bản quyền ghi trong LICENSE). Repo `yixinliu233/TADDY_pytorch`, commit `dfe15dd`, giấy phép MIT, 2021. https://github.com/yixinliu233/TADDY_pytorch. Các hàm `preprocessDataset`, `anomaly_generation`, `edgeList2Adj`, `processEdges` và cách cắt Snapshot được port sang notebook `notebooks/addgraph_reproduction.ipynb`.

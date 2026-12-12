# NGHIÊN CỨU MẠNG NƠ-RON ĐỒ THỊ (GNN) TRONG PHÁT HIỆN BẤT THƯỜNG TRÊN ĐỒ THỊ ĐỘNG SỬ DỤNG ATTENTION-BASED TEMPORAL GCN

## 1. Tóm tắt

Báo cáo này nghiên cứu bài toán phát hiện bất thường trên đồ thị động, tức đồ thị có đỉnh (node) và cạnh (Edge) thay đổi theo thời gian. Đối tượng cần phát hiện là Edge anomaly, những Edge không khớp với cấu trúc đang tiến hoá của đồ thị. Dữ liệu thực nghiệm là Bitcoin-Alpha và Bitcoin-OTC, hai mạng ghi lại việc người dùng đánh giá độ tin cậy của nhau.

Phương pháp được nghiên cứu là AddGraph[^addgraph], một mô hình Attention-based Temporal GCN. Đồ thị động được chia thành một chuỗi Snapshot, mỗi Snapshot là đồ thị tạo bởi một khối Edge liên tiếp. Trong từng Snapshot, mạng tích chập đồ thị (Graph Convolutional Network, GCN) học biểu diễn của các node. Cơ chế contextual attention tổng hợp thông tin từ những Snapshot gần nhất. Đơn vị hồi quy có cổng (Gated Recurrent Unit, GRU) sau đó kết hợp phần tổng hợp này với biểu diễn hiện tại. Từ kết quả đó, mô hình gán cho mỗi Edge một điểm bất thường, gọi là Anomaly score.

AddGraph thuộc nhóm học bán giám sát (semi-supervised). Quá trình huấn luyện không dùng nhãn bất thường, nhưng giả định mọi Edge trong tập huấn luyện là bình thường. Báo cáo trình bày cơ sở lý thuyết, kiến trúc, cách huấn luyện và kết quả tái hiện mô hình trên hai tập dữ liệu.

## 2. Giới thiệu

Nhiều hệ thống thực tế có thể được mô tả bằng một đồ thị thay đổi theo thời gian. Trên đồ thị như vậy, một Edge anomaly là một Edge không khớp với cấu trúc đang tiến hoá của đồ thị. Một ví dụ là Edge xuất hiện giữa hai người dùng thuộc hai cộng đồng vốn tách biệt.

Mạng tin cậy Bitcoin là một trường hợp điển hình. Người dùng giao dịch ẩn danh, vì vậy họ dựa vào các đánh giá độ tin cậy lẫn nhau, gọi là Rating, để quyết định có tin một đối tác hay không. Một quan hệ đánh giá không khớp với cấu trúc chung của mạng vì thế là tín hiệu đáng được kiểm tra.

Bài toán này khó vì hai lý do chính[^addgraph]. Thứ nhất, bất thường không có một hình dạng cố định. Để nhận ra một Edge anomaly, mô hình phải xem xét đồng thời cấu trúc của đồ thị và sự thay đổi của nó theo thời gian. Thứ hai, nhãn bất thường rất khan hiếm, vì việc kiểm tra thủ công từng Edge tốn kém và thường không khả thi. AddGraph xử lý khó khăn thứ nhất bằng cách kết hợp một mạng nơ-ron trên đồ thị với một mạng nơ-ron cho dữ liệu chuỗi. Với khó khăn thứ hai, mô hình tự tạo ra các Edge không có thật để học cách phân biệt chúng với Edge thật.

Phần còn lại của báo cáo lần lượt điểm lại các công trình liên quan, trình bày cơ sở lý thuyết, mô tả phương pháp, báo cáo kết quả thực nghiệm và kết luận.

## 3. Công trình liên quan

Các công trình dưới đây đều học trên đồ thị động, tức đồ thị thay đổi theo thời gian, nhưng xử lý cấu trúc và thời gian theo những cách khác nhau.

StrGNN[^strgnn] phát hiện Edge anomaly, tức những cạnh (Edge) không khớp với cấu trúc của đồ thị, dựa trên vùng lân cận của từng Edge. Với mỗi Edge, mô hình trích ra đồ thị con bao quanh Edge đó. Đặc trưng cấu trúc của đồ thị con được tính qua hai bước. Bước đầu dùng mạng tích chập đồ thị (Graph Convolutional Network, GCN), mạng gộp đặc trưng của mỗi node với các node lân cận. Bước sau dùng SortPooling, một phép gộp sắp xếp các node theo mức độ quan trọng rồi giữ lại những node đứng đầu. Cuối cùng, đơn vị hồi quy có cổng (Gated Recurrent Unit, GRU), một mạng nơ-ron cho dữ liệu dạng chuỗi, nắm bắt sự thay đổi của các đặc trưng này theo thời gian.

EvolveGCN[^evolvegcn] chọn một hướng khác để xử lý yếu tố thời gian. Thay vì cập nhật biểu diễn của từng node, mô hình dùng mạng nơ-ron hồi quy (Recurrent Neural Network, RNN) để cập nhật tham số của GCN qua từng Snapshot, tức từng đồ thị tạo bởi một khối Edge liên tiếp.

NetWalk[^netwalk] học biểu diễn node từ các bước đi ngẫu nhiên trên đồ thị, được mã hoá bằng autoencoder. Biểu diễn này được cập nhật khi đồ thị thay đổi, và bất thường được phát hiện bằng phân cụm. NetWalk là mốc so sánh của cả StrGNN và AddGraph[^addgraph], mô hình được nghiên cứu trong báo cáo này. StrGNN cũng đánh giá mô hình theo cách làm của bài này: tiêm vào dữ liệu các Edge bất thường nhân tạo, gọi là Injected anomaly, để có nhãn kiểm tra.

## 4. Cơ sở lý thuyết

### 4.1. Đồ thị động và Snapshot

Đồ thị động là đồ thị có đỉnh (node) và cạnh (Edge) thay đổi theo thời gian. Có hai cách biểu diễn phổ biến. Cách thứ nhất là Event stream, một dãy Edge nối tiếp nhau theo thời điểm xuất hiện. Cách thứ hai là chuỗi Snapshot, trong đó mỗi Snapshot là đồ thị tạo bởi một khối Edge liên tiếp.

### 4.2. GCN, GRU và attention

Mạng tích chập đồ thị (Graph Convolutional Network, GCN)[^gcn] là mạng nơ-ron hoạt động trực tiếp trên đồ thị. Mạng này tính biểu diễn của một node bằng cách gộp đặc trưng của chính node đó với đặc trưng của các node lân cận.

Đơn vị hồi quy có cổng (Gated Recurrent Unit, GRU)[^gru] là một dạng mạng nơ-ron hồi quy, dùng để xử lý dữ liệu dạng chuỗi. Các cổng trong GRU quyết định giữ lại bao nhiêu trạng thái cũ và tiếp nhận bao nhiêu thông tin mới.

Attention[^attention] là cơ chế gộp nhiều vector thành một tổng có trọng số. Các trọng số được học từ dữ liệu thay vì đặt sẵn, nhờ đó mô hình có thể chú ý nhiều hơn tới những vector quan trọng.

### 4.3. Phát hiện bất thường

Bất thường trên đồ thị có thể là một node, một Edge hoặc một đồ thị con lệch khỏi phần còn lại. Trong thực tế, nhãn bất thường thường khan hiếm. Một cách khắc phục là tạo ra các Negative sample (mẫu âm), tức những Edge không có thật, rồi huấn luyện mô hình phân biệt chúng với Edge thật.

## 5. Phương pháp

### 5.1. Định nghĩa bài toán và ký hiệu

Bài toán là phát hiện Edge anomaly, tức những cạnh (Edge) không khớp với cấu trúc đang tiến hoá của một đồ thị thay đổi theo thời gian. Đồ thị động này được biểu diễn bằng một chuỗi Snapshot $\mathcal{G} = \{G^1, G^2, \dots, G^T\}$. Mỗi Snapshot $G^t = (V^t, E^t)$ là đồ thị tạo bởi khối Edge thứ $t$ của Event stream, dãy Edge xếp theo thời điểm xuất hiện, với $V^t$ là tập node và $E^t$ là tập Edge. Với mỗi Edge $(i, j) \in E^t$, mô hình cần trả về một điểm bất thường, gọi là Anomaly score, ký hiệu $f(i, j, t) \in \mathbb{R}$. Điểm càng cao thì Edge càng bất thường.

### 5.2. Kiến trúc

AddGraph[^addgraph] xử lý lần lượt từng Snapshot và duy trì cho mỗi node một trạng thái ẩn, tức vector tóm tắt lịch sử của node đó. Ký hiệu $H^t$ là trạng thái ẩn của các node sau Snapshot $t$.

Tại Snapshot $t$, việc tính toán gồm ba bước. Trước hết, GCN, mạng gộp thông tin của mỗi node với các node lân cận, tính biểu diễn hiện tại của các node từ cấu trúc của $G^t$ và trạng thái ẩn $H^{t-1}$. Tiếp theo, contextual attention tính một tổng có trọng số của các trạng thái ẩn trong $\omega$ Snapshot gần nhất để nắm bắt hành vi ngắn hạn; các trọng số này được học từ dữ liệu. Cuối cùng, GRU, mạng nơ-ron cho dữ liệu dạng chuỗi, kết hợp biểu diễn hiện tại với phần tổng hợp đó để tạo ra trạng thái ẩn mới $H^t$.

Anomaly score của một Edge được tính từ trạng thái ẩn trong $H^t$ của hai node ở hai đầu Edge.

### 5.3. Huấn luyện

AddGraph được huấn luyện theo hướng bán giám sát. Mô hình không cần nhãn bất thường, nhưng giả định mọi Edge trong tập huấn luyện là bình thường.

Để học mà không cần nhãn này, mỗi Edge thật được ghép với một Negative sample, tức một Edge không có thật. Negative sample được tạo ra bằng cách thay một trong hai đầu của Edge bằng một node khác. Đầu bị thay được chọn theo phân phối Bernoulli, với xác suất phụ thuộc vào bậc của hai node, tức số Edge nối với mỗi node.

Hàm mất mát là margin loss. Hàm này khuyến khích Anomaly score của Negative sample cao hơn của Edge thật ít nhất một khoảng $\gamma$. Một thành phần điều chuẩn (regularization) $L_2$ với hệ số $\lambda$ được thêm vào để hạn chế quá khớp.

## 6. Thực nghiệm

### 6.1. Dữ liệu và phân tích khám phá

Bitcoin-Alpha và Bitcoin-OTC là hai mạng tin cậy của người dùng trên hai sàn giao dịch Bitcoin. Dữ liệu do Kumar và cộng sự công bố[^kumar2016][^rev2] và được lưu trữ trong bộ sưu tập SNAP của Đại học Stanford.

Mỗi Rating ghi lại đánh giá của một người dùng về một người dùng khác tại một thời điểm. Điểm đánh giá nằm trong khoảng từ −10 (hoàn toàn không tin) đến +10 (hoàn toàn tin). Trong báo cáo này, mỗi người dùng là một đỉnh (node) của đồ thị. Một cạnh (Edge) nối hai người dùng nếu giữa họ có ít nhất một Rating, theo chiều nào cũng được. Bảng dưới đây tóm tắt hai tập dữ liệu, trong đó mật độ là tỉ lệ giữa số Edge và số cặp node có thể có.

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

Các Edge được sắp xếp theo thời điểm xuất hiện. Nửa đầu dùng làm tập huấn luyện, nửa sau dùng làm tập kiểm tra. Mỗi tập được chia thành một chuỗi Snapshot, mỗi Snapshot là đồ thị tạo bởi một khối Edge liên tiếp. Ở đây các khối có số Edge cố định, gọi là Edge-count snapshot: 1.000 Edge với Bitcoin-Alpha và 2.000 Edge với Bitcoin-OTC.

Hai tập dữ liệu không có nhãn bất thường thật. Vì vậy, các Injected anomaly được tiêm vào tập kiểm tra theo quy trình của NetWalk[^netwalk]. Đây là những Edge nhân tạo nối hai người dùng chưa từng đánh giá nhau, với số lượng bằng 1%, 5% hoặc 10% số Edge của tập kiểm tra. Mã nguồn tiền xử lý dữ liệu và tiêm Injected anomaly được chuyển thể từ mã nguồn công khai của mô hình TADDY[^taddy].

Chất lượng phát hiện được đo bằng AUC (Area Under the ROC Curve), diện tích dưới đường cong ROC. AUC bằng 1 khi mọi Injected anomaly đều có điểm cao hơn mọi Edge thật, và bằng 0,5 khi mô hình chấm điểm ngẫu nhiên. Mỗi cấu hình được chạy 5 lần với 5 seed khác nhau, trong đó seed là giá trị khởi tạo bộ sinh số ngẫu nhiên.

### 6.3. Kết quả

AUC được tính trên từng Snapshot của tập kiểm tra rồi lấy trung bình. Các giá trị dưới đây là trung bình qua 5 seed, đo sau 100 epoch, tức 100 lượt duyệt toàn bộ tập huấn luyện. Ba giá trị của mỗi tập dữ liệu lần lượt ứng với tỉ lệ Injected anomaly 1%, 5% và 10%.

Mô hình được đánh giá là AddGraph[^addgraph], mô hình chấm điểm bất thường cho từng Edge bằng cách kết hợp cấu trúc đồ thị với thông tin từ các Snapshot trước. Trên Bitcoin-Alpha, mô hình đạt AUC 0,6102, 0,5972 và 0,5968. Trên Bitcoin-OTC, các giá trị tương ứng là 0,7023, 0,7192 và 0,7089.

### 6.4. Thảo luận

Kết quả thay đổi theo seed. Sau 100 epoch, độ lệch chuẩn của AUC giữa 5 seed nằm trong khoảng 0,0783–0,0962 trên Bitcoin-Alpha và 0,1520–0,1682 trên Bitcoin-OTC. Vì vậy, các giá trị AUC trung bình đã nêu cần được xem xét cùng với độ lệch chuẩn này.

## 7. Kết luận

Báo cáo đã trình bày AddGraph, mô hình kết hợp GCN, contextual attention và GRU để phát hiện Edge anomaly trên đồ thị động. Mô hình được tái hiện trên hai mạng tin cậy Bitcoin-Alpha và Bitcoin-OTC. Sau 100 epoch, AUC trung bình đạt khoảng 0,60–0,61 trên Bitcoin-Alpha và 0,70–0,72 trên Bitcoin-OTC.

Hai hướng tiếp theo là so sánh kết quả này với các phương pháp khác và phân tích nguyên nhân khiến AUC dao động giữa các seed.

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

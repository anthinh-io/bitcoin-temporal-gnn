# NGHIÊN CỨU MẠNG NƠ-RON ĐỒ THỊ (GNN) TRONG PHÁT HIỆN BẤT THƯỜNG TRÊN ĐỒ THỊ ĐỘNG SỬ DỤNG ATTENTION-BASED TEMPORAL GCN

## 1. Tóm tắt

Báo cáo này nghiên cứu bài toán phát hiện bất thường trên đồ thị động, tức đồ thị có đỉnh (node) và cạnh (Edge) thay đổi theo thời gian. Đối tượng cần phát hiện là Edge anomaly, những Edge không khớp với cấu trúc đang tiến hoá của đồ thị. Bài toán khó vì mô hình phải hiểu cả cấu trúc lẫn sự thay đổi theo thời gian, trong khi nhãn bất thường rất khan hiếm.

Hướng tiếp cận là Attention-based Temporal GCN. Đồ thị động được chia thành một chuỗi Snapshot, mỗi Snapshot là đồ thị tạo bởi một khối Edge liên tiếp. Trong từng Snapshot, mạng tích chập đồ thị (Graph Convolutional Network, GCN) đọc cấu trúc của đồ thị. Cơ chế contextual attention tổng hợp thông tin từ những Snapshot gần nhất bằng các trọng số học được. Đơn vị hồi quy có cổng (Gated Recurrent Unit, GRU) kết hợp hai nguồn thông tin này. Từ kết quả đó, mô hình gán cho mỗi Edge một điểm bất thường, gọi là Anomaly score. Kiến trúc và cách huấn luyện lấy từ công trình AddGraph[^addgraph]. Cách huấn luyện này thuộc nhóm học bán giám sát (semi-supervised): không dùng nhãn bất thường, nhưng giả định mọi Edge trong tập huấn luyện là bình thường.

Báo cáo đặt hai câu hỏi trên hai mạng tin cậy Bitcoin-Alpha và Bitcoin-OTC: mô hình phát hiện Edge anomaly tới mức nào, và contextual attention đóng góp gì so với việc lấy trung bình đơn giản (mean pooling). Vì hai mạng không có nhãn bất thường thật, mô hình được kiểm tra bằng các Edge nhân tạo thêm vào dữ liệu, gọi là Injected anomaly. Các Edge này nối hai cụm khác nhau, trong đó cụm là nhóm người dùng chủ yếu đánh giá lẫn nhau. Trong khi đó, gần ba phần tư số Edge thật nằm gọn trong một cụm. Chất lượng phát hiện được đo bằng AUC, độ đo cho biết mô hình xếp Edge bất thường cao hơn Edge thật tốt tới đâu, trong đó 1 là hoàn hảo và 0,5 là mức ngẫu nhiên. Mô hình đạt AUC trung bình khoảng 0,60–0,61 trên Bitcoin-Alpha và 0,70–0,72 trên Bitcoin-OTC. Kết quả này cao hơn mức ngẫu nhiên nhưng thấp hơn các giá trị đã công bố trên cùng hai mạng: của NetWalk[^netwalk] và StrGNN[^strgnn], hai phương pháp phát hiện bất thường khác, và của AddGraph trong bài TADDY[^taddy]. Phiên bản dùng contextual attention báo nhầm ít hơn về trung bình, nhưng kết quả dao động mạnh giữa các lần chạy nên chưa đủ để kết luận về đóng góp của attention. AUC cũng chưa ổn định sau 100 lượt duyệt tập huấn luyện.

Một phép đo chẩn đoán, có dùng nhãn của Injected anomaly, chỉ ra một nguyên nhân nhiều khả năng khiến AUC thấp: khi được chấm điểm, Injected anomaly đã nằm trong đồ thị mà GCN đọc, nên mô hình có xu hướng coi chúng như Edge thật. Từ kết quả này, báo cáo đề xuất thử chấm điểm bằng trạng thái của node trước khi mô hình thấy Edge mới, và chạy thêm nhiều lần để trả lời chắc chắn hơn câu hỏi về attention.

## 2. Giới thiệu

Nhiều hệ thống thực tế có thể được mô tả bằng một đồ thị thay đổi theo thời gian, trong đó mỗi đỉnh (node) là một đối tượng và mỗi cạnh (Edge) là một quan hệ. Trên đồ thị như vậy, một Edge anomaly là một Edge không khớp với cấu trúc đang tiến hoá của đồ thị. Một ví dụ là Edge xuất hiện giữa hai người dùng thuộc hai cộng đồng vốn tách biệt.

Mạng tin cậy Bitcoin là một trường hợp điển hình. Người dùng giao dịch ẩn danh, vì vậy họ dựa vào các đánh giá độ tin cậy lẫn nhau, gọi là Rating, để quyết định có tin một đối tác hay không. Một quan hệ đánh giá không khớp với cấu trúc chung của mạng vì thế là tín hiệu đáng được kiểm tra.

Bài toán này khó vì hai lý do chính[^addgraph]. Thứ nhất, bất thường không có một hình dạng cố định. Để nhận ra một Edge anomaly, mô hình phải xem xét đồng thời cấu trúc của đồ thị và sự thay đổi của nó theo thời gian. Thứ hai, nhãn bất thường rất khan hiếm, vì việc kiểm tra thủ công từng Edge tốn kém và thường không khả thi.

Một hướng tiếp cận tự nhiên là dùng một thành phần cho mỗi khó khăn. Attention-based Temporal GCN xử lý khó khăn thứ nhất bằng cách ghép một mạng nơ-ron đọc cấu trúc của đồ thị với một mạng nơ-ron ghi nhớ theo thời gian. Hướng tiếp cận này dùng thêm cơ chế attention để chọn ra những thời điểm gần đây đáng chú ý nhất. Với khó khăn thứ hai, mô hình coi mọi Edge trong tập huấn luyện là bình thường, rồi tự tạo ra các Edge không có thật để học cách phân biệt chúng với Edge thật.

Báo cáo này tìm câu trả lời cho hai câu hỏi trên hai mạng tin cậy Bitcoin-Alpha và Bitcoin-OTC:

1. Attention-based Temporal GCN phát hiện Edge anomaly tới mức nào?
2. Contextual attention, cơ chế gộp các thời điểm gần đây bằng trọng số học được, đóng góp gì so với mean pooling, tức lấy trung bình cộng trạng thái của node ở các thời điểm đó?

Kiến trúc và cách huấn luyện trong báo cáo lấy từ công trình AddGraph[^addgraph]. Phần đóng góp của báo cáo là đánh giá mô hình này trên hai mạng Bitcoin mà bài AddGraph chưa thử, so sánh trực tiếp contextual attention với mean pooling, đặt kết quả cạnh các giá trị đã công bố của những phương pháp khác, đo mức dao động giữa các lần chạy, và tìm nguyên nhân khiến kết quả thấp. Báo cáo cũng ghi rõ mô hình đã chạy giống và khác bài AddGraph ở đâu, kèm lý do, để người đọc biết kết quả ứng với phiên bản nào của mô hình.

Phần còn lại của báo cáo lần lượt điểm lại các công trình liên quan, trình bày cơ sở lý thuyết, mô tả phương pháp, báo cáo kết quả thực nghiệm và kết luận.

## 3. Công trình liên quan

Bốn công trình dưới đây đều học trên đồ thị động, tức đồ thị có đỉnh (node) và cạnh (Edge) thay đổi theo thời gian. Mỗi công trình trả lời theo một cách khác nhau cho câu hỏi: khi đồ thị thay đổi, mô hình cần cập nhật điều gì? Với mỗi công trình, phần này trình bày ý tưởng trước, sau đó là điểm mạnh, điểm yếu và khoảng trống còn lại.

**StrGNN**[^strgnn] giải bài toán phát hiện Edge anomaly, tức những Edge không khớp với cấu trúc đang tiến hoá của đồ thị. Công trình này xuất phát từ một hạn chế của các phương pháp trước: chúng tập trung học biểu diễn cho từng node mà bỏ qua sự thay đổi cấu trúc ở vùng xung quanh. Ý tưởng chính của StrGNN là quan sát vùng lân cận của Edge qua một số thời điểm gần nhất. Nếu hai đầu của Edge và các node xung quanh vốn đã tương tác ngày càng nhiều, Edge mới là hợp lý. Nếu trước đó vùng này không có tương tác nào, Edge mới đáng ngờ hơn.

StrGNN thực hiện ý tưởng này qua ba bước. Bước thứ nhất trích ra đồ thị con bao quanh Edge tại thời điểm hiện tại và tại một số thời điểm ngay trước đó. Đồ thị con gồm hai đầu của Edge và các node cách chúng không quá một số Edge cho trước. Mỗi node trong đồ thị con được gán một nhãn theo khoảng cách tới hai đầu, để mô hình biết Edge nào đang được xét và vai trò của từng node. Xét Edge $(i, j)$ xuất hiện ở bước thời gian $t$. Gọi $\omega$ là số bước trước đó được xem lại. Với mỗi bước $s$ từ $t - \omega$ đến $t$, gọi $\delta_i(n)$ và $\delta_j(n)$ là khoảng cách ngắn nhất từ node $n$ tới $i$ và tới $j$ trong đồ thị con của bước đó, và $\delta(n)$ là tổng của hai khoảng cách. Nhãn của node $n$ là

$$\ell(n) = 1 + \min(\delta_i(n), \delta_j(n)) + \left\lfloor \frac{\delta(n)}{2} \right\rfloor \left( \left\lfloor \frac{\delta(n)}{2} \right\rfloor + (\delta(n) \bmod 2) - 1 \right)$$

Ký hiệu $\lfloor \cdot \rfloor$ là phép làm tròn xuống, còn $\delta(n) \bmod 2$ là số dư khi chia cho 2. Hai đầu của Edge được gán nhãn 1. Node kề với cả hai đầu có nhãn 2, và node càng xa thì nhãn càng lớn. Node không có đường đi tới một trong hai đầu nhận nhãn 0. Nhãn này được dùng làm đặc trưng đầu vào của node.

Bước thứ hai biến mỗi đồ thị con thành một đặc trưng có kích thước cố định. Mạng tích chập đồ thị (Graph Convolutional Network, GCN), mạng gộp đặc trưng của mỗi node với các node lân cận, tính đặc trưng cho các node của đồ thị con. Gọi $Z^s$ là ma trận đặc trưng thu được, mỗi hàng ứng với một node. Phép gộp SortPooling sau đó giữ lại những node quan trọng nhất. Mức quan trọng được tính bằng thêm một lớp GCN chỉ có một số ở đầu ra cho mỗi node:

$$\kappa^s = \mathrm{GCN}_1(Z^s), \qquad \hat{Z}^s = \mathrm{top}_M(Z^s, \kappa^s)$$

Phép $\mathrm{top}_M$ xếp các node theo $\kappa^s$ và giữ lại $M$ hàng đầu của $Z^s$. Nếu đồ thị con có ít hơn $M$ node, các hàng còn thiếu được điền bằng 0. Nhờ vậy, mọi đồ thị con có đặc trưng $\hat{Z}^s$ cùng kích thước.

Ở bước thứ ba, đơn vị hồi quy có cổng (Gated Recurrent Unit, GRU), một mạng nơ-ron cho dữ liệu dạng chuỗi, đọc lần lượt các đặc trưng này theo thời gian. Trạng thái cuối cùng của GRU được đưa qua một mạng phân loại để quyết định Edge là bình thường hay bất thường:

$$h^s = \mathrm{GRU}(\hat{Z}^s, h^{s-1}), \quad s = t - \omega, \dots, t$$

$$\hat{y} = \mathrm{MLP}(h^t)$$

Trong đó $h^s$ là trạng thái của GRU sau bước $s$, $\mathrm{MLP}$ là mạng nơ-ron kết nối đầy đủ, và $\hat{y}$ nằm trong khoảng từ 0 đến 1. Cả ba bước được huấn luyện cùng nhau bằng hàm mất mát cross entropy, hàm phạt nặng khi mô hình tin chắc vào một câu trả lời sai:

$$\mathcal{L}_{\mathrm{StrGNN}} = -\left( y \log \hat{y} + (1 - y) \log(1 - \hat{y}) \right)$$

Ở đây $y$ là loại của Edge, quy ước bằng 1 nếu bất thường và bằng 0 nếu bình thường. Vì dữ liệu không có sẵn Edge bất thường, StrGNN tự tạo ví dụ để huấn luyện bằng cách thay một đầu của Edge thật bằng một node ngẫu nhiên.

Điểm mạnh của StrGNN là không học biểu diễn riêng cho từng node, nên mô hình ít bị ảnh hưởng khi có node mới. Trong bài báo, mô hình đạt kết quả cao hơn cả bốn phương pháp được so sánh trên sáu tập dữ liệu. Mô hình còn được thử trên dữ liệu mạng doanh nghiệp có các cuộc tấn công được thực hiện trên hệ thống thật, không chỉ trên Edge bất thường nhân tạo. Điểm yếu là chi phí: mỗi Edge cần một đồ thị con riêng ở từng bước thời gian được xem lại. Bài báo ghi nhận rằng mở rộng vùng lân cận làm chi phí tăng nhiều mà kết quả gần như không đổi. Khoảng trống còn lại là vai trò của từng bước thời gian. Mô hình không có cơ chế chọn ra bước nào quan trọng hơn, và bài báo không đo riêng đóng góp của phần xử lý thời gian.

**EvolveGCN**[^evolvegcn] học biểu diễn cho đồ thị thay đổi theo thời gian, với đầu vào là một đồ thị ở mỗi bước thời gian. Mô hình được đánh giá trên ba bài toán: dự đoán liên kết, phân loại cạnh và phân loại node. Bitcoin-Alpha và Bitcoin-OTC, hai tập dữ liệu của báo cáo này, được dùng trong hai bài toán đầu. Như vậy, EvolveGCN không trực tiếp giải bài toán phát hiện Edge anomaly.

Công trình này nhắm tới trường hợp tập node thay đổi thường xuyên. Các phương pháp trước thường tính biểu diễn của từng node bằng GCN, rồi dùng mạng nơ-ron hồi quy (Recurrent Neural Network, RNN) để theo dõi biểu diễn đó theo thời gian. Cách này đòi hỏi phải biết mỗi node trong toàn bộ khoảng thời gian. Ý tưởng chính của EvolveGCN là dùng RNN để cập nhật tham số của GCN thay vì cập nhật biểu diễn của node. Nhờ đó, các node có thể xuất hiện hoặc biến mất giữa các bước thời gian.

Kiến trúc gồm một GCN cho mỗi bước thời gian, và các GCN này nối với nhau qua RNN. Tại mỗi bước, từng lớp được xử lý theo hai thao tác. Trước hết, RNN nhận ma trận trọng số của lớp ở bước trước và tính ra ma trận trọng số cho bước hiện tại. Sau đó, lớp GCN dùng ma trận mới này để gộp thông tin giữa các node lân cận. Bài báo đưa ra hai phiên bản. Hai phiên bản chỉ khác nhau ở cách tính ma trận trọng số mới.

EvolveGCN-H dùng GRU và cho GRU đọc thêm biểu diễn của node, nên phù hợp khi đặc trưng của node giàu thông tin. Gọi $W_t^{(l)}$ là ma trận trọng số của lớp $l$ tại bước $t$ và $Z_t^{(l-1)}$ là biểu diễn của các node đi vào lớp đó. Khi đó

$$W_t^{(l)} = \mathrm{GRU}(\bar{Z}_t^{(l-1)}, W_{t-1}^{(l)})$$

Số node thay đổi theo thời gian, trong khi GRU cần đầu vào có kích thước cố định. Vì vậy, $\bar{Z}_t^{(l-1)}$ là bản rút gọn của $Z_t^{(l-1)}$, chỉ gồm biểu diễn của một số node được chấm điểm cao nhất, với số node được giữ bằng số cột của ma trận trọng số.

EvolveGCN-O dùng một loại RNN khác là LSTM (Long Short-Term Memory) và chỉ dựa vào ma trận trọng số của bước trước, nên phù hợp hơn khi cấu trúc đồ thị đóng vai trò chính:

$$W_t^{(l)} = \mathrm{LSTM}(W_{t-1}^{(l)})$$

Ở cả hai phiên bản, ma trận mới được dùng ngay trong lớp GCN của bước $t$, chạy trên đồ thị $G^t$ của bước đó:

$$Z_t^{(l)} = \mathrm{GCN}_1(Z_t^{(l-1)}; W_t^{(l)})$$

Ký hiệu $\mathrm{GCN}_1$ là một lớp GCN, và phần sau dấu chấm phẩy là ma trận trọng số mà lớp đó dùng. Các công thức cho thấy thứ được truyền từ bước trước sang bước sau là $W_t^{(l)}$, không phải biểu diễn của node.

Nhờ cách làm này, EvolveGCN không cần mỗi node có mặt trong toàn bộ khoảng thời gian. Trên hai mạng Bitcoin, mô hình phân loại cạnh tốt hơn GCN và tốt hơn cách ghép GCN với GRU thông thường. Tuy nhiên, ở bài toán dự đoán liên kết trên cùng hai mạng, mô hình kém những phương pháp học biểu diễn bằng cách nén rồi khôi phục đồ thị. Bài báo cũng cho thấy mọi phương pháp được thử, kể cả EvolveGCN, đều giảm chất lượng khi có một sự kiện chưa từng xuất hiện trong dữ liệu huấn luyện. Với bài toán phát hiện Edge anomaly, khoảng trống là mô hình không lưu lịch sử riêng của từng node và không có cách chấm điểm bất thường cho Edge.

**NetWalk**[^netwalk] phát hiện cả node lẫn Edge bất thường, theo thời gian thực, trong một mạng liên tục có Edge mới. Công trình này khắc phục một hạn chế của các phương pháp học biểu diễn trước đó: biểu diễn không được cập nhật khi mạng thay đổi. Ý tưởng chính gồm hai phần. Phần thứ nhất học biểu diễn node từ các bước đi ngẫu nhiên trên đồ thị bằng autoencoder, mạng nơ-ron học cách nén rồi khôi phục dữ liệu đầu vào. Các node nằm trên cùng một bước đi được đưa lại gần nhau, và biểu diễn được cập nhật khi có Edge mới. Phần thứ hai phân cụm các biểu diễn. Node hoặc Edge càng xa tâm cụm gần nhất thì càng bất thường.

NetWalk hoạt động theo bốn bước. Đầu tiên, từ mỗi node, mô hình sinh ra một số bước đi ngẫu nhiên có độ dài cố định. Gọi $\Omega$ là tập các bước đi này.

Tiếp theo, autoencoder học biểu diễn của node từ các bước đi đó. Mỗi node $n$ đi vào mạng dưới dạng vector $o_n$, có giá trị 1 ở vị trí của node đó và 0 ở các vị trí khác. Lớp giữa của mạng cho biểu diễn $z_n$, lớp cuối cho vector khôi phục $\hat{o}_n$. Hàm mất mát có hai thành phần chính:

$$J_{\mathrm{walk}} = \sum_{\pi \in \Omega} \sum_{n, n' \in \pi} \lVert z_n - z_{n'} \rVert_2^2, \qquad J_{\mathrm{rec}} = \frac{1}{2} \sum_{\pi \in \Omega} \sum_{n \in \pi} \lVert \hat{o}_n - o_n \rVert_2^2$$

$$J = J_{\mathrm{walk}} + \eta_1 J_{\mathrm{rec}} + \eta_2 J_{\mathrm{sparse}} + \eta_3 J_{\mathrm{weight}}$$

Thành phần $J_{\mathrm{walk}}$ kéo các node trên cùng một bước đi $\pi$ lại gần nhau. Thành phần $J_{\mathrm{rec}}$ buộc vector khôi phục giống đầu vào, nhờ đó các biểu diễn không bị dồn hết về một điểm. Hai thành phần còn lại giữ cho biểu diễn thưa, tức có ít phần tử hoạt động cùng lúc, và giữ cho trọng số của mạng không quá lớn. Các hệ số $\eta_1, \eta_2, \eta_3$ được đặt trước.

Sau đó, biểu diễn của một Edge được tính bằng cách nhân từng phần tử biểu diễn của hai node ở hai đầu. Các biểu diễn được phân cụm, và mỗi node hoặc Edge nhận điểm bất thường là khoảng cách tới tâm cụm gần nhất. Với Edge $(i, j)$ và tập tâm cụm $\mathcal{C}$:

$$z_{ij} = z_i \odot z_j, \qquad \mathrm{score}_{\mathrm{NetWalk}}(i, j) = \min_{\nu \in \mathcal{C}} \lVert z_{ij} - \nu \rVert_2$$

Ký hiệu $\odot$ là phép nhân từng phần tử, còn $\nu$ là một tâm cụm. Cuối cùng, khi có Edge mới, mô hình sinh thêm các bước đi có chứa Edge đó, huấn luyện tiếp từ trạng thái đang có và cập nhật các tâm cụm. Để làm được điều này mà không phải lưu toàn bộ mạng, NetWalk giữ cho mỗi node một danh sách nhỏ các node lân cận được chọn ngẫu nhiên.

Điểm mạnh của NetWalk là cập nhật được theo từng Edge mới với chi phí thấp. So với phiên bản phải lưu toàn bộ mạng, cách dùng danh sách nhỏ sinh bước đi nhanh hơn 5 đến 10 lần mà AUC, độ đo chất lượng phát hiện, không giảm, theo phép thử của bài trên một mạng tin nhắn. Điểm yếu nằm ở bước phân cụm. Một Edge xa mọi tâm cụm có thể là bất thường, nhưng cũng có thể là khởi đầu của một cụm mới, và bài báo thừa nhận khó phân biệt hai trường hợp này nếu chưa có thêm dữ liệu. Khoảng trống còn lại là hai phần của mô hình tách rời nhau: biểu diễn được học mà không biết mục đích cuối cùng là phát hiện bất thường.

NetWalk còn ảnh hưởng tới cách đánh giá trong hướng nghiên cứu này. Vì khó thu thập dữ liệu có nhãn bất thường thật, công trình này tiêm vào tập kiểm tra các Edge bất thường nhân tạo, gọi là Injected anomaly, với tỉ lệ 1%, 5% và 10%. StrGNN ở trên và AddGraph ở phần tiếp theo đều làm theo cách tiêm đó và đều dùng NetWalk làm mốc so sánh.

**AddGraph**[^addgraph] là công trình gần nhất với báo cáo này và là nguồn của phương pháp được sử dụng. Công trình này phát hiện Edge anomaly và xuất phát từ nhận xét rằng các phương pháp trước, trong đó có NetWalk, chưa nắm bắt được cả hành vi dài hạn lẫn hành vi ngắn hạn của node. Ý tưởng chính là duy trì cho mỗi node một trạng thái được cập nhật theo thời gian để ghi lại hành vi dài hạn, đồng thời dùng attention, cơ chế gộp thông tin bằng trọng số học được, để tóm tắt hành vi trong một số thời điểm gần nhất. Khác với NetWalk, vốn học biểu diễn trước rồi mới phân cụm, AddGraph học biểu diễn và cách chấm điểm Edge trong cùng một mô hình.

Nhờ học trong một mô hình duy nhất, AddGraph điều chỉnh được biểu diễn theo đúng mục tiêu phát hiện. Mô hình không dùng nhãn bất thường khi huấn luyện, nhưng giả định mọi Edge huấn luyện là bình thường. Trong bài báo, mô hình vượt các phương pháp được so sánh ở gần như mọi thời điểm kiểm tra. Về điểm yếu, bài báo ghi nhận rằng kết quả có thể giảm khi xuất hiện nhiều node mới, và việc xếp chồng quá nhiều lớp GCN đưa vào thông tin không cần thiết từ những node ở xa.

AddGraph để lại hai khoảng trống mà báo cáo này quan tâm. Thứ nhất, mô hình mới được thử trên UCI Message, một mạng tin nhắn giữa các sinh viên, và Digg, một mạng trả lời bình luận trên trang tin tức. Bài báo không có kết quả trên mạng tin cậy Bitcoin. Thứ hai, bài báo cho rằng attention giúp mô hình nhận ra thay đổi của node, nhưng không có thực nghiệm nào tách riêng đóng góp của thành phần này. Bài báo cũng không cho biết kết quả dao động bao nhiêu giữa các lần chạy.

Nhìn chung, bốn công trình khác nhau ở thứ được theo dõi hoặc cập nhật khi đồ thị thay đổi: StrGNN theo dõi đồ thị con quanh từng Edge, EvolveGCN cập nhật tham số của GCN, NetWalk cập nhật biểu diễn học từ bước đi ngẫu nhiên, còn AddGraph cập nhật trạng thái của từng node. Từ đó có hai điểm cần phân biệt với AddGraph:

- **StrGNN** chấm từng Edge trên đồ thị con quanh Edge đó và dùng GRU không có attention. AddGraph tính trạng thái cho mọi node của đồ thị và dùng attention để chọn lọc thông tin của các thời điểm gần nhất. Hai mô hình cũng khác nhau ở cách học từ Negative sample, tức Edge không có thật do mô hình tự tạo ra để huấn luyện. StrGNN gán cho chúng nhãn bất thường rồi học phân loại. AddGraph chỉ yêu cầu điểm của chúng cao hơn điểm của Edge thật một khoảng cho trước.
- **EvolveGCN** dùng RNN để cập nhật trọng số của GCN, không cập nhật trạng thái của node. AddGraph làm ngược lại: thứ được cập nhật theo thời gian là trạng thái của node.

Các khoảng trống trên dẫn tới hai câu hỏi của báo cáo này. Attention-based Temporal GCN, kiến trúc do AddGraph đề xuất để ghép GCN, attention và GRU, chưa được bài gốc thử trên mạng tin cậy Bitcoin, nên cần đo mô hình phát hiện Edge anomaly tới mức nào ở đó. Đóng góp của attention cũng chưa được tách riêng, nên cần so sánh trực tiếp với một cách gộp không có trọng số học được.

## 4. Cơ sở lý thuyết

### 4.1. Đồ thị động và Snapshot

Một đồ thị gồm các đỉnh (node) và các cạnh (Edge) nối chúng. Đồ thị động là đồ thị có node và Edge thay đổi theo thời gian, chẳng hạn khi có người dùng mới hoặc quan hệ mới trong một mạng xã hội.

Có hai cách biểu diễn phổ biến cho đồ thị động. Cách thứ nhất là Event stream, một dãy Edge nối tiếp nhau theo thời điểm xuất hiện. Cách này giữ nguyên thứ tự của từng Edge, nhưng không cho sẵn một đồ thị để mô hình tính toán trên đó. Cách thứ hai là chuỗi Snapshot, trong đó mỗi Snapshot là đồ thị tạo bởi một khối Edge liên tiếp của Event stream.

Chuỗi Snapshot cho phép tách bài toán thành hai phần. Bên trong mỗi Snapshot, mô hình học cấu trúc của đồ thị như với một đồ thị tĩnh. Giữa các Snapshot, mô hình học sự thay đổi như với một chuỗi thông thường. Đổi lại, thứ tự của các Edge trong cùng một Snapshot không còn được giữ: mô hình không biết Edge nào xuất hiện trước, và không nhận ra những bất thường chỉ thể hiện qua thứ tự đó.

Có hai cách chia khối Edge. Time-interval snapshot chia theo những khoảng thời gian bằng nhau, vì vậy số Edge trong mỗi Snapshot có thể chênh lệch lớn. Edge-count snapshot chia theo số Edge cố định, vì vậy các Snapshot có kích thước bằng nhau nhưng kéo dài trong những khoảng thời gian khác nhau. Với cách thứ hai, hai Snapshot liền nhau có thể cách nhau vài ngày hoặc vài tháng, nhưng mô hình coi chúng như hai bước cách đều.

### 4.2. GCN, GRU và attention

Ba kỹ thuật dưới đây đảm nhận ba vai trò khác nhau: đọc cấu trúc của đồ thị, ghi nhớ theo thời gian và chọn lọc thông tin quan trọng.

Mạng tích chập đồ thị (Graph Convolutional Network, GCN)[^gcn] là mạng nơ-ron hoạt động trực tiếp trên đồ thị. Mỗi lớp GCN tính biểu diễn mới của một node bằng cách gộp biểu diễn của chính node đó với biểu diễn của các node lân cận. Khi xếp chồng nhiều lớp, thông tin lan xa hơn: với hai lớp, mỗi node nhận được thông tin từ các node cách nó tối đa hai Edge. Nhờ vậy, biểu diễn của một node phản ánh cả vị trí của nó trong đồ thị. Lớp thứ $l$ được tính như sau:

$$Z^{(l)} = \phi\left(\tilde{D}^{-\frac{1}{2}} \tilde{A} \tilde{D}^{-\frac{1}{2}} Z^{(l-1)} W^{(l)}\right)$$

Mỗi hàng của $Z^{(l)}$ là biểu diễn của một node sau lớp $l$, và $Z^{(0)}$ là đặc trưng ban đầu của các node. Ma trận kề $A$ cho biết những cặp node nào có Edge. Ma trận $\tilde{A} = A + I$, với $I$ là ma trận đơn vị, thêm cho mỗi node một Edge nối với chính nó, để thông tin của node không bị mất khi gộp. Ma trận đường chéo $\tilde{D}$ chứa bậc của các node, ở đây tính cả Edge vừa thêm, tức tổng từng hàng của $\tilde{A}$. Nhân với $\tilde{D}^{-\frac{1}{2}}$ ở hai phía giúp node có nhiều Edge không lấn át các node khác. $W^{(l)}$ là ma trận trọng số được học, còn $\phi$ là hàm kích hoạt, chẳng hạn $\mathrm{ReLU}(x) = \max(0, x)$.

Tuy nhiên, GCN có ba giới hạn cần lưu ý. Thứ nhất, GCN chỉ đọc một đồ thị tại một thời điểm và không có khái niệm về thời gian. Thứ hai, dạng chuẩn ở trên dùng cho đồ thị vô hướng và không đọc trực tiếp được đặc trưng của Edge[^gcn]. Ngoài một trọng số cho mỗi Edge, chiều và nội dung của quan hệ bị bỏ qua. Thứ ba, GCN tin vào mọi Edge của đồ thị đầu vào. Nếu một Edge bất thường nằm trong đồ thị đó, thông tin vẫn truyền qua nó như qua một Edge bình thường, và biểu diễn của hai đầu bị trộn vào nhau.

Đơn vị hồi quy có cổng (Gated Recurrent Unit, GRU)[^gru] là một dạng mạng nơ-ron hồi quy, dùng để xử lý dữ liệu dạng chuỗi. GRU duy trì một trạng thái ẩn, tức một vector tóm tắt những gì đã đọc, và cập nhật vector này mỗi khi nhận một phần tử mới. Việc cập nhật do hai cổng điều khiển. Cổng đặt lại (reset gate) quyết định dùng bao nhiêu trạng thái cũ khi tính nội dung mới. Cổng cập nhật (update gate) quyết định thay bao nhiêu trạng thái cũ bằng nội dung mới đó. Nhờ hai cổng này, GRU có thể giữ một thông tin quan trọng qua nhiều bước. Tại bước $t$, với đầu vào $x^t$ và trạng thái cũ $h^{t-1}$, GRU tính lần lượt cổng cập nhật $p^t$, cổng đặt lại $r^t$, nội dung mới $\tilde{h}^t$ và trạng thái mới $h^t$:

$$p^t = \sigma(W_p x^t + U_p h^{t-1})$$

$$r^t = \sigma(W_r x^t + U_r h^{t-1})$$

$$\tilde{h}^t = \tanh(W_h x^t + U_h (r^t \odot h^{t-1}))$$

$$h^t = (1 - p^t) \odot h^{t-1} + p^t \odot \tilde{h}^t$$

Các ma trận $W_p, U_p, W_r, U_r, W_h, U_h$ được học từ dữ liệu. Hàm sigmoid $\sigma(x) = 1 / (1 + e^{-x})$ đưa giá trị của hai cổng về khoảng từ 0 đến 1, và $\odot$ là phép nhân từng phần tử. Công thức cuối cho thấy vai trò của cổng cập nhật: khi $p^t$ gần 0, trạng thái cũ được giữ gần như nguyên vẹn, còn khi $p^t$ gần 1, trạng thái được thay bằng nội dung mới. Giới hạn của GRU là toàn bộ lịch sử phải nén vào một vector có kích thước cố định, nên thông tin cũ có thể bị mất dần khi chuỗi dài.

Attention[^attention] là cơ chế gộp nhiều vector thành một tổng có trọng số. Mỗi vector được một mạng nơ-ron nhỏ chấm điểm, rồi các điểm được chuẩn hoá thành trọng số có tổng bằng 1. Vector có trọng số lớn đóng góp nhiều hơn vào kết quả. Vì mạng chấm điểm được học cùng với phần còn lại của mô hình, mô hình tự học được cần chú ý tới phần nào của dữ liệu. Với $K$ vector $h_1, \dots, h_K$ và một vector truy vấn $g$, tức vector cho biết mô hình đang cần tìm gì, attention gồm ba phép tính:

$$e_k = \mathrm{score}(g, h_k)$$

$$\alpha_k = \frac{\exp(e_k)}{\sum_{m=1}^{K} \exp(e_m)}$$

$$c = \sum_{k=1}^{K} \alpha_k h_k$$

Hàm $\mathrm{score}$ là mạng nơ-ron chấm điểm. Phép tính thứ hai, gọi là softmax, biến các điểm $e_k$ thành trọng số $\alpha_k$ dương và có tổng bằng 1. Vector $c$ là kết quả tổng hợp. Vì $c$ là một tổng, bản thân phép gộp này không cho biết vector nào đến trước, trừ khi thứ tự đã được ghi sẵn trong các vector. Ngoài ra, mạng chấm điểm có thêm tham số phải học, nên attention cần đủ dữ liệu mới có lợi hơn phép lấy trung bình.

### 4.3. Phát hiện bất thường

Bất thường là những đối tượng lệch rõ rệt khỏi phần lớn dữ liệu. Trên đồ thị, đối tượng đó có thể thuộc ba loại[^strgnn][^netwalk]. Loại thứ nhất là Node anomaly (node bất thường), ví dụ một tài khoản có hành vi khác hẳn các tài khoản khác. Loại thứ hai là Edge anomaly (Edge bất thường), ví dụ một kết nối giữa hai node vốn không liên quan. Loại thứ ba là đồ thị con bất thường, ví dụ một nhóm node đột ngột kết nối dày đặc với nhau.

Trong thực tế, nhãn bất thường thường khan hiếm, nên khó huấn luyện một bộ phân loại theo cách thông thường. Một hướng giải quyết là chỉ học thế nào là bình thường. Dữ liệu huấn luyện được giả định là bình thường, và đối tượng nào không khớp với những gì mô hình đã học thì bị coi là bất thường.

Nếu chỉ thấy các ví dụ bình thường, mô hình có thể kết luận rằng mọi thứ đều bình thường mà không học được gì. Vì vậy, cần có thêm ví dụ để đối chiếu. Với Edge, cách thường dùng là tạo ra các Negative sample (mẫu âm), tức những Edge không có thật, rồi huấn luyện mô hình phân biệt chúng với Edge thật. Negative sample chỉ là công cụ để huấn luyện, không phải nhãn bất thường. Một Edge không có thật vẫn có thể là một quan hệ hợp lý nhưng chưa xảy ra. Cách học này cũng có một giới hạn: mô hình chỉ học phân biệt Edge thật với loại Edge được tạo ra. Nếu bất thường thật khác với Negative sample, kết quả tốt khi huấn luyện không bảo đảm kết quả tốt khi phát hiện.

Việc một Negative sample có thể là quan hệ hợp lý cũng ảnh hưởng tới cách chọn hàm mất mát, tức đại lượng mà việc huấn luyện tìm cách làm giảm. Nếu buộc mô hình khẳng định mọi Negative sample là bất thường, mô hình sẽ học sai ở những cặp node thực ra hợp lý. Hàm mất mát dựa trên khoảng cách (margin loss) đặt ra yêu cầu nhẹ hơn[^addgraph]. Hàm này xét từng cặp gồm một ví dụ thật và một Negative sample, và chỉ đòi hỏi điểm của hai bên cách nhau ít nhất một khoảng cho trước, gọi là margin. Cặp đã đạt khoảng cách thì mất mát bằng 0. Cặp chưa đạt thì bị phạt đúng bằng phần còn thiếu. Như vậy, mô hình học thứ tự giữa hai ví dụ thay vì một nhãn tuyệt đối cho từng ví dụ.

## 5. Phương pháp

Phương pháp được dùng là Attention-based Temporal GCN. Kiến trúc và cách huấn luyện dưới đây lấy từ bài AddGraph[^addgraph].

### 5.1. Định nghĩa bài toán và ký hiệu

Đầu vào của bài toán là một đồ thị động, tức đồ thị có đỉnh (node) và cạnh (Edge) thay đổi theo thời gian. Ba khái niệm sau xác định bài toán.

- **Snapshot.** Các Edge được xếp theo thời điểm xuất hiện rồi chia thành $T$ khối liên tiếp. Snapshot $G^t = (V^t, E^t)$ là đồ thị tạo bởi khối thứ $t$, với $V^t$ là tập node và $E^t$ là tập Edge của khối đó. Đồ thị động được biểu diễn bằng chuỗi $\mathcal{G} = \lbrace G^1, G^2, \dots, G^T \rbrace$.
- **Edge anomaly.** Một Edge $(i, j) \in E^t$ là Edge anomaly nếu nó không khớp với cấu trúc đang tiến hoá của đồ thị, tức với những gì các Snapshot trước và Snapshot hiện tại cho thấy.
- **Anomaly score.** Đây là số thực $f(i, j, t)$ mà mô hình gán cho Edge $(i, j)$ tại Snapshot $t$. Điểm càng cao thì Edge càng bất thường.

Bài toán là tính Anomaly score cho mọi Edge của từng Snapshot, sao cho các Edge anomaly có điểm cao hơn các Edge bình thường. Bảng dưới đây liệt kê ký hiệu trong các công thức của báo cáo.

| Ký hiệu | Ý nghĩa |
| --- | --- |
| $\mathcal{G}$ | Đồ thị động, tức chuỗi các Snapshot |
| $T$ | Số Snapshot |
| $t$ | Thứ tự của Snapshot, từ 1 đến $T$; với một chuỗi nói chung, thứ tự của bước |
| $G^t$ | Snapshot thứ $t$ |
| $V^t$, $E^t$ | Tập node và tập Edge của $G^t$ |
| $(i, j)$ | Edge nối node $i$ và node $j$ |
| $H^t$, $h_i^t$ | Trạng thái ẩn của mọi node sau Snapshot $t$, và hàng ứng với node $i$; $H^0$ là trạng thái ban đầu |
| $d$ | Số chiều của trạng thái ẩn của mỗi node |
| $L$ | Số lớp của mạng tích chập đồ thị (GCN), mạng gộp thông tin của mỗi node với các node lân cận |
| $\omega$ | Số Snapshot gần nhất được xem lại để tóm tắt hành vi ngắn hạn của node; với StrGNN, số bước trước bước hiện tại được xem lại |
| $f(i, j, t)$ | Anomaly score của Edge $(i, j)$ tại Snapshot $t$ |
| $\beta$, $\mu$ | Hai tham số đặt trước của hàm tính Anomaly score |
| $\gamma$ | Khoảng cách tối thiểu cần đạt khi huấn luyện giữa điểm của Edge thật và điểm của Negative sample, tức Edge không có thật do mô hình tự tạo ra |
| $\lambda$ | Hệ số điều chuẩn, quyết định mức phạt khi các tham số của mô hình quá lớn |
| $A$, $I$, $\tilde{A}$, $\tilde{D}$ | Ma trận kề, ma trận đơn vị, ma trận kề có thêm Edge nối mỗi node với chính nó, và ma trận bậc tương ứng |
| $Z^{(l)}$, $W^{(l)}$ | Biểu diễn của các node sau lớp GCN thứ $l$, và ma trận trọng số của lớp đó |
| $\mathrm{GCN}_L$ | $L$ lớp GCN xếp chồng |
| $\phi$, $\sigma$ | Hàm kích hoạt nói chung, và hàm sigmoid, hàm đưa một số bất kỳ về khoảng từ 0 đến 1 |
| $\odot$ | Phép nhân từng phần tử |
| $\lVert \cdot \rVert_2^2$ | Tổng bình phương các phần tử của một vector hoặc ma trận |
| $\mathbf{1}[\cdot]$ | Bằng 1 khi điều kiện trong ngoặc đúng, bằng 0 khi sai |
| $k$, $m$ | Chỉ số chạy trên các vector được attention gộp lại; trong contextual attention, $k$ là thứ tự của Snapshot được xem lại |
| $x^t$, $h^t$, $\tilde{h}^t$ | Đầu vào, trạng thái ẩn và nội dung mới ở bước $t$ của đơn vị hồi quy có cổng (GRU), mạng nơ-ron cho dữ liệu dạng chuỗi |
| $p^t$, $r^t$ | Cổng cập nhật và cổng đặt lại của GRU |
| $W_p, U_p, W_r, U_r, W_h, U_h$ | Các ma trận trọng số của GRU |
| $h_k$, $K$, $g$ | Các vector được attention (cơ chế gộp bằng trọng số học được) gộp lại, số vector, và vector truy vấn, tức vector cho biết mô hình đang cần tìm gì |
| $\mathrm{score}$ | Mạng nơ-ron chấm điểm của attention |
| $e_k$, $\alpha_k$, $c$ | Điểm và trọng số của vector $h_k$, và kết quả tổng hợp của attention |
| $C^t$ | Biểu diễn hiện tại của mọi node, do GCN tính tại Snapshot $t$ |
| $S^t$, $s_i^t$ | Phần tổng hợp hành vi ngắn hạn của mọi node trước Snapshot $t$, và hàng ứng với node $i$ |
| $e_i^k$, $q$, $Q$ | Điểm của trạng thái ẩn $h_i^k$ trong contextual attention, và hai tham số được học để tính điểm đó |
| $a$, $b$ | Hai vector tham số được học của hàm tính Anomaly score |
| $\deg(i)$ | Bậc của node $i$, tức số Edge nối với node đó trong Snapshot đang xét |
| $(i', j')$ | Negative sample được tạo từ Edge $(i, j)$ |
| $\mathcal{L}^t$, $\mathcal{L}$ | Hàm mất mát dựa trên margin tại Snapshot $t$, và hàm mất mát đầy đủ |
| $\Theta$, $\theta$ | Tập các tham số được học của mô hình, và một tham số trong tập đó |
| $\mathcal{P}$, $\mathcal{N}$ | Tập Injected anomaly, tức Edge bất thường nhân tạo, và tập Edge thật của tập kiểm tra; $\mathcal{P}^t$ và $\mathcal{N}^t$ là phần thuộc Snapshot kiểm tra $t$ |
| $u$, $v$, $f(u)$ | Một Injected anomaly, một Edge thật, và Anomaly score của Edge $u$ tại Snapshot chứa nó |
| $T_{\mathrm{test}}$ | Số Snapshot của tập kiểm tra |
| $\tau$, $\tau^{\ast}$ | Ngưỡng điểm để báo bất thường, và ngưỡng được chọn để đo tỉ lệ báo nhầm |
| $\mathrm{TPR}$, $\mathrm{FPR}$ | Tỉ lệ Injected anomaly được phát hiện, và tỉ lệ Edge thật bị báo nhầm, tại một ngưỡng |
| $\mathrm{AUC}^t$, $\mathrm{AUC}$ | Diện tích dưới đường cong ROC tại Snapshot kiểm tra $t$, và trung bình trên mọi Snapshot kiểm tra |

Bảng tiếp theo liệt kê ký hiệu chỉ dùng trong công thức của ba công trình liên quan.

| Công trình | Ký hiệu | Ý nghĩa |
| --- | --- | --- |
| StrGNN, NetWalk | $n$, $n'$ | Node đang xét |
| StrGNN | $s$ | Bước thời gian trong cửa sổ, từ $t - \omega$ đến $t$ |
| StrGNN | $\delta_i(n)$, $\delta_j(n)$, $\delta(n)$ | Khoảng cách từ node $n$ tới hai đầu của Edge, và tổng của chúng |
| StrGNN | $\ell(n)$ | Nhãn của node $n$ theo khoảng cách |
| StrGNN | $Z^s$, $\kappa^s$ | Đặc trưng của các node trong đồ thị con ở bước $s$, và mức quan trọng của chúng |
| StrGNN | $\mathrm{top}_M$, $\hat{Z}^s$ | Phép giữ lại $M$ node quan trọng nhất, và đặc trưng sau khi giữ lại |
| StrGNN | $\mathrm{MLP}$, $y$, $\hat{y}$ | Mạng nơ-ron kết nối đầy đủ, loại của Edge, và kết quả dự đoán |
| StrGNN | $\mathcal{L}_{\mathrm{StrGNN}}$ | Hàm mất mát cross entropy |
| EvolveGCN | $W_t^{(l)}$, $Z_t^{(l)}$ | Ma trận trọng số của lớp GCN thứ $l$ tại bước $t$, và biểu diễn của các node sau lớp đó |
| EvolveGCN | $\bar{Z}_t^{(l)}$ | Bản rút gọn của $Z_t^{(l)}$, có kích thước cố định |
| NetWalk | $\Omega$, $\pi$ | Tập các bước đi ngẫu nhiên, và một bước đi |
| NetWalk | $o_n$, $\hat{o}_n$, $z_n$ | Vector đầu vào, vector khôi phục và biểu diễn của node $n$ |
| NetWalk | $J$ và các thành phần, $\eta_1, \eta_2, \eta_3$ | Hàm mất mát, và các hệ số của nó |
| NetWalk | $z_{ij}$, $\mathcal{C}$, $\nu$ | Biểu diễn của Edge $(i, j)$, tập tâm cụm, và một tâm cụm |

### 5.2. Kiến trúc

Để nhận ra một Edge không khớp với cấu trúc đang tiến hoá, mô hình cần bốn khả năng: đọc cấu trúc của Snapshot hiện tại, nhận ra hành vi gần đây của mỗi node, ghi nhớ hành vi lâu dài và chuyển tất cả thành một điểm cho từng Edge. Mỗi khối của Attention-based Temporal GCN đáp ứng một nhu cầu.

Mô hình xử lý lần lượt từng Snapshot và duy trì cho mỗi node một trạng thái ẩn, tức vector tóm tắt lịch sử của node đó. Ở Snapshot đầu tiên chưa có lịch sử, nên mỗi node bắt đầu từ một vector ngẫu nhiên. Hình dưới đây cho thấy các bước tính toán tại Snapshot $t$. Khối màu xanh là phép tính, khối màu xám là dữ liệu.

![Kiến trúc Attention-based Temporal GCN tại Snapshot t: GCN và contextual attention cùng đưa kết quả vào GRU để tạo trạng thái ẩn mới, từ đó tính Anomaly score](figures/addgraph-architecture.svg)

_Hình 1. Kiến trúc Attention-based Temporal GCN tại một Snapshot, vẽ theo mô tả của bài AddGraph. Mũi tên nét đứt cho thấy trạng thái ẩn mới được dùng lại ở các Snapshot sau._

Phần dưới đây lần lượt trình bày từng khối, với công thức theo bài AddGraph. Những điểm mà mô hình đã chạy khác bài gốc được tổng hợp trong một bảng ở cuối phần huấn luyện.

**GCN** đọc cấu trúc của Snapshot hiện tại. Một Edge chỉ có thể bị coi là bất thường khi đặt cạnh các quan hệ khác của hai node, nên mỗi node cần biết về vùng xung quanh nó. Mạng tích chập đồ thị (Graph Convolutional Network, GCN) gộp thông tin của mỗi node với các node lân cận trong $G^t$. Điểm đáng chú ý là đầu vào của GCN không phải đặc trưng cố định của node mà là trạng thái ẩn $H^{t-1}$ của Snapshot trước. Vì vậy, biểu diễn hiện tại ở đầu ra, ký hiệu $C^t$, chứa cả các Edge vừa xuất hiện lẫn lịch sử dài hạn của node:

$$C^t = \mathrm{GCN}_L(H^{t-1})$$

Ở đây $\mathrm{GCN}_L$ là $L$ lớp GCN chuẩn xếp chồng, chạy trên các Edge của $G^t$ và dùng hàm kích hoạt ReLU, hàm giữ nguyên giá trị dương và đổi giá trị âm thành 0, ở mọi lớp. Phần AddGraph thay đổi chỉ là đầu vào.

**Contextual attention** tóm tắt hành vi ngắn hạn. Một node có thể đổi cách kết nối chỉ trong vài Snapshot, và không phải Snapshot nào cũng quan trọng như nhau. Với mỗi node, khối này xem lại trạng thái ẩn sau $\omega$ Snapshot gần nhất và gộp chúng thành một tổng có trọng số. Các trọng số được học từ dữ liệu và được tính riêng cho từng node. Nhờ đó, mô hình có thể chú ý nhiều hơn tới Snapshot mang nhiều thông tin về node đang xét. Điểm của mỗi trạng thái ẩn được tính như sau:

$$e_i^k = q^{\top} \tanh(Q h_i^k), \quad k = t - \omega, \dots, t - 1$$

Vector $q$ và ma trận $Q$ được học và dùng chung cho mọi node. Phép tính này khác với attention chuẩn ở chỗ điểm chỉ phụ thuộc vào chính trạng thái ẩn đang xét, không có vector truy vấn, tức vector cho biết mô hình đang cần tìm gì. Các bước còn lại giữ nguyên. Các điểm $e_i^k$ được chuẩn hoá thành trọng số có tổng bằng 1, rồi dùng để cộng các $h_i^k$ thành vector $s_i^t$. Ghép các vector $s_i^t$ của mọi node cho ma trận $S^t$.

Để biết việc học trọng số có ích hay không, cần một cách gộp đơn giản hơn để so sánh. Mean pooling là cách đó: trạng thái ẩn của $\omega$ Snapshot gần nhất được lấy trung bình cộng, tức mỗi Snapshot có cùng trọng số $1/\omega$:

$$s_i^t = \frac{1}{\omega} \sum_{k = t - \omega}^{t - 1} h_i^k$$

Với contextual attention, trọng số khác nhau giữa các node và giữa các Snapshot, và được học từ dữ liệu. Với mean pooling, trọng số là như nhau cho mọi node và không có tham số nào để học. Mean pooling cũng là một trường hợp riêng của contextual attention, xảy ra khi mọi điểm $e_i^k$ của một node bằng nhau. Vì vậy, contextual attention chỉ có lợi thế nếu mô hình học được Snapshot nào đáng chú ý hơn. Đổi lại, mô hình phải học thêm vector $q$ và ma trận $Q$.

**GRU** kết hợp hai nguồn thông tin trên để ghi nhớ hành vi lâu dài. Nếu chỉ nhìn Snapshot hiện tại, mô hình không phân biệt được một thay đổi đột ngột với một thói quen đã có từ lâu. Đơn vị hồi quy có cổng (Gated Recurrent Unit, GRU) là mạng nơ-ron cho dữ liệu dạng chuỗi, dùng các cổng để chọn phần thông tin cũ cần giữ và phần thông tin mới cần thêm. Trong mô hình này, biểu diễn hiện tại từ GCN đóng vai trò thông tin mới, còn phần tổng hợp ngắn hạn từ contextual attention đóng vai trò thông tin cũ. Phần tổng hợp này được tính từ các trạng thái ẩn trước đó, vốn đã tích luỹ lịch sử qua nhiều Snapshot, nên mô hình vẫn giữ được thông tin dài hạn. Kết quả là trạng thái ẩn mới $H^t$, được dùng để chấm điểm và được lưu lại cho các Snapshot sau:

$$H^t = \mathrm{GRU}(C^t, S^t)$$

Trong công thức này, $C^t$ đứng ở vị trí đầu vào và $S^t$ đứng ở vị trí trạng thái cũ của GRU chuẩn. Một thay đổi nhỏ khác là hai cổng có thêm độ lệch (bias), tức một vector được học và cộng vào trước khi giá trị của cổng được đưa về khoảng từ 0 đến 1.

**Anomaly score** chuyển trạng thái của các node thành câu trả lời mà bài toán cần: một điểm cho từng Edge. Điểm được tính từ trạng thái ẩn trong $H^t$ của hai node ở hai đầu. Mô hình nhân hai vector này với các tham số học được, cộng lại, rồi lấy độ lớn của kết quả làm một con số. Con số đó được so với ngưỡng $\mu$, rồi đưa về khoảng từ 0 đến 1, trong đó $\beta$ quyết định điểm tăng nhanh hay chậm quanh ngưỡng:

$$f(i, j, t) = \sigma\left(\beta \left(\lVert a \odot h_i^t + b \odot h_j^t \rVert_2^2 - \mu\right)\right)$$

Hai vector $a$ và $b$ là tham số được học, $\odot$ là phép nhân từng phần tử, $\lVert \cdot \rVert_2^2$ là tổng bình phương các phần tử của một vector, và $\sigma$ là hàm sigmoid, hàm đưa một số bất kỳ về khoảng từ 0 đến 1[^sigmoid]. Edge có điểm gần 1 bị coi là rất bất thường.

### 5.3. Huấn luyện

Khó khăn chính khi huấn luyện là không có nhãn bất thường. Theo cách làm của AddGraph, mô hình được huấn luyện theo hướng bán giám sát (semi-supervised)[^addgraph]. Mô hình dựa vào một giả định: mọi Edge trong tập huấn luyện là bình thường. Nếu tập huấn luyện thực ra có lẫn Edge anomaly, mô hình sẽ học nhầm chúng là bình thường.

Giả định này chỉ cung cấp ví dụ bình thường, nên cần thêm ví dụ để đối chiếu. Với mỗi Edge thật, một Negative sample, tức một Edge không có thật, được tạo ra bằng cách thay một trong hai đầu của Edge bằng một node khác. Đầu bị thay được chọn ngẫu nhiên, với xác suất tỉ lệ với bậc của node, tức số Edge nối với node đó. Vì vậy, đầu có nhiều Edge hơn dễ bị thay hơn. Cụ thể, với Edge $(i, j)$, xác suất thay node $i$ là

$$\frac{\deg(i)}{\deg(i) + \deg(j)}$$

và xác suất thay node $j$ là phần còn lại. Kết quả là Negative sample $(i', j')$, giữ nguyên một đầu của Edge thật và không trùng với Edge nào của Snapshot.

Mô hình sau đó học cách xếp hạng trong từng cặp: Negative sample phải có Anomaly score cao hơn Edge thật ít nhất một khoảng $\gamma$, gọi là margin. Cặp nào đã đạt khoảng cách này thì không còn ảnh hưởng tới việc học. Hàm mất mát dựa trên margin (margin loss) được chọn vì Negative sample vẫn có thể là một quan hệ bình thường. Hàm này chỉ yêu cầu điểm của Negative sample cao hơn tương đối, không buộc mô hình khẳng định chắc chắn rằng đó là bất thường. Tại Snapshot $t$, margin loss[^margin] là tổng trên mọi Edge thật:

$$\mathcal{L}^t = \sum_{(i, j) \in E^t} \max\left(0, \gamma + f(i, j, t) - f(i', j', t)\right)$$

Ngoài ra, một thành phần điều chuẩn (regularization) $L_2$ với hệ số $\lambda$ được thêm vào hàm mất mát. Thành phần này giữ cho các tham số không quá lớn, nhờ đó hạn chế việc mô hình học thuộc dữ liệu huấn luyện. Hàm mất mát đầy đủ là

$$\mathcal{L} = \mathcal{L}^t + \lambda \sum_{\theta \in \Theta} \lVert \theta \rVert_2^2$$

trong đó $\Theta$ là tập các tham số được học của GCN, contextual attention, GRU và hàm tính Anomaly score.

Các thành phần trên ghép lại thành một bước huấn luyện tại Snapshot $t$:

```text
Đầu vào: Snapshot G^t và các trạng thái ẩn H^(t-ω), ..., H^(t-1)

 1. C^t ← GCN_L(H^(t-1)), chạy trên các Edge của G^t
 2. S^t ← contextual attention trên H^(t-ω), ..., H^(t-1)
 3. H^t ← GRU(C^t, S^t)
 4. loss ← 0
 5. với mỗi Edge (i, j) trong E^t:
 6.     tạo Negative sample (i', j') bằng cách thay i hoặc j theo bậc
 7.     loss ← loss + max(0, γ + f(i, j, t) - f(i', j', t))
 8. loss ← loss + λ × (tổng bình phương các tham số)
 9. cập nhật các tham số một lần để giảm loss
10. lưu H^t để dùng cho các Snapshot sau
```

Một lượt duyệt tập huấn luyện (epoch) thực hiện bước này lần lượt cho từng Snapshot theo thứ tự thời gian, bắt đầu từ trạng thái ban đầu $H^0$. Quá trình lặp lại qua nhiều epoch.

Ở giai đoạn kiểm tra, mô hình vẫn tiếp tục được cập nhật theo từng Snapshot, trong khi dữ liệu lúc này có thể lẫn Edge anomaly. Vì vậy, những cặp mà Edge thật có điểm cao hơn Negative sample bị loại khỏi bước cập nhật, do Edge trong cặp đó không đủ tin cậy để coi là bình thường.

Mô hình đã chạy giữ nguyên các phép tính của GCN, contextual attention, GRU, hàm tính Anomaly score, margin loss và điều chuẩn, cũng như số lớp GCN, xác suất thay node theo bậc và cách loại cặp khi kiểm tra. Ngoài ra, bài không nêu tên thuật toán tối ưu và nơi đếm bậc; báo cáo dùng Adam và đếm bậc trong Snapshot đang xét. Bảng dưới đây liệt kê những điểm đáng chú ý hơn: ba điểm đầu khác với bài AddGraph, các điểm sau là những chỗ bài không nêu hoặc nêu không đủ nên báo cáo phải tự chọn.

_Bảng khác biệt so với bài AddGraph._

| Điểm | Bài AddGraph | Báo cáo này và lý do |
| --- | --- | --- |
| Dropout bằng 0 | Tỉ lệ 0,2 | Dropout, kỹ thuật tắt ngẫu nhiên một phần giá trị khi huấn luyện, không được dùng. Trong các lượt chạy thử với tỉ lệ 0,2, mô hình dựa vào chính nhiễu do dropout tạo ra để nhận ra Negative sample. Khi kiểm tra, dropout được tắt nên tín hiệu đó mất, và AUC, độ đo chất lượng phát hiện, rơi xuống quanh hoặc dưới mức ngẫu nhiên. |
| Điều kiện dừng | Huấn luyện tới khi hội tụ, không nêu tiêu chí | Dừng sau 100 epoch ở mọi lần chạy, để các lần chạy so sánh được với nhau. Không có tập dữ liệu riêng để chọn thời điểm dừng. |
| Loại Negative sample trùng | Không trùng với Edge của Snapshot đang xét | Không trùng với Edge của Snapshot đang xét và mọi Snapshot trước. Một quan hệ từng có thật không nên làm ví dụ đối chiếu. |
| Đơn vị và kích thước Snapshot | 1.000 và 6.000 cho hai tập dữ liệu của bài, không ghi đơn vị | Tính theo số Edge: 1.000 cho Bitcoin-Alpha và 2.000 cho Bitcoin-OTC, lấy theo mã nguồn công khai của TADDY[^yixinliu233-taddy], một mô hình phát hiện Edge anomaly khác. Mức hoạt động của hai mạng rất không đều: trên Bitcoin-Alpha, riêng tháng 6/2011 có 2.424 lượt đánh giá, còn cả năm 2015 chỉ có 362. |
| Trạng thái ban đầu $H^0$ | Một vector ngẫu nhiên cho mỗi node | Mỗi phần tử lấy ngẫu nhiên đều từ −0,1 đến 0,1 rồi giữ cố định. Nếu $H^0$ được học, node chỉ xuất hiện ở tập kiểm tra sẽ có vector chưa từng được học, khác với các node còn lại. |
| Cửa sổ $\omega$ và cách điền khi thiếu | Không nêu giá trị và cách điền | $\omega = 3$ Snapshot. Cửa sổ cần ít nhất 2 Snapshot để có gì mà chọn lọc, và không thể dài vì tập huấn luyện của Bitcoin-OTC chỉ có 5 Snapshot. Giá trị này không được tinh chỉnh. Vị trí còn thiếu được điền bằng $H^0$, để công thức dùng được từ Snapshot đầu tiên. |
| Chọn node thay thế | Không nêu | Chọn ngẫu nhiên đều trong các node đã xuất hiện tới Snapshot đang xét. Node chưa từng xuất hiện chỉ có trạng thái ban đầu, nên có thể bị nhận ra quá dễ. |
| Cập nhật tham số qua các Snapshot | Không nêu | Mỗi lần cập nhật chỉ dựa trên phép tính của Snapshot hiện tại, không lần ngược về các Snapshot trước. Nhờ vậy, chi phí mỗi bước không tăng theo độ dài của chuỗi. |
| Thứ tự chấm điểm và cập nhật khi kiểm tra | Chỉ nêu mô hình được cập nhật khi có Snapshot mới | Chấm điểm trước, cập nhật sau, để điểm của một Edge không bị ảnh hưởng bởi việc mô hình đã học từ chính Edge đó. |

## 6. Thực nghiệm

### 6.1. Dữ liệu và phân tích khám phá

Bitcoin-Alpha và Bitcoin-OTC là hai mạng tin cậy của người dùng trên hai sàn giao dịch Bitcoin. Dữ liệu do Kumar và cộng sự công bố[^kumar2016][^rev2] và được lưu trữ trong bộ sưu tập SNAP của Đại học Stanford.

Mỗi Rating ghi lại đánh giá của một người dùng về một người dùng khác tại một thời điểm. Điểm đánh giá nằm trong khoảng từ −10 (hoàn toàn không tin) đến +10 (hoàn toàn tin). Trong báo cáo này, mỗi người dùng là một đỉnh (node) của đồ thị. Một cạnh (Edge) nối hai người dùng nếu giữa họ có ít nhất một Rating, theo chiều nào cũng được. Bảng dưới đây tóm tắt hai tập dữ liệu, trong đó mật độ là tỉ lệ giữa số Edge và số cặp node có thể có.

|                  | Bitcoin-Alpha | Bitcoin-OTC |
| ---------------- | ------------- | ----------- |
| Số node          | 3.783         | 5.881       |
| Số Rating        | 24.186        | 35.592      |
| Số Edge          | 14.124        | 21.492      |
| Mật độ           | 0,00197       | 0,00124     |
| Rating đầu tiên  | 08/11/2010    | 08/11/2010  |
| Rating cuối cùng | 22/01/2016    | 25/01/2016  |
| Số ngày          | 1.901         | 1.903       |

Hình dưới đây cho thấy phân bố điểm Rating.

![Phân bố điểm Rating từ −10 đến +10 của Bitcoin-Alpha và Bitcoin-OTC](figures/rating-distribution.png)

_Hình 2. Tỉ lệ Rating theo từng mức điểm._

Phần lớn Rating là dương nhưng thận trọng: mức +1 chiếm 56,9% số Rating ở Bitcoin-Alpha và 56,3% ở Bitcoin-OTC. Rating âm chỉ chiếm 6,4% và 10,0%. Khi không tin tưởng, người dùng thường chọn mức thấp nhất: riêng điểm −10 chiếm 3,4% và 6,8% tổng số Rating, tức hơn một nửa số Rating âm. Cần lưu ý rằng Rating âm không phải là nhãn bất thường. Điểm này thể hiện sự không tin tưởng giữa hai người dùng, còn Edge anomaly là Edge không khớp với cấu trúc của đồ thị. Edge trong báo cáo này không mang điểm Rating, nên mô hình không nhìn thấy thông tin này.

Hình tiếp theo cho thấy phân bố bậc của node. Bậc ở đây được đếm trên các Rating có chiều: in-degree là số Rating một người dùng nhận được, out-degree là số Rating người đó đã cho.

![Phân bố in-degree và out-degree của Bitcoin-Alpha và Bitcoin-OTC trên thang log-log](figures/degree-distribution.png)

_Hình 3. Tỉ lệ node có bậc từ k trở lên, cả hai trục dùng thang log._

Cả hai mạng đều có phân bố đuôi dài: đa số người dùng có rất ít Rating, còn một số ít có rất nhiều. Một nửa số người dùng nhận không quá 2 Rating, và khoảng 77–80% số người dùng có bậc không quá 5 khi xét riêng từng chiều. Trong khi đó, người dùng nhận nhiều nhất có 398 Rating ở Bitcoin-Alpha và 535 Rating ở Bitcoin-OTC. Người dùng cho nhiều nhất đã cho lần lượt 490 và 763 Rating. Hai đường in-degree và out-degree gần như trùng nhau, tức mức độ chênh lệch giữa các người dùng là tương tự ở cả hai chiều.

Đặc điểm này ảnh hưởng trực tiếp tới mô hình. Với đa số node, mô hình chỉ có vài Edge để học. Ngược lại, các node có bậc cao tham gia vào nhiều Edge, nên cách tạo Edge không có thật cho việc huấn luyện cần tính tới bậc của node.

Mức hoạt động của hai mạng cũng thay đổi mạnh theo thời gian. Hình dưới đây đếm số Rating và số node mới trong từng tháng, trong đó một node được tính là mới ở tháng có Rating đầu tiên của nó, dù cho hay nhận.

![Số Rating và số node mới theo tháng của Bitcoin-Alpha và Bitcoin-OTC](figures/monthly-activity.png)

_Hình 4. Số Rating và số node mới theo tháng._

Cả hai mạng đạt đỉnh vào tháng 6/2011, với 2.424 Rating ở Bitcoin-Alpha và 2.433 Rating ở Bitcoin-OTC. Số node mới cũng cao nhất trong tháng này, 519 node ở mỗi mạng. Bitcoin-OTC có thêm một giai đoạn sôi động trong năm 2013. Sau đó hoạt động giảm dần: cả năm 2015 chỉ có 362 Rating ở Bitcoin-Alpha và 1.011 Rating ở Bitcoin-OTC.

Sự chênh lệch này là lý do để chia dữ liệu theo số Edge thay vì theo khoảng thời gian. Nếu mỗi đồ thị ứng với một tháng, có đồ thị được tạo từ hơn 2.400 Rating và có đồ thị gần như trống. Trong báo cáo này, mỗi Snapshot là đồ thị tạo bởi một số Edge liên tiếp cố định: 1.000 Edge ở Bitcoin-Alpha và 2.000 Edge ở Bitcoin-OTC. Hai bảng dưới đây thống kê từng Snapshot. Nửa đầu của dãy Edge thuộc tập huấn luyện, nửa sau thuộc tập kiểm tra. Phần dư ở cuối mỗi nửa không đủ tạo thành một Snapshot và bị bỏ, tổng cộng 124 Edge ở Bitcoin-Alpha và 1.492 Edge ở Bitcoin-OTC. Vì vậy, giữa hai tập có một khoảng ngày trống. Cột số node đếm những node có ít nhất một Edge trong Snapshot.

_Bảng thống kê Snapshot của Bitcoin-Alpha, mỗi Snapshot có 1.000 Edge._

| Snapshot | Tập | Số node | Từ ngày | Đến ngày | Số ngày |
| --- | --- | --- | --- | --- | --- |
| 1 | Huấn luyện | 423 | 08/11/2010 | 11/05/2011 | 184 |
| 2 | Huấn luyện | 586 | 11/05/2011 | 05/06/2011 | 25 |
| 3 | Huấn luyện | 671 | 05/06/2011 | 29/06/2011 | 24 |
| 4 | Huấn luyện | 540 | 29/06/2011 | 16/11/2011 | 140 |
| 5 | Huấn luyện | 468 | 17/11/2011 | 16/03/2012 | 120 |
| 6 | Huấn luyện | 495 | 16/03/2012 | 12/06/2012 | 88 |
| 7 | Huấn luyện | 491 | 12/06/2012 | 31/08/2012 | 80 |
| 8 | Kiểm tra | 539 | 06/09/2012 | 24/11/2012 | 79 |
| 9 | Kiểm tra | 550 | 24/11/2012 | 17/02/2013 | 85 |
| 10 | Kiểm tra | 585 | 17/02/2013 | 23/04/2013 | 65 |
| 11 | Kiểm tra | 560 | 23/04/2013 | 04/08/2013 | 103 |
| 12 | Kiểm tra | 559 | 04/08/2013 | 16/12/2013 | 134 |
| 13 | Kiểm tra | 499 | 17/12/2013 | 22/06/2014 | 187 |
| 14 | Kiểm tra | 440 | 22/06/2014 | 03/10/2015 | 468 |

_Bảng thống kê Snapshot của Bitcoin-OTC, mỗi Snapshot có 2.000 Edge._

| Snapshot | Tập | Số node | Từ ngày | Đến ngày | Số ngày |
| --- | --- | --- | --- | --- | --- |
| 1 | Huấn luyện | 815 | 08/11/2010 | 04/06/2011 | 208 |
| 2 | Huấn luyện | 1.007 | 04/06/2011 | 27/10/2011 | 146 |
| 3 | Huấn luyện | 791 | 27/10/2011 | 03/06/2012 | 220 |
| 4 | Huấn luyện | 862 | 03/06/2012 | 23/09/2012 | 111 |
| 5 | Huấn luyện | 970 | 23/09/2012 | 24/12/2012 | 92 |
| 6 | Kiểm tra | 1.089 | 05/02/2013 | 17/04/2013 | 71 |
| 7 | Kiểm tra | 992 | 17/04/2013 | 21/07/2013 | 95 |
| 8 | Kiểm tra | 787 | 21/07/2013 | 04/10/2013 | 74 |
| 9 | Kiểm tra | 1.046 | 04/10/2013 | 26/02/2014 | 145 |
| 10 | Kiểm tra | 809 | 26/02/2014 | 27/11/2014 | 274 |

Với số Edge bằng nhau, các Snapshot kéo dài rất khác nhau: từ 24 đến 468 ngày ở Bitcoin-Alpha và từ 71 đến 274 ngày ở Bitcoin-OTC. Ngoài ra, mỗi Snapshot chỉ chứa một phần nhỏ số node của mạng: 423–671 trên 3.783 node ở Bitcoin-Alpha và 787–1.089 trên 5.881 node ở Bitcoin-OTC. Vì vậy, mô hình cần ghi nhớ trạng thái của một node qua những Snapshot mà node đó không xuất hiện. Hai bảng chỉ tính Edge thật. Trong thực nghiệm, tập kiểm tra còn có các Edge bất thường nhân tạo được thêm vào, nên ranh giới giữa các Snapshot kiểm tra thay đổi.

Đặc điểm cuối cùng là cấu trúc cụm, tức mức độ các node tụ lại thành những nhóm kết nối với nhau nhiều hơn với phần còn lại. Để tìm các nhóm này, báo cáo dùng spectral clustering, phương pháp biểu diễn mỗi node bằng các vector riêng của một ma trận dựng từ đồ thị rồi gom những node có biểu diễn gần nhau. Phép phân cụm chạy trên đồ thị gồm mọi Edge của mạng, với 42 cụm, bằng số cụm dùng khi tạo Edge bất thường nhân tạo. Kết quả phụ thuộc giá trị khởi tạo ngẫu nhiên (seed), nên các tỉ lệ dưới đây được tính với 5 seed.

![Số node của từng cụm trong 42 cụm của Bitcoin-Alpha và Bitcoin-OTC, trục dọc dùng thang log](figures/cluster-sizes.png)

_Hình 5. Số node của từng cụm, xếp từ lớn đến nhỏ, với một seed._

Kích thước các cụm rất chênh lệch. Trong lần phân cụm ở hình trên, cụm lớn nhất có 1.522 node ở Bitcoin-Alpha và 2.460 node ở Bitcoin-OTC, tức 40,2% và 41,8% số node của mạng. Sáu cụm lớn nhất chứa 84,1% và 88,0% số node. Trong khi đó, 31 cụm ở Bitcoin-Alpha và 23 cụm ở Bitcoin-OTC có dưới 20 node.

Bảng dưới đây so sánh hai loại cặp node: các Edge thật, và các cặp node bất kỳ.

_Bảng tỉ lệ cặp node nối hai cụm khác nhau, thấp nhất và cao nhất qua 5 seed._

| Loại cặp node | Bitcoin-Alpha | Bitcoin-OTC |
| --- | --- | --- |
| Edge thật | 27,3–28,0% | 25,5–27,2% |
| Cặp node bất kỳ | 79,3–79,9% | 71,7–77,4% |

Nếu các Edge được nối ngẫu nhiên, hai dòng của bảng sẽ gần bằng nhau. Thực tế, gần ba phần tư số Edge thật nằm gọn trong một cụm, trong khi phần lớn cặp node bất kỳ nằm ở hai cụm khác nhau. Như vậy, người dùng chủ yếu đánh giá những người cùng cụm.

Đây là nền tảng của cách tạo Injected anomaly, tức Edge bất thường nhân tạo. Edge anomaly là Edge không khớp với cấu trúc của đồ thị, và cấu trúc rõ nhất ở đây là các cụm. Vì vậy, một Edge nối hai node chưa từng có quan hệ, lại nằm ở hai cụm khác nhau, là ví dụ hợp lý cho một Edge không khớp. Tuy nhiên, dấu hiệu này không tuyệt đối: hơn một phần tư số Edge thật cũng nối hai cụm khác nhau. Mô hình không thể chỉ dựa vào ranh giới giữa các cụm để phân biệt hai loại Edge.

Dữ liệu này có bốn giới hạn cần nhớ khi đọc kết quả. Thứ nhất, hai mạng không có nhãn bất thường thật, nên việc đánh giá phải dựa vào Injected anomaly. Kết quả vì thế chỉ cho biết mô hình nhận ra loại Edge nhân tạo này tới đâu, chưa cho biết mô hình có nhận ra bất thường thật hay không. Thứ hai, mọi Edge thật được coi là bình thường. Nếu trong đó có Edge bất thường, mô hình học nhầm chúng khi huấn luyện, và bị tính là báo nhầm khi phát hiện đúng chúng lúc kiểm tra. Thứ ba, đồ thị không giữ điểm số, chiều và số lần đánh giá, nên mô hình bỏ qua những dấu hiệu có thể có ích, chẳng hạn một loạt Rating âm. Thứ tư, hai mạng rất giống nhau về nguồn gốc, thời gian và phân bố bậc, nên kết quả trên chúng chưa đại diện cho các loại đồ thị động khác.

### 6.2. Thiết lập thực nghiệm

Thực nghiệm trả lời hai câu hỏi về Attention-based Temporal GCN, mô hình gán Anomaly score (điểm bất thường) cho từng cạnh (Edge) của một đồ thị thay đổi theo thời gian. Câu hỏi thứ nhất là mô hình phát hiện Edge anomaly, tức Edge không khớp với cấu trúc của đồ thị, tới mức nào. Câu hỏi này được trả lời bằng độ đo AUC của phiên bản dùng contextual attention. Câu hỏi thứ hai là contextual attention, một thành phần của mô hình, đóng góp gì, được trả lời bằng cách so sánh hai phiên bản của mô hình trên cùng dữ liệu.

**Chia dữ liệu.** Các cạnh (Edge) được sắp xếp theo thời điểm xuất hiện. Nửa đầu dùng làm tập huấn luyện, nửa sau dùng làm tập kiểm tra, không có tập validation, tức tập dữ liệu riêng để chọn hyperparameter. Mỗi tập được chia thành một chuỗi Snapshot, mỗi Snapshot là đồ thị tạo bởi một khối Edge liên tiếp. Ở đây các khối có số Edge cố định, gọi là Edge-count snapshot: 1.000 Edge với Bitcoin-Alpha và 2.000 Edge với Bitcoin-OTC. Khi số Edge không chia hết, phần dư ở cuối tạo thành một Snapshot nhỏ hơn nếu có ít nhất nửa khối, ngược lại bị bỏ. Vì vậy, tập huấn luyện gồm 7 Snapshot với 7.000 trên 7.062 Edge ở Bitcoin-Alpha và 5 Snapshot với 10.000 trên 10.746 Edge ở Bitcoin-OTC. Tập kiểm tra được chia sau khi đã thêm các Edge bất thường nhân tạo, nên số Snapshot của nó phụ thuộc vào tỉ lệ thêm vào: 7–8 Snapshot ở Bitcoin-Alpha và 5–6 Snapshot ở Bitcoin-OTC.

**Injected anomaly.** Hai tập dữ liệu không có nhãn bất thường thật. Vì vậy, các Injected anomaly được tiêm vào tập kiểm tra theo quy trình của NetWalk[^netwalk]. Đây là những Edge nhân tạo nối hai người dùng chưa từng đánh giá nhau, với số lượng bằng 1%, 5% hoặc 10% số Edge của tập kiểm tra. Để các Edge này trái với cấu trúc của mạng, đồ thị được phân thành 42 cụm, và các cặp người dùng được chọn theo kết quả phân cụm nhằm nối hai cụm khác nhau. Mã nguồn tiền xử lý dữ liệu và tiêm Injected anomaly được chuyển thể từ mã nguồn công khai của mô hình TADDY[^yixinliu233-taddy], trong đó có bước phân cụm này.

**Hai phiên bản mô hình.** Mô hình có kiến trúc và cách huấn luyện lấy từ bài AddGraph[^addgraph]. Mô hình lưu trạng thái ẩn của mỗi đỉnh (node), tức vector tóm tắt lịch sử của node đó, sau từng Snapshot. Trước khi xử lý một Snapshot mới, mô hình gộp các trạng thái ẩn gần nhất thành một vector. Có hai cách gộp. Contextual attention tính một tổng có trọng số, trong đó trọng số được học từ dữ liệu. Mean pooling lấy trung bình cộng, tức mọi Snapshot có trọng số bằng nhau và không có gì để học. Thực nghiệm dùng hai phiên bản ứng với hai cách gộp này: phiên bản contextual attention là thiết kế gốc của AddGraph, phiên bản mean pooling là mốc đối chiếu. Mọi thành phần khác của hai phiên bản giống nhau, nên chênh lệch giữa chúng cho biết việc học trọng số có ích hay không.

**Hyperparameter.** Bảng dưới đây liệt kê các giá trị được đặt trước, dùng chung cho cả hai tập dữ liệu và cả hai phiên bản.

| Hyperparameter | Giá trị |
| --- | --- |
| Số lớp GCN (mạng tích chập đồ thị), $L$ | 3 |
| Số chiều của trạng thái ẩn, $d$ | 100 |
| Số Snapshot gần nhất được gộp, $\omega$ | 3 |
| Độ dốc $\beta$ và ngưỡng $\mu$ của hàm tính Anomaly score (điểm bất thường của Edge) | 1,0 và 0,3 |
| Margin $\gamma$, khoảng cách tối thiểu cần đạt giữa điểm của Edge thật và của Edge không có thật | 0,6 |
| Hệ số điều chuẩn $L_2$, $\lambda$, mức phạt khi tham số quá lớn | $5 \times 10^{-7}$ |
| Dropout, tỉ lệ giá trị bị tắt ngẫu nhiên khi huấn luyện | 0 |
| Số Negative sample (Edge không có thật) cho mỗi Edge thật | 1 |
| Thuật toán tối ưu | Adam |
| Tốc độ học | 0,001 |
| Số epoch, tức số lượt duyệt toàn bộ tập huấn luyện | 100 |

Các giá trị $L$, $d$, $\beta$, $\mu$, $\gamma$, $\lambda$ và tốc độ học lấy theo thiết lập của bài AddGraph gốc cho UCI Message, một mạng tin nhắn giữa các sinh viên. Riêng dropout được đặt bằng 0 thay vì 0,2 như bài gốc.

**Cách đo.** Mô hình chỉ trả về điểm, nên cần một ngưỡng $\tau$ để quyết định Edge nào bị báo là bất thường. Với mỗi ngưỡng, có hai tỉ lệ cần quan tâm. TPR (true positive rate), còn gọi là recall, là tỉ lệ Injected anomaly được phát hiện. FPR (false positive rate) là tỉ lệ Edge thật bị báo nhầm. Gọi $\mathcal{P}$ là tập Injected anomaly, $\mathcal{N}$ là tập Edge thật và $f(u)$ là Anomaly score của Edge $u$. Hai tỉ lệ được định nghĩa như sau:

$$\mathrm{TPR}(\tau) = \frac{\left|\lbrace u \in \mathcal{P} : f(u) \ge \tau \rbrace\right|}{|\mathcal{P}|}$$

$$\mathrm{FPR}(\tau) = \frac{\left|\lbrace v \in \mathcal{N} : f(v) \ge \tau \rbrace\right|}{|\mathcal{N}|}$$

Khi hạ dần ngưỡng, các cặp giá trị (FPR, TPR) vẽ nên đường cong ROC. Hai độ đo của báo cáo đều dựa trên đường cong này.

**AUC** (Area Under the ROC Curve) là diện tích dưới đường cong ROC, dùng để trả lời câu hỏi thứ nhất. Giá trị này bằng xác suất để một Injected anomaly chọn ngẫu nhiên có điểm cao hơn một Edge thật chọn ngẫu nhiên, trong đó trường hợp bằng điểm được tính một nửa. AUC bằng 1 khi mọi Injected anomaly đều có điểm cao hơn mọi Edge thật, và bằng 0,5 khi mô hình chấm điểm ngẫu nhiên. AUC được tính riêng cho từng Snapshot kiểm tra $t$, với tập Injected anomaly $\mathcal{P}^t$ và tập Edge thật $\mathcal{N}^t$ của Snapshot đó, rồi lấy trung bình trên $T_{\mathrm{test}}$ Snapshot kiểm tra:

$$\mathrm{AUC}^t = \frac{1}{|\mathcal{P}^t| |\mathcal{N}^t|} \sum_{u \in \mathcal{P}^t} \sum_{v \in \mathcal{N}^t} \left( \mathbf{1}[f(u) \gt f(v)] + \frac{1}{2} \mathbf{1}[f(u) = f(v)] \right)$$

$$\mathrm{AUC} = \frac{1}{T_{\mathrm{test}}} \sum_{t=1}^{T_{\mathrm{test}}} \mathrm{AUC}^t$$

Ký hiệu $\mathbf{1}[\cdot]$ bằng 1 khi điều kiện trong ngoặc đúng và bằng 0 khi sai. Ở hai công thức này, $t$ đánh số các Snapshot của riêng tập kiểm tra.

**FPR@recall 0,8** là tỉ lệ Edge thật bị báo nhầm khi mô hình đã phát hiện được 80% số Injected anomaly, dùng để so sánh hai phiên bản. Ngưỡng được chọn là điểm đầu tiên trên đường cong ROC có TPR từ 0,8 trở lên, tức ngưỡng cao nhất đạt yêu cầu này, không nội suy giữa hai điểm liền nhau. Ký hiệu ngưỡng đó là $\tau^{\ast}$, độ đo cần tìm là $\mathrm{FPR}(\tau^{\ast})$ với:

$$\tau^{\ast} = \max \lbrace \tau : \mathrm{TPR}(\tau) \ge 0{,}8 \rbrace$$

Giá trị này càng thấp càng tốt. Khác với AUC, độ đo này được tính một lần trên điểm của mọi Edge kiểm tra gộp lại, không tính riêng từng Snapshot. Mô hình được kiểm tra sau mỗi 10 epoch, và kết quả được báo cáo ở epoch 100.

**Số lần chạy và phần cứng.** Hai tập dữ liệu, ba tỉ lệ Injected anomaly và hai phiên bản mô hình tạo thành 12 cấu hình. Mỗi cấu hình được chạy 5 lần với 5 seed khác nhau, trong đó seed là giá trị khởi tạo bộ sinh số ngẫu nhiên, tổng cộng 60 lần chạy. Mọi lần chạy dùng GPU NVIDIA T4 trên Google Colab ở chế độ tất định (deterministic). Ở chế độ này, chạy lại cùng một cấu hình với cùng seed cho ra cùng một kết quả, nên khác biệt giữa các lần chạy chỉ đến từ seed.

### 6.3. Kết quả

Các giá trị dưới đây là trung bình qua 5 seed, tức 5 lần chạy với giá trị khởi tạo ngẫu nhiên khác nhau, đo sau 100 epoch, tức 100 lượt duyệt toàn bộ tập huấn luyện. Số đứng sau dấu ± là độ lệch chuẩn giữa 5 seed. Tỉ lệ 1%, 5% và 10% là tỉ lệ Injected anomaly, tức Edge bất thường nhân tạo, được thêm vào tập kiểm tra. Mã nguồn và kết quả của các lần chạy nằm trong notebook thực nghiệm đi kèm[^notebook].

**Mô hình phát hiện Edge anomaly tới mức nào?** Câu hỏi này được trả lời bằng AUC của phiên bản dùng contextual attention. Độ đo này cho biết mô hình xếp Edge bất thường cao hơn Edge thật tốt tới đâu, với 1 là hoàn hảo. Bảng dưới đây đặt kết quả cạnh ba mốc: mức ngẫu nhiên 0,5, NetWalk[^netwalk], phương pháp phân cụm biểu diễn học từ bước đi ngẫu nhiên, và StrGNN[^strgnn], phương pháp phân loại Edge dựa trên đồ thị con quanh nó. Số của NetWalk và StrGNN lấy từ bài StrGNN, không phải chạy lại.

_Bảng kết quả phát hiện Edge anomaly, đo bằng AUC (càng cao càng tốt)._

| Tập dữ liệu | Tỉ lệ | Mô hình của báo cáo | Ngẫu nhiên | NetWalk | StrGNN |
| --- | --- | --- | --- | --- | --- |
| Bitcoin-Alpha | 1% | 0,6102 ± 0,0841 | 0,5 | 0,8385 | 0,8574 |
| Bitcoin-Alpha | 5% | 0,5972 ± 0,0783 | 0,5 | 0,8357 | 0,8667 |
| Bitcoin-Alpha | 10% | 0,5968 ± 0,0962 | 0,5 | 0,8350 | 0,8627 |
| Bitcoin-OTC | 1% | 0,7023 ± 0,1520 | 0,5 | 0,7785 | 0,9012 |
| Bitcoin-OTC | 5% | 0,7192 ± 0,1621 | 0,5 | 0,7694 | 0,8775 |
| Bitcoin-OTC | 10% | 0,7089 ± 0,1682 | 0,5 | 0,7534 | 0,8836 |

AUC trung bình cao hơn mức ngẫu nhiên ở cả sáu cấu hình, rõ hơn ở Bitcoin-OTC. Tuy nhiên, kết quả thấp hơn cả hai phương pháp được so sánh. So với NetWalk, mức chênh là 0,23–0,24 trên Bitcoin-Alpha nhưng chỉ 0,04–0,08 trên Bitcoin-OTC. So với StrGNN, mức chênh là 0,25–0,27 trên Bitcoin-Alpha và 0,16–0,20 trên Bitcoin-OTC. Với AddGraph[^addgraph], công trình gốc của mô hình này, bài TADDY[^taddy] công bố AUC 0,8665, 0,8403 và 0,8498 trên Bitcoin-Alpha, 0,8352, 0,8455 và 0,8592 trên Bitcoin-OTC, cao hơn kết quả ở đây từ 0,13 đến 0,26.

Các mức chênh này chưa cho phép kết luận kiến trúc Attention-based Temporal GCN kém hơn các phương pháp kia. Bài StrGNN cũng dùng nửa đầu số Edge để huấn luyện và tiêm Injected anomaly theo NetWalk, nhưng không nêu kích thước Snapshot, tức số Edge của mỗi đồ thị trong chuỗi. Bài TADDY không nêu chi tiết cách chạy AddGraph. Kích thước Snapshot trong bài TADDY là 2.000 Edge cho Bitcoin-Alpha và 1.000 Edge cho Bitcoin-OTC, ngược với thực nghiệm ở đây. Vì vậy, chưa xác định được phần nào của mức chênh đến từ mô hình và phần nào đến từ khác biệt trong thiết lập.

Bảng trên chỉ cho thấy kết quả ở epoch 100. Hình dưới đây cho thấy AUC thay đổi thế nào trong quá trình huấn luyện.

![AUC của phiên bản contextual attention theo epoch, từng seed và trung bình 5 seed, trên sáu cấu hình](figures/auc-by-epoch.png)

_Hình 6. AUC theo epoch của phiên bản contextual attention. Tiêu đề mỗi ô gồm tập dữ liệu và tỉ lệ Injected anomaly. Đường đứt nét là AUC của AddGraph do bài TADDY công bố._

Hai mạng có diễn biến khác nhau. Trên Bitcoin-OTC, AUC trung bình tăng từ 0,42–0,43 ở epoch 10 lên khoảng 0,76 ở epoch 70, giảm xuống 0,65–0,69 ở epoch 90 rồi đạt 0,70–0,72 ở epoch 100. Trên Bitcoin-Alpha, AUC trung bình cao nhất ngay ở epoch 20, với 0,68–0,71, giảm xuống 0,46–0,50 ở epoch 70 rồi tăng trở lại. Các seed cũng cách xa nhau: ở epoch 100, AUC của từng seed nằm trong khoảng 0,49–0,71 trên Bitcoin-Alpha và 0,44–0,86 trên Bitcoin-OTC. Một số seed có lúc vượt giá trị AddGraph do bài TADDY công bố: hai trong năm seed ở mọi tỉ lệ trên Bitcoin-OTC, và hai seed ở tỉ lệ 5% trên Bitcoin-Alpha với mức vượt rất nhỏ.

Như vậy, AUC chưa ổn định sau 100 epoch, và giá trị đo được phụ thuộc vào thời điểm dừng. Báo cáo vẫn dùng epoch 100, mốc đã chọn trước khi chạy. Chọn epoch có AUC cao nhất sẽ cho kết quả đẹp hơn thực tế, vì lựa chọn đó dựa vào chính tập kiểm tra.

**Contextual attention đóng góp gì?** Câu hỏi này được trả lời bằng FPR@recall 0,8, tỉ lệ Edge thật bị báo nhầm khi mô hình đã phát hiện 80% số Injected anomaly. Phiên bản contextual attention, gộp các Snapshot gần nhất bằng trọng số học được, được so với phiên bản mean pooling, lấy trung bình cộng các Snapshot đó. Hai phiên bản được ghép cặp theo seed: với mỗi seed, hiệu được tính giữa hai lần chạy có cùng dữ liệu và cùng seed, rồi lấy trung bình và độ lệch chuẩn của 5 hiệu. Hiệu âm nghĩa là contextual attention báo nhầm ít hơn.

_Bảng so sánh contextual attention với mean pooling, đo bằng FPR@recall 0,8 (càng thấp càng tốt)._

| Tập dữ liệu | Tỉ lệ | Contextual attention | Mean pooling | Hiệu theo cặp | Số seed contextual attention tốt hơn |
| --- | --- | --- | --- | --- | --- |
| Bitcoin-Alpha | 1% | 0,6313 | 0,6636 | −0,0323 ± 0,1524 | 3/5 |
| Bitcoin-Alpha | 5% | 0,6396 | 0,6745 | −0,0349 ± 0,1825 | 3/5 |
| Bitcoin-Alpha | 10% | 0,6378 | 0,6551 | −0,0173 ± 0,1556 | 3/5 |
| Bitcoin-OTC | 1% | 0,4348 | 0,6710 | −0,2362 ± 0,2758 | 4/5 |
| Bitcoin-OTC | 5% | 0,4221 | 0,6307 | −0,2086 ± 0,2663 | 4/5 |
| Bitcoin-OTC | 10% | 0,4350 | 0,6327 | −0,1977 ± 0,2757 | 4/5 |

Hiệu trung bình âm ở cả sáu cấu hình. Trên Bitcoin-OTC, contextual attention giảm tỉ lệ báo nhầm khoảng 0,20–0,24. Trên Bitcoin-Alpha, hai phiên bản gần như ngang nhau, với mức giảm chỉ 0,02–0,03.

Hình dưới đây vẽ đường cong ROC của từng lần chạy. Mỗi điểm trên đường cong ứng với một ngưỡng điểm, cho biết tỉ lệ Injected anomaly được phát hiện (TPR, còn gọi là recall) và tỉ lệ Edge thật bị báo nhầm (FPR) tại ngưỡng đó. Đường cong càng gần góc trên bên trái càng tốt. FPR@recall 0,8 là giá trị trên trục ngang tại nơi đường cong chạm mức recall 0,8.

![Đường cong ROC của từng seed ở epoch 100, cho phiên bản contextual attention và mean pooling, trên sáu cấu hình](figures/roc-curves.png)

_Hình 7. Đường cong ROC ở epoch 100, mỗi đường là một seed, tính trên mọi Edge của tập kiểm tra. Tiêu đề mỗi ô gồm tập dữ liệu và tỉ lệ Injected anomaly._

Trên Bitcoin-OTC, ba seed của contextual attention nằm tách hẳn về phía góc trên bên trái, nhưng một seed khác gần như trùng với đường ngẫu nhiên. Các seed của mean pooling nằm giữa hai nhóm này. Trên Bitcoin-Alpha, đường cong của hai phiên bản đan xen nhau. Riêng một seed của mean pooling nằm dưới đường ngẫu nhiên rõ rệt, tức mô hình xếp Edge thật cao hơn Injected anomaly.

Tuy nhiên, số liệu chưa đủ để kết luận contextual attention có giúp ích hay không. Trong mọi cấu hình, độ lệch chuẩn của hiệu lớn hơn độ lớn của hiệu trung bình, tức mức chênh thay đổi theo seed nhiều hơn chính mức chênh đó. Ở mỗi cấu hình cũng có ít nhất một seed mà mean pooling tốt hơn. Với 5 seed, kết quả chỉ cho thấy một xu hướng nghiêng về contextual attention trên Bitcoin-OTC.

### 6.4. Thảo luận

**Vì sao AUC thấp?** Câu hỏi thứ nhất là mô hình phát hiện Edge anomaly, tức Edge không khớp với cấu trúc của đồ thị, tới mức nào. AUC, độ đo cho biết mô hình xếp Edge bất thường cao hơn Edge thật tốt tới đâu, chỉ cao hơn mức ngẫu nhiên ở mức vừa phải. Một nguyên nhân nhiều khả năng nằm ở cách chấm điểm. Mô hình chấm một Edge bằng trạng thái của hai node ở hai đầu, sau khi mạng tích chập đồ thị (Graph Convolutional Network, GCN) đã đọc Snapshot chứa chính Edge đó.

Khi huấn luyện, Edge thật luôn nằm trong đồ thị mà GCN đọc, còn Negative sample, tức Edge không có thật dùng để đối chiếu, thì không. Mô hình vì thế có thể học một quy tắc đơn giản: hai node được nối với nhau trong Snapshot hiện tại thì điểm thấp. Khi kiểm tra, quy tắc này phản tác dụng. Injected anomaly, tức Edge bất thường nhân tạo, cũng nằm trong Snapshot, nên dễ được chấm như Edge thật.

Một phép đo chẩn đoán ủng hộ cách giải thích này. Sau 100 epoch, tức 100 lượt duyệt tập huấn luyện, mô hình được giữ nguyên và chấm tập kiểm tra hai lần: một lần như bình thường, một lần bỏ các Injected anomaly của Snapshot đang chấm khỏi đồ thị mà GCN đọc. Kết quả của phép đo nằm trong notebook thực nghiệm đi kèm[^notebook].

_Bảng AUC của phép đo chẩn đoán, phiên bản contextual attention, trung bình 3 seed._

| Tập dữ liệu | Tỉ lệ | Giữ Injected anomaly trong GCN | Bỏ Injected anomaly khỏi GCN |
| --- | --- | --- | --- |
| Bitcoin-Alpha | 1% | 0,6325 | 0,9195 |
| Bitcoin-Alpha | 5% | 0,6281 | 0,9263 |
| Bitcoin-OTC | 1% | 0,7050 | 0,8676 |
| Bitcoin-OTC | 10% | 0,7200 | 0,8705 |

Khi bỏ Injected anomaly, AUC tăng thêm từ 0,15 đến 0,30. Như vậy, việc Injected anomaly có mặt trong đồ thị đầu vào làm điểm của chúng gần với điểm của Edge thật hơn nhiều.

Phép đo này có ba giới hạn. Thứ nhất, muốn biết phải bỏ Edge nào thì cần nhãn của Injected anomaly, mà khi sử dụng thật không có nhãn. Vì vậy, các giá trị ở cột cuối chỉ dùng để chẩn đoán, không phải kết quả mà mô hình đạt được. Thứ hai, Edge thật vẫn được giữ trong đồ thị. AUC cao ở cột cuối vì thế có thể đến phần lớn từ chính quy tắc đơn giản nói trên, và không chứng tỏ mô hình đã hiểu cấu trúc của mạng. Thứ ba, phép đo chỉ gồm bốn cấu hình với 3 seed, và AUC được tính gộp trên mọi Edge kiểm tra, nên không so trực tiếp được với bảng kết quả chính.

Cách chấm điểm này có sẵn trong thiết kế của AddGraph[^addgraph]. Do đó, phép đo giúp giải thích vì sao AUC ở đây thấp, nhưng chưa giải thích vì sao số AddGraph do bài TADDY[^taddy] công bố lại cao hơn.

**Contextual attention có giúp ích không?** Câu hỏi thứ hai so sánh contextual attention, cách gộp các Snapshot gần nhất bằng trọng số học được, với mean pooling, cách lấy trung bình cộng. Kết quả nghiêng về contextual attention trên Bitcoin-OTC nhưng chưa đủ để kết luận. Có ba lý do khiến phép so sánh này khó cho câu trả lời rõ ràng. Thứ nhất, hai phiên bản dùng chung cách chấm điểm vừa phân tích. Nếu điểm của một Edge phụ thuộc chủ yếu vào việc Edge đó có trong Snapshot hiện tại, phần khác nhau giữa hai cách gộp lịch sử có ít cơ hội thể hiện. Đây là suy luận, vì phép đo chẩn đoán chỉ chạy trên phiên bản contextual attention. Thứ hai, tập huấn luyện chỉ có 7 Snapshot ở Bitcoin-Alpha và 5 Snapshot ở Bitcoin-OTC, nên mô hình có ít ví dụ để học Snapshot nào đáng chú ý. Thứ ba, mức dao động giữa các seed, tức các giá trị khởi tạo ngẫu nhiên, lớn hơn mức chênh cần đo.

**Giới hạn của thí nghiệm.** Ngoài các điểm trên, kết quả cần được đọc cùng bốn giới hạn sau.

- **Ít lần chạy.** Mỗi cấu hình chỉ có 5 seed. Sau 100 epoch, độ lệch chuẩn của AUC giữa 5 seed nằm trong khoảng 0,0783–0,0962 trên Bitcoin-Alpha và 0,1520–0,1682 trên Bitcoin-OTC, nên giá trị trung bình cần được xem cùng với độ lệch chuẩn này.
- **Thời điểm dừng cố định.** AUC còn thay đổi mạnh theo epoch, nên một mốc dừng khác có thể cho kết quả khác. Không có tập dữ liệu riêng để chọn mốc tốt hơn mà không nhìn vào tập kiểm tra.
- **Hyperparameter không được tinh chỉnh.** Phần lớn giá trị lấy theo thiết lập của bài AddGraph cho một mạng tin nhắn, và có thể chưa phù hợp với mạng Bitcoin.
- **So sánh gián tiếp.** Các giá trị của NetWalk, StrGNN và AddGraph lấy từ những bài đã công bố, không chạy lại trên cùng Snapshot và cùng Injected anomaly.

## 7. Kết luận

Báo cáo nghiên cứu bài toán phát hiện Edge anomaly, tức những cạnh (Edge) không khớp với cấu trúc của một đồ thị thay đổi theo thời gian. Hướng tiếp cận là Attention-based Temporal GCN với kiến trúc và cách huấn luyện lấy từ AddGraph: GCN đọc cấu trúc của từng Snapshot, contextual attention tóm tắt các Snapshot gần nhất và GRU kết hợp hai nguồn thông tin đó. Mô hình không cần nhãn bất thường, nhưng giả định mọi Edge trong tập huấn luyện là bình thường. So với bài AddGraph, mô hình đã chạy khác ở ba điểm. Thứ nhất, mô hình không dùng dropout, kỹ thuật tắt ngẫu nhiên một phần giá trị khi huấn luyện. Thứ hai, việc huấn luyện dừng sau 100 epoch thay vì tới khi hội tụ. Thứ ba, các Negative sample, tức Edge không có thật dùng để đối chiếu, không được trùng với bất kỳ Edge thật nào đã xuất hiện trước đó. Một số chi tiết bài không nêu, như số Snapshot được xem lại, do báo cáo tự chọn.

Với câu hỏi thứ nhất, mô hình phát hiện Edge anomaly tốt hơn mức ngẫu nhiên về trung bình trên cả hai mạng tin cậy Bitcoin, nhưng ở mức khiêm tốn. AUC trung bình đạt khoảng 0,60–0,61 trên Bitcoin-Alpha và 0,70–0,72 trên Bitcoin-OTC. Các giá trị này thấp hơn số đã công bố của NetWalk và StrGNN, và thấp hơn số AddGraph trong bài TADDY. Do thiết lập giữa các bài không hoàn toàn giống nhau, mức chênh này chưa cho phép kết luận kiến trúc kém hơn. AUC cũng còn thay đổi nhiều theo số epoch, nên kết quả phụ thuộc vào thời điểm dừng huấn luyện. Một phép đo chẩn đoán, có dùng nhãn của Edge bất thường nhân tạo, chỉ ra một nguyên nhân nhiều khả năng: Edge cần chấm đã nằm trong đồ thị mà GCN đọc, nên Edge bất thường nhân tạo dễ được chấm như Edge thật.

Với câu hỏi thứ hai, contextual attention báo nhầm ít hơn mean pooling về trung bình, với chênh lệch đáng chú ý trên Bitcoin-OTC và rất nhỏ trên Bitcoin-Alpha. Do kết quả dao động mạnh giữa 5 lần chạy, chưa thể kết luận thành phần này có giúp ích hay không.

Nhìn rộng hơn, ba khoảng trống vẫn còn để ngỏ. StrGNN và AddGraph chưa đo riêng đóng góp của phần xử lý thời gian, và thực nghiệm ở đây cũng chưa trả lời dứt khoát được cho contextual attention. Việc đánh giá còn dựa nhiều vào bất thường nhân tạo, nên chưa rõ mô hình làm việc thế nào với bất thường thật. Cuối cùng, các số đã công bố được đo với thiết lập khác nhau hoặc không được mô tả đủ, nên khó so sánh công bằng giữa các phương pháp.

Từ đó, báo cáo đề xuất bốn hướng tiếp theo:

1. Chấm Edge bằng trạng thái của node ở Snapshot trước, khi GCN chưa đọc Edge đó. Hướng này nhắm vào nguyên nhân đã chẩn đoán và không cần biết trước Edge nào là bất thường. Tuy nhiên, đây là một thay đổi so với thiết kế của AddGraph và hiệu quả chưa được kiểm chứng, vì khi đó GCN cũng chưa đọc các Edge thật cần chấm.
2. Chạy thêm nhiều seed để trả lời chắc chắn hơn câu hỏi về contextual attention.
3. Chạy lại các phương pháp so sánh trên cùng Snapshot và cùng Edge bất thường nhân tạo, để biết phần nào của mức chênh đến từ mô hình.
4. Thử trên dữ liệu có nhãn bất thường thật, để biết kết quả có còn đúng ngoài bất thường nhân tạo hay không.

[^addgraph]: Li Zheng, Zhenpeng Li, Jian Li, Zhao Li, Jun Gao. "AddGraph: Anomaly Detection in Dynamic Graph Using Attention-based Temporal GCN". Proceedings of the Twenty-Eighth International Joint Conference on Artificial Intelligence (IJCAI-19), tr. 4419–4425, 2019.

[^strgnn]: Lei Cai, Zhengzhang Chen, Chen Luo, Jiaping Gui, Jingchao Ni, Ding Li, Haifeng Chen. "Structural Temporal Graph Neural Networks for Anomaly Detection in Dynamic Graphs". arXiv:2005.07427v2, 2020.

[^evolvegcn]: Aldo Pareja, Giacomo Domeniconi, Jie Chen, Tengfei Ma, Toyotaro Suzumura, Hiroki Kanezashi, Tim Kaler, Tao B. Schardl, Charles E. Leiserson. "EvolveGCN: Evolving Graph Convolutional Networks for Dynamic Graphs". AAAI 2020 (bản arXiv:1902.10191v3).

[^netwalk]: Wenchao Yu, Wei Cheng, Charu C. Aggarwal, Kai Zhang, Haifeng Chen, Wei Wang. "NetWalk: A Flexible Deep Embedding Approach for Anomaly Detection in Dynamic Networks". KDD '18: The 24th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining, tr. 2672–2681, 2018. https://doi.org/10.1145/3219819.3220024

[^gcn]: Thomas N. Kipf, Max Welling. "Semi-Supervised Classification with Graph Convolutional Networks". ICLR 2017 (arXiv:1609.02907).

[^gru]: Junyoung Chung, Caglar Gulcehre, KyungHyun Cho, Yoshua Bengio. "Empirical Evaluation of Gated Recurrent Neural Networks on Sequence Modeling". NIPS 2014 Deep Learning and Representation Learning Workshop (arXiv:1412.3555).

[^attention]: Dzmitry Bahdanau, Kyunghyun Cho, Yoshua Bengio. "Neural Machine Translation by Jointly Learning to Align and Translate". ICLR 2015 (arXiv:1409.0473).

[^kumar2016]: Srijan Kumar, Francesca Spezzano, V.S. Subrahmanian, Christos Faloutsos. "Edge Weight Prediction in Weighted Signed Networks". IEEE 16th International Conference on Data Mining (ICDM), tr. 221–230, 2016.

[^rev2]: Srijan Kumar, Bryan Hooi, Disha Makhija, Mohit Kumar, V.S. Subrahmanian, Christos Faloutsos. "REV2: Fraudulent User Prediction in Rating Platforms". Proceedings of the Eleventh ACM International Conference on Web Search and Data Mining (WSDM), tr. 333–341, 2018.

[^yixinliu233-taddy]: Yue Tan. Repo `yixinliu233/TADDY_pytorch`, commit `dfe15dd`, giấy phép MIT, 2021. https://github.com/yixinliu233/TADDY_pytorch.

[^taddy]: Yixin Liu, Shirui Pan, Yu Guang Wang, Fei Xiong, Liang Wang, Qingfeng Chen, Vincent CS Lee. "Anomaly Detection in Dynamic Graphs via Transformer". arXiv:2106.09876v2, 2021.

[^notebook]: Notebook thực nghiệm của báo cáo, mở trên Google Colab: https://colab.research.google.com/github/anthinh-io/bitcoin-temporal-gnn/blob/master/notebooks/addgraph_reproduction.ipynb

[^sigmoid]: Bài AddGraph in $\sigma(x) = 1 / (1 + e^x)$, hàm giảm khi $x$ tăng, trái với ý nghĩa của Anomaly score. Báo cáo dùng dạng chuẩn $1 / (1 + e^{-x})$.

[^margin]: Phần mã giả của bài AddGraph in dấu cộng trước điểm của Negative sample, còn công thức và lời giải thích trong bài dùng dấu trừ. Báo cáo dùng dấu trừ.

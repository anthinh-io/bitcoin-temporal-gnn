# NGHIÊN CỨU MẠNG NƠ-RON ĐỒ THỊ (GNN) TRONG PHÁT HIỆN BẤT THƯỜNG TRÊN ĐỒ THỊ ĐỘNG SỬ DỤNG ATTENTION-BASED TEMPORAL GCN

## 1. Tóm tắt

Báo cáo này nghiên cứu bài toán phát hiện bất thường trên đồ thị động, tức đồ thị có đỉnh (node) và cạnh (Edge) thay đổi theo thời gian. Đối tượng cần phát hiện là Edge anomaly, những Edge không khớp với cấu trúc đang tiến hoá của đồ thị. Bài toán khó vì mô hình phải hiểu cả cấu trúc lẫn sự thay đổi theo thời gian, trong khi nhãn bất thường rất khan hiếm.

Hướng tiếp cận là Attention-based Temporal GCN. Đồ thị động được chia thành một chuỗi Snapshot, mỗi Snapshot là đồ thị tạo bởi một khối Edge liên tiếp. Trong từng Snapshot, mạng tích chập đồ thị (Graph Convolutional Network, GCN) đọc cấu trúc của đồ thị. Cơ chế contextual attention tổng hợp thông tin từ những Snapshot gần nhất bằng các trọng số học được. Đơn vị hồi quy có cổng (Gated Recurrent Unit, GRU) kết hợp hai nguồn thông tin này. Từ kết quả đó, mô hình gán cho mỗi Edge một điểm bất thường, gọi là Anomaly score. Kiến trúc và cách huấn luyện lấy từ công trình AddGraph[^addgraph]. Cách huấn luyện này thuộc nhóm học bán giám sát (semi-supervised): không dùng nhãn bất thường, nhưng giả định mọi Edge trong tập huấn luyện là bình thường.

Báo cáo đặt hai câu hỏi trên hai mạng tin cậy Bitcoin-Alpha và Bitcoin-OTC: mô hình phát hiện Edge anomaly tới mức nào, và contextual attention đóng góp gì so với việc lấy trung bình đơn giản (mean pooling). Vì hai mạng không có nhãn bất thường thật, mô hình được kiểm tra bằng các Edge nhân tạo thêm vào dữ liệu, gọi là Injected anomaly. Chất lượng phát hiện được đo bằng AUC, độ đo cho biết mô hình xếp Edge bất thường cao hơn Edge thật tốt tới đâu, trong đó 1 là hoàn hảo và 0,5 là mức ngẫu nhiên. Mô hình đạt AUC trung bình khoảng 0,60–0,61 trên Bitcoin-Alpha và 0,70–0,72 trên Bitcoin-OTC. Kết quả này thấp hơn các giá trị mà bài TADDY[^taddy] công bố cho AddGraph trên cùng dữ liệu. Phiên bản dùng contextual attention báo nhầm ít hơn về trung bình, nhưng kết quả dao động mạnh giữa các lần chạy nên chưa đủ để kết luận về đóng góp của attention.

## 2. Giới thiệu

Nhiều hệ thống thực tế có thể được mô tả bằng một đồ thị thay đổi theo thời gian, trong đó mỗi đỉnh (node) là một đối tượng và mỗi cạnh (Edge) là một quan hệ. Trên đồ thị như vậy, một Edge anomaly là một Edge không khớp với cấu trúc đang tiến hoá của đồ thị. Một ví dụ là Edge xuất hiện giữa hai người dùng thuộc hai cộng đồng vốn tách biệt.

Mạng tin cậy Bitcoin là một trường hợp điển hình. Người dùng giao dịch ẩn danh, vì vậy họ dựa vào các đánh giá độ tin cậy lẫn nhau, gọi là Rating, để quyết định có tin một đối tác hay không. Một quan hệ đánh giá không khớp với cấu trúc chung của mạng vì thế là tín hiệu đáng được kiểm tra.

Bài toán này khó vì hai lý do chính[^addgraph]. Thứ nhất, bất thường không có một hình dạng cố định. Để nhận ra một Edge anomaly, mô hình phải xem xét đồng thời cấu trúc của đồ thị và sự thay đổi của nó theo thời gian. Thứ hai, nhãn bất thường rất khan hiếm, vì việc kiểm tra thủ công từng Edge tốn kém và thường không khả thi.

Một hướng tiếp cận tự nhiên là dùng một thành phần cho mỗi khó khăn. Attention-based Temporal GCN xử lý khó khăn thứ nhất bằng cách ghép một mạng nơ-ron đọc cấu trúc của đồ thị với một mạng nơ-ron ghi nhớ theo thời gian. Hướng tiếp cận này dùng thêm cơ chế attention để chọn ra những thời điểm gần đây đáng chú ý nhất. Với khó khăn thứ hai, mô hình coi mọi Edge trong tập huấn luyện là bình thường, rồi tự tạo ra các Edge không có thật để học cách phân biệt chúng với Edge thật.

Báo cáo này tìm câu trả lời cho hai câu hỏi trên hai mạng tin cậy Bitcoin-Alpha và Bitcoin-OTC:

1. Attention-based Temporal GCN phát hiện Edge anomaly tới mức nào?
2. Contextual attention, cơ chế gộp các thời điểm gần đây bằng trọng số học được, đóng góp gì so với mean pooling, tức lấy trung bình cộng trạng thái của node ở các thời điểm đó?

Kiến trúc và cách huấn luyện trong báo cáo lấy từ công trình AddGraph[^addgraph]. Phần đóng góp của báo cáo là đánh giá mô hình này trên hai mạng Bitcoin mà bài AddGraph chưa thử, so sánh trực tiếp contextual attention với mean pooling, và đo mức dao động của kết quả giữa các lần chạy.

Phần còn lại của báo cáo lần lượt điểm lại các công trình liên quan, trình bày cơ sở lý thuyết, mô tả phương pháp, báo cáo kết quả thực nghiệm và kết luận.

## 3. Công trình liên quan

Bốn công trình dưới đây đều học trên đồ thị động, tức đồ thị có đỉnh (node) và cạnh (Edge) thay đổi theo thời gian. Mỗi công trình trả lời theo một cách khác nhau cho câu hỏi: khi đồ thị thay đổi, mô hình cần cập nhật điều gì?

**StrGNN**[^strgnn] giải bài toán phát hiện Edge anomaly, tức những Edge không khớp với cấu trúc đang tiến hoá của đồ thị. Công trình này xuất phát từ một hạn chế của các phương pháp trước: chúng tập trung học biểu diễn cho từng node mà bỏ qua sự thay đổi cấu trúc ở vùng xung quanh. Ý tưởng chính của StrGNN là quan sát vùng lân cận của Edge qua một số thời điểm gần nhất. Nếu hai đầu của Edge và các node xung quanh vốn đã tương tác ngày càng nhiều, Edge mới là hợp lý. Nếu trước đó vùng này không có tương tác nào, Edge mới đáng ngờ hơn.

Để thực hiện ý tưởng này, StrGNN trích ra đồ thị con bao quanh Edge tại mỗi thời điểm. Mạng tích chập đồ thị (Graph Convolutional Network, GCN), mạng gộp đặc trưng của mỗi node với các node lân cận, tính đặc trưng cho đồ thị con đó. Phép gộp SortPooling giữ lại những node quan trọng nhất để mọi đồ thị con có đặc trưng cùng kích thước. Cuối cùng, đơn vị hồi quy có cổng (Gated Recurrent Unit, GRU), một mạng nơ-ron cho dữ liệu dạng chuỗi, theo dõi sự thay đổi của các đặc trưng theo thời gian. Vì không học biểu diễn riêng cho từng node, mô hình ít bị ảnh hưởng khi có node mới.

**EvolveGCN**[^evolvegcn] học biểu diễn cho đồ thị thay đổi theo thời gian, với đầu vào là một đồ thị ở mỗi bước thời gian. Mô hình được đánh giá trên ba bài toán: dự đoán liên kết, phân loại cạnh và phân loại node. Bitcoin-Alpha và Bitcoin-OTC, hai tập dữ liệu của báo cáo này, được dùng trong hai bài toán đầu. Như vậy, EvolveGCN không trực tiếp giải bài toán phát hiện Edge anomaly.

Công trình này nhắm tới trường hợp tập node thay đổi thường xuyên. Các phương pháp trước thường tính biểu diễn của từng node bằng GCN, rồi dùng mạng nơ-ron hồi quy (Recurrent Neural Network, RNN) để theo dõi biểu diễn đó theo thời gian. Cách này đòi hỏi phải biết mỗi node trong toàn bộ khoảng thời gian. Ý tưởng chính của EvolveGCN là dùng RNN để cập nhật tham số của GCN thay vì cập nhật biểu diễn của node. Nhờ đó, các node có thể xuất hiện hoặc biến mất giữa các bước thời gian.

**NetWalk**[^netwalk] phát hiện cả node lẫn Edge bất thường, theo thời gian thực, trong một mạng liên tục có Edge mới. Công trình này khắc phục một hạn chế của các phương pháp học biểu diễn trước đó: biểu diễn không được cập nhật khi mạng thay đổi. Ý tưởng chính gồm hai phần. Phần thứ nhất học biểu diễn node từ các bước đi ngẫu nhiên trên đồ thị bằng autoencoder, mạng nơ-ron học cách nén rồi khôi phục dữ liệu đầu vào. Các node nằm trên cùng một bước đi được đưa lại gần nhau, và biểu diễn được cập nhật khi có Edge mới. Phần thứ hai phân cụm các biểu diễn. Node hoặc Edge càng xa tâm cụm gần nhất thì càng bất thường.

NetWalk còn ảnh hưởng tới cách đánh giá trong hướng nghiên cứu này. Vì khó thu thập dữ liệu có nhãn bất thường thật, công trình này tiêm vào tập kiểm tra các Edge bất thường nhân tạo, gọi là Injected anomaly, với tỉ lệ 1%, 5% và 10%. StrGNN ở trên và AddGraph ở phần tiếp theo đều làm theo cách tiêm đó và đều dùng NetWalk làm mốc so sánh.

**AddGraph**[^addgraph] là công trình gần nhất với báo cáo này và là nguồn của phương pháp được sử dụng. Công trình này phát hiện Edge anomaly và xuất phát từ nhận xét rằng các phương pháp trước, trong đó có NetWalk, chưa nắm bắt được cả hành vi dài hạn lẫn hành vi ngắn hạn của node. Ý tưởng chính là duy trì cho mỗi node một trạng thái được cập nhật theo thời gian để ghi lại hành vi dài hạn, đồng thời dùng attention, cơ chế gộp thông tin bằng trọng số học được, để tóm tắt hành vi trong một số thời điểm gần nhất. Khác với NetWalk, vốn học biểu diễn trước rồi mới phân cụm, AddGraph học biểu diễn và cách chấm điểm Edge trong cùng một mô hình.

AddGraph để lại hai khoảng trống mà báo cáo này quan tâm. Thứ nhất, mô hình mới được thử trên UCI Message, một mạng tin nhắn giữa các sinh viên, và Digg, một mạng trả lời bình luận trên trang tin tức. Bài báo không có kết quả trên mạng tin cậy Bitcoin. Thứ hai, bài báo cho rằng attention giúp mô hình nhận ra thay đổi của node, nhưng không có thực nghiệm nào tách riêng đóng góp của thành phần này. Ngoài ra, bài báo ghi nhận rằng kết quả có thể giảm khi xuất hiện nhiều node mới.

Nhìn chung, bốn công trình khác nhau ở thứ được theo dõi hoặc cập nhật khi đồ thị thay đổi: StrGNN theo dõi đồ thị con quanh từng Edge, EvolveGCN cập nhật tham số của GCN, NetWalk cập nhật biểu diễn học từ bước đi ngẫu nhiên, còn AddGraph cập nhật trạng thái của từng node.

## 4. Cơ sở lý thuyết

### 4.1. Đồ thị động và Snapshot

Một đồ thị gồm các đỉnh (node) và các cạnh (Edge) nối chúng. Đồ thị động là đồ thị có node và Edge thay đổi theo thời gian, chẳng hạn khi có người dùng mới hoặc quan hệ mới trong một mạng xã hội.

Có hai cách biểu diễn phổ biến cho đồ thị động. Cách thứ nhất là Event stream, một dãy Edge nối tiếp nhau theo thời điểm xuất hiện. Cách này giữ nguyên thứ tự của từng Edge, nhưng không cho sẵn một đồ thị để mô hình tính toán trên đó. Cách thứ hai là chuỗi Snapshot, trong đó mỗi Snapshot là đồ thị tạo bởi một khối Edge liên tiếp của Event stream.

Chuỗi Snapshot cho phép tách bài toán thành hai phần. Bên trong mỗi Snapshot, mô hình học cấu trúc của đồ thị như với một đồ thị tĩnh. Giữa các Snapshot, mô hình học sự thay đổi như với một chuỗi thông thường. Đổi lại, thứ tự của các Edge trong cùng một Snapshot không còn được giữ.

Có hai cách chia khối Edge. Time-interval snapshot chia theo những khoảng thời gian bằng nhau, vì vậy số Edge trong mỗi Snapshot có thể chênh lệch lớn. Edge-count snapshot chia theo số Edge cố định, vì vậy các Snapshot có kích thước bằng nhau nhưng kéo dài trong những khoảng thời gian khác nhau.

### 4.2. GCN, GRU và attention

Ba kỹ thuật dưới đây đảm nhận ba vai trò khác nhau: đọc cấu trúc của đồ thị, ghi nhớ theo thời gian và chọn lọc thông tin quan trọng.

Mạng tích chập đồ thị (Graph Convolutional Network, GCN)[^gcn] là mạng nơ-ron hoạt động trực tiếp trên đồ thị. Mỗi lớp GCN tính biểu diễn mới của một node bằng cách gộp biểu diễn của chính node đó với biểu diễn của các node lân cận. Khi xếp chồng nhiều lớp, thông tin lan xa hơn: với hai lớp, mỗi node nhận được thông tin từ các node cách nó tối đa hai Edge. Nhờ vậy, biểu diễn của một node phản ánh cả vị trí của nó trong đồ thị. Tuy nhiên, GCN chỉ đọc một đồ thị tại một thời điểm và không có khái niệm về thời gian.

Đơn vị hồi quy có cổng (Gated Recurrent Unit, GRU)[^gru] là một dạng mạng nơ-ron hồi quy, dùng để xử lý dữ liệu dạng chuỗi. GRU duy trì một trạng thái ẩn, tức một vector tóm tắt những gì đã đọc, và cập nhật vector này mỗi khi nhận một phần tử mới. Việc cập nhật do hai cổng điều khiển. Cổng đặt lại (reset gate) quyết định dùng bao nhiêu trạng thái cũ khi tính nội dung mới. Cổng cập nhật (update gate) quyết định thay bao nhiêu trạng thái cũ bằng nội dung mới đó. Nhờ hai cổng này, GRU có thể giữ một thông tin quan trọng qua nhiều bước.

Attention[^attention] là cơ chế gộp nhiều vector thành một tổng có trọng số. Mỗi vector được một mạng nơ-ron nhỏ chấm điểm, rồi các điểm được chuẩn hoá thành trọng số có tổng bằng 1. Vector có trọng số lớn đóng góp nhiều hơn vào kết quả. Vì mạng chấm điểm được học cùng với phần còn lại của mô hình, mô hình tự học được cần chú ý tới phần nào của dữ liệu.

### 4.3. Phát hiện bất thường

Bất thường là những đối tượng lệch rõ rệt khỏi phần lớn dữ liệu. Trên đồ thị, đối tượng đó có thể thuộc ba loại[^strgnn][^netwalk]. Loại thứ nhất là Node anomaly (node bất thường), ví dụ một tài khoản có hành vi khác hẳn các tài khoản khác. Loại thứ hai là Edge anomaly (Edge bất thường), ví dụ một kết nối giữa hai node vốn không liên quan. Loại thứ ba là đồ thị con bất thường, ví dụ một nhóm node đột ngột kết nối dày đặc với nhau.

Trong thực tế, nhãn bất thường thường khan hiếm, nên khó huấn luyện một bộ phân loại theo cách thông thường. Một hướng giải quyết là chỉ học thế nào là bình thường. Dữ liệu huấn luyện được giả định là bình thường, và đối tượng nào không khớp với những gì mô hình đã học thì bị coi là bất thường.

Nếu chỉ thấy các ví dụ bình thường, mô hình có thể kết luận rằng mọi thứ đều bình thường mà không học được gì. Vì vậy, cần có thêm ví dụ để đối chiếu. Với Edge, cách thường dùng là tạo ra các Negative sample (mẫu âm), tức những Edge không có thật, rồi huấn luyện mô hình phân biệt chúng với Edge thật. Negative sample chỉ là công cụ để huấn luyện, không phải nhãn bất thường. Một Edge không có thật vẫn có thể là một quan hệ hợp lý nhưng chưa xảy ra.

## 5. Phương pháp

Phương pháp được dùng là Attention-based Temporal GCN. Kiến trúc và cách huấn luyện dưới đây lấy từ bài AddGraph[^addgraph].

### 5.1. Định nghĩa bài toán và ký hiệu

Đầu vào của bài toán là một đồ thị động, tức đồ thị có đỉnh (node) và cạnh (Edge) thay đổi theo thời gian. Ba khái niệm sau xác định bài toán.

- **Snapshot.** Các Edge được xếp theo thời điểm xuất hiện rồi chia thành $T$ khối liên tiếp. Snapshot $G^t = (V^t, E^t)$ là đồ thị tạo bởi khối thứ $t$, với $V^t$ là tập node và $E^t$ là tập Edge của khối đó. Đồ thị động được biểu diễn bằng chuỗi $\mathcal{G} = \lbrace G^1, G^2, \dots, G^T \rbrace$.
- **Edge anomaly.** Một Edge $(i, j) \in E^t$ là Edge anomaly nếu nó không khớp với cấu trúc đang tiến hoá của đồ thị, tức với những gì các Snapshot trước và Snapshot hiện tại cho thấy.
- **Anomaly score.** Đây là số thực $f(i, j, t)$ mà mô hình gán cho Edge $(i, j)$ tại Snapshot $t$. Điểm càng cao thì Edge càng bất thường.

Bài toán là tính Anomaly score cho mọi Edge của từng Snapshot, sao cho các Edge anomaly có điểm cao hơn các Edge bình thường. Bảng dưới đây liệt kê các ký hiệu được dùng.

| Ký hiệu | Ý nghĩa |
| --- | --- |
| $T$ | Số Snapshot |
| $t$ | Thứ tự của Snapshot, từ 1 đến $T$ |
| $G^t$ | Snapshot thứ $t$ |
| $V^t$, $E^t$ | Tập node và tập Edge của $G^t$ |
| $(i, j)$ | Edge nối node $i$ và node $j$ |
| $H^t$ | Trạng thái ẩn của mọi node sau Snapshot $t$ |
| $d$ | Số chiều của trạng thái ẩn của mỗi node |
| $L$ | Số lớp của mạng tích chập đồ thị (GCN), mạng gộp thông tin của mỗi node với các node lân cận |
| $\omega$ | Số Snapshot gần nhất được xem lại để tóm tắt hành vi ngắn hạn của node |
| $f(i, j, t)$ | Anomaly score của Edge $(i, j)$ tại Snapshot $t$ |
| $\beta$, $\mu$ | Hai tham số đặt trước của hàm tính Anomaly score |
| $\gamma$ | Khoảng cách tối thiểu cần đạt khi huấn luyện giữa điểm của Edge thật và điểm của Negative sample, tức Edge không có thật do mô hình tự tạo ra |
| $\lambda$ | Hệ số điều chuẩn, quyết định mức phạt khi các tham số của mô hình quá lớn |

### 5.2. Kiến trúc

Để nhận ra một Edge không khớp với cấu trúc đang tiến hoá, mô hình cần bốn khả năng: đọc cấu trúc của Snapshot hiện tại, nhận ra hành vi gần đây của mỗi node, ghi nhớ hành vi lâu dài và chuyển tất cả thành một điểm cho từng Edge. Mỗi khối của Attention-based Temporal GCN đáp ứng một nhu cầu.

Mô hình xử lý lần lượt từng Snapshot và duy trì cho mỗi node một trạng thái ẩn, tức vector tóm tắt lịch sử của node đó. Ở Snapshot đầu tiên chưa có lịch sử, nên mỗi node bắt đầu từ một vector ngẫu nhiên. Hình dưới đây cho thấy các bước tính toán tại Snapshot $t$. Khối màu xanh là phép tính, khối màu xám là dữ liệu.

![Kiến trúc Attention-based Temporal GCN tại Snapshot t: GCN và contextual attention cùng đưa kết quả vào GRU để tạo trạng thái ẩn mới, từ đó tính Anomaly score](figures/addgraph-architecture.svg)

_Hình 1. Kiến trúc Attention-based Temporal GCN tại một Snapshot, vẽ theo mô tả của bài AddGraph. Mũi tên nét đứt cho thấy trạng thái ẩn mới được dùng lại ở các Snapshot sau._

**GCN** đọc cấu trúc của Snapshot hiện tại. Một Edge chỉ có thể bị coi là bất thường khi đặt cạnh các quan hệ khác của hai node, nên mỗi node cần biết về vùng xung quanh nó. Mạng tích chập đồ thị (Graph Convolutional Network, GCN) gộp thông tin của mỗi node với các node lân cận trong $G^t$. Điểm đáng chú ý là đầu vào của GCN không phải đặc trưng cố định của node mà là trạng thái ẩn $H^{t-1}$ của Snapshot trước. Vì vậy, biểu diễn hiện tại ở đầu ra chứa cả các Edge vừa xuất hiện lẫn lịch sử dài hạn của node.

**Contextual attention** tóm tắt hành vi ngắn hạn. Một node có thể đổi cách kết nối chỉ trong vài Snapshot, và không phải Snapshot nào cũng quan trọng như nhau. Với mỗi node, khối này xem lại trạng thái ẩn sau $\omega$ Snapshot gần nhất và gộp chúng thành một tổng có trọng số. Các trọng số được học từ dữ liệu và được tính riêng cho từng node. Nhờ đó, mô hình có thể chú ý nhiều hơn tới Snapshot mang nhiều thông tin về node đang xét.

**GRU** kết hợp hai nguồn thông tin trên để ghi nhớ hành vi lâu dài. Nếu chỉ nhìn Snapshot hiện tại, mô hình không phân biệt được một thay đổi đột ngột với một thói quen đã có từ lâu. Đơn vị hồi quy có cổng (Gated Recurrent Unit, GRU) là mạng nơ-ron cho dữ liệu dạng chuỗi, dùng các cổng để chọn phần thông tin cũ cần giữ và phần thông tin mới cần thêm. Trong mô hình này, biểu diễn hiện tại từ GCN đóng vai trò thông tin mới, còn phần tổng hợp ngắn hạn từ contextual attention đóng vai trò thông tin cũ. Phần tổng hợp này được tính từ các trạng thái ẩn trước đó, vốn đã tích luỹ lịch sử qua nhiều Snapshot, nên mô hình vẫn giữ được thông tin dài hạn. Kết quả là trạng thái ẩn mới $H^t$, được dùng để chấm điểm và được lưu lại cho các Snapshot sau.

**Anomaly score** chuyển trạng thái của các node thành câu trả lời mà bài toán cần: một điểm cho từng Edge. Điểm được tính từ trạng thái ẩn trong $H^t$ của hai node ở hai đầu. Mô hình nhân hai vector này với các tham số học được, cộng lại, rồi lấy độ lớn của kết quả làm một con số. Con số đó được so với ngưỡng $\mu$, rồi đưa về khoảng từ 0 đến 1, trong đó $\beta$ quyết định điểm tăng nhanh hay chậm quanh ngưỡng. Edge có điểm gần 1 bị coi là rất bất thường.

### 5.3. Huấn luyện

Khó khăn chính khi huấn luyện là không có nhãn bất thường. Theo cách làm của AddGraph, mô hình được huấn luyện theo hướng bán giám sát (semi-supervised)[^addgraph]. Mô hình dựa vào một giả định: mọi Edge trong tập huấn luyện là bình thường. Nếu tập huấn luyện thực ra có lẫn Edge anomaly, mô hình sẽ học nhầm chúng là bình thường.

Giả định này chỉ cung cấp ví dụ bình thường, nên cần thêm ví dụ để đối chiếu. Với mỗi Edge thật, một Negative sample, tức một Edge không có thật, được tạo ra bằng cách thay một trong hai đầu của Edge bằng một node khác. Đầu bị thay được chọn ngẫu nhiên, với xác suất tỉ lệ với bậc của node, tức số Edge nối với node đó. Vì vậy, đầu có nhiều Edge hơn dễ bị thay hơn.

Mô hình sau đó học cách xếp hạng trong từng cặp: Negative sample phải có Anomaly score cao hơn Edge thật ít nhất một khoảng $\gamma$, gọi là margin. Cặp nào đã đạt khoảng cách này thì không còn ảnh hưởng tới việc học. Hàm mất mát dựa trên margin (margin loss) được chọn vì Negative sample vẫn có thể là một quan hệ bình thường. Hàm này chỉ yêu cầu điểm của Negative sample cao hơn tương đối, không buộc mô hình khẳng định chắc chắn rằng đó là bất thường.

Ngoài ra, một thành phần điều chuẩn (regularization) $L_2$ với hệ số $\lambda$ được thêm vào hàm mất mát. Thành phần này giữ cho các tham số không quá lớn, nhờ đó hạn chế việc mô hình học thuộc dữ liệu huấn luyện.

Ở giai đoạn kiểm tra, mô hình vẫn tiếp tục được cập nhật theo từng Snapshot, trong khi dữ liệu lúc này có thể lẫn Edge anomaly. Vì vậy, những cặp mà Edge thật có điểm cao hơn Negative sample bị loại khỏi bước cập nhật, do Edge trong cặp đó không đủ tin cậy để coi là bình thường.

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

### 6.2. Thiết lập thực nghiệm

Thực nghiệm trả lời hai câu hỏi về Attention-based Temporal GCN, mô hình gán Anomaly score (điểm bất thường) cho từng cạnh (Edge) của một đồ thị thay đổi theo thời gian. Câu hỏi thứ nhất là mô hình phát hiện Edge anomaly, tức Edge không khớp với cấu trúc của đồ thị, tới mức nào. Câu hỏi này được trả lời bằng độ đo AUC của phiên bản dùng contextual attention. Câu hỏi thứ hai là contextual attention, một thành phần của mô hình, đóng góp gì, được trả lời bằng cách so sánh hai phiên bản của mô hình trên cùng dữ liệu.

**Chia dữ liệu.** Các cạnh (Edge) được sắp xếp theo thời điểm xuất hiện. Nửa đầu dùng làm tập huấn luyện, nửa sau dùng làm tập kiểm tra, không có tập validation, tức tập dữ liệu riêng để chọn hyperparameter. Mỗi tập được chia thành một chuỗi Snapshot, mỗi Snapshot là đồ thị tạo bởi một khối Edge liên tiếp. Ở đây các khối có số Edge cố định, gọi là Edge-count snapshot: 1.000 Edge với Bitcoin-Alpha và 2.000 Edge với Bitcoin-OTC. Khi số Edge không chia hết, phần dư ở cuối tạo thành một Snapshot nhỏ hơn nếu có ít nhất nửa khối, ngược lại bị bỏ. Vì vậy, tập huấn luyện gồm 7 Snapshot với 7.000 trên 7.062 Edge ở Bitcoin-Alpha và 5 Snapshot với 10.000 trên 10.746 Edge ở Bitcoin-OTC.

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

**Cách đo.** Chất lượng phát hiện được đo bằng AUC (Area Under the ROC Curve), diện tích dưới đường cong ROC. Đường cong này cho biết tỉ lệ phát hiện đúng và tỉ lệ báo nhầm khi thay đổi ngưỡng điểm. AUC bằng 1 khi mọi Injected anomaly đều có điểm cao hơn mọi Edge thật, và bằng 0,5 khi mô hình chấm điểm ngẫu nhiên. Để so sánh hai phiên bản, báo cáo dùng thêm FPR@recall 0,8, tức tỉ lệ Edge thật bị báo nhầm khi mô hình đã phát hiện được 80% số Injected anomaly. Giá trị này càng thấp càng tốt. Mô hình được kiểm tra sau mỗi 10 epoch.

**Số lần chạy và phần cứng.** Hai tập dữ liệu, ba tỉ lệ Injected anomaly và hai phiên bản mô hình tạo thành 12 cấu hình. Mỗi cấu hình được chạy 5 lần với 5 seed khác nhau, trong đó seed là giá trị khởi tạo bộ sinh số ngẫu nhiên, tổng cộng 60 lần chạy. Mọi lần chạy dùng GPU NVIDIA T4 trên Google Colab ở chế độ tất định (deterministic). Ở chế độ này, chạy lại cùng một cấu hình với cùng seed cho ra cùng một kết quả, nên khác biệt giữa các lần chạy chỉ đến từ seed.

### 6.3. Kết quả

Các giá trị dưới đây là trung bình qua 5 seed, tức 5 lần chạy với giá trị khởi tạo ngẫu nhiên khác nhau, đo sau 100 epoch, tức 100 lượt duyệt toàn bộ tập huấn luyện. Ba giá trị của mỗi tập dữ liệu lần lượt ứng với tỉ lệ Injected anomaly, tức Edge bất thường nhân tạo, là 1%, 5% và 10%.

**Mô hình phát hiện Edge anomaly tới mức nào?** Câu hỏi này được trả lời bằng AUC của phiên bản dùng contextual attention, tính trên từng Snapshot của tập kiểm tra rồi lấy trung bình. Trên Bitcoin-Alpha, mô hình đạt AUC 0,6102, 0,5972 và 0,5968. Trên Bitcoin-OTC, các giá trị tương ứng là 0,7023, 0,7192 và 0,7089. Như vậy, AUC trung bình cao hơn mức ngẫu nhiên 0,5 trên cả hai tập, rõ hơn ở Bitcoin-OTC. Tuy nhiên, kết quả này thấp hơn các giá trị mà bài TADDY[^taddy] công bố cho AddGraph[^addgraph] trên cùng hai tập dữ liệu, với mức chênh từ 0,13 đến 0,26. Bài TADDY không nêu chi tiết cách chạy AddGraph, nên chưa xác định được phần nào của mức chênh đến từ khác biệt trong thiết lập. Một khác biệt đã biết là kích thước Snapshot: bài TADDY ghi 2.000 Edge cho Bitcoin-Alpha và 1.000 Edge cho Bitcoin-OTC, ngược với thực nghiệm ở đây. Dù vậy, thực nghiệm ở đây chưa đạt lại được kết quả đã công bố.

**Contextual attention đóng góp gì?** Câu hỏi này được trả lời bằng FPR@recall 0,8, tỉ lệ Edge thật bị báo nhầm khi mô hình đã phát hiện 80% số Injected anomaly. Trên Bitcoin-OTC, phiên bản contextual attention có giá trị trung bình 0,4221–0,4350, thấp hơn mức 0,6307–0,6710 của phiên bản mean pooling, phiên bản lấy trung bình cộng các Snapshot gần nhất. Ở mỗi tỉ lệ, contextual attention tốt hơn ở 4 trong 5 seed. Trên Bitcoin-Alpha, hai phiên bản gần như ngang nhau: 0,6313–0,6396 so với 0,6551–0,6745, và contextual attention tốt hơn ở 3 trong 5 seed. Tuy nhiên, mức chênh giữa hai phiên bản thay đổi nhiều theo seed: trong mọi cấu hình, độ lệch chuẩn của nó qua 5 seed đều lớn hơn giá trị trung bình. Vì vậy, số liệu cho thấy một xu hướng nghiêng về contextual attention trên Bitcoin-OTC, nhưng chưa đủ để kết luận thành phần này có giúp ích hay không.

### 6.4. Thảo luận

Kết quả thay đổi theo seed. Sau 100 epoch, độ lệch chuẩn của AUC giữa 5 seed nằm trong khoảng 0,0783–0,0962 trên Bitcoin-Alpha và 0,1520–0,1682 trên Bitcoin-OTC. Vì vậy, các giá trị AUC trung bình đã nêu cần được xem xét cùng với độ lệch chuẩn này.

## 7. Kết luận

Báo cáo nghiên cứu bài toán phát hiện Edge anomaly, tức những cạnh (Edge) không khớp với cấu trúc của một đồ thị thay đổi theo thời gian. Hướng tiếp cận là Attention-based Temporal GCN với kiến trúc và cách huấn luyện lấy từ AddGraph: GCN đọc cấu trúc của từng Snapshot, contextual attention tóm tắt các Snapshot gần nhất và GRU kết hợp hai nguồn thông tin đó. Mô hình không cần nhãn bất thường, nhưng giả định mọi Edge trong tập huấn luyện là bình thường.

Với câu hỏi thứ nhất, mô hình phát hiện Edge anomaly tốt hơn mức ngẫu nhiên về trung bình trên cả hai mạng tin cậy Bitcoin, nhưng ở mức khiêm tốn. AUC trung bình đạt khoảng 0,60–0,61 trên Bitcoin-Alpha và 0,70–0,72 trên Bitcoin-OTC, thấp hơn các giá trị mà bài TADDY công bố cho AddGraph trên cùng dữ liệu.

Với câu hỏi thứ hai, contextual attention báo nhầm ít hơn mean pooling về trung bình, với chênh lệch đáng chú ý trên Bitcoin-OTC và rất nhỏ trên Bitcoin-Alpha. Do kết quả dao động mạnh giữa 5 lần chạy, chưa thể kết luận thành phần này có giúp ích hay không.

Hai hướng tiếp theo là chạy thêm nhiều seed để trả lời chắc chắn hơn câu hỏi về contextual attention, và phân tích nguyên nhân khiến AUC thấp hơn các giá trị đã công bố.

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

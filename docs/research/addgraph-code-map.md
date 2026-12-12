# AddGraph: ánh xạ từ báo cáo sang code

Ghi chú này cho biết mỗi khối ở phần Kiến trúc và phần Huấn luyện của báo cáo `docs/attention-temporal-gcn.md` ứng với hàm nào trong gói `addgraph_reproduction`. Tên hàm và lớp theo code ở commit `05e8e59`. Số công thức là số trong bài AddGraph. Lý do của từng lựa chọn nằm ở các ô "Ghi chú cài đặt" trong báo cáo.

Các module nằm trong [src/addgraph_reproduction/src/addgraph_reproduction/](../../src/addgraph_reproduction/src/addgraph_reproduction/).

## Kiến trúc

| Khối trong báo cáo | Công thức | Module | Hàm hoặc lớp |
|---|---|---|---|
| Cắt Snapshot theo số Edge | | `data` | `cut_snapshots`, gọi trong `load_stream`; kích thước ở `SNAPSHOT_SIZE` |
| Đồ thị của một Snapshot | | `models.addgraph` | `snapshot_edge_index` |
| Trạng thái ban đầu H^0 | | `models.addgraph` | `AddGraph.__init__`, buffer `h0` |
| GCN | 1–4 | `models.addgraph` | `GCN` |
| Contextual attention | 5–10 | `models.addgraph` | `ContextualAttention` |
| Mean pooling | | `models.addgraph` | `MeanPooling` |
| Cửa sổ ω Snapshot | | `models.addgraph` | `AddGraph.initial_window`, `advance_window` |
| GRU | 11–15 | `models.addgraph` | `GRU` |
| Ghép các khối thành H^t | 1, 10, 11 | `models.addgraph` | `AddGraph.forward` |
| Anomaly score | 16 | `models.addgraph` | `EdgeScore` |

## Huấn luyện

| Khối trong báo cáo | Công thức | Module | Hàm hoặc lớp |
|---|---|---|---|
| Negative sample theo bậc | mục 3.3 | `training` | `negative_samples` |
| Các node và Edge đã xuất hiện | | `training` | `EdgeHistory` |
| Margin loss và điều chuẩn L2 | 17–19 | `training` | `margin_loss` |
| Thuật toán tối ưu | | `training` | `make_optimizer` |
| Một bước huấn luyện (mã giả) | Algorithm 1 | `training` | `snapshot_update`, gọi `score_snapshot` |
| Một epoch | Algorithm 1 | `training` | `train_epoch` |
| Giai đoạn kiểm tra, loại cặp không đáng tin | mục 3.3 | `training` | `test_phase` |

Mọi hyperparameter, gồm dropout, ω, γ, β, μ và λ, là trường của lớp `Config` trong module `config`.

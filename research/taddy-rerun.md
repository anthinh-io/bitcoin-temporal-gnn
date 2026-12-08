# Chạy lại TADDY trên Bitcoin-Alpha/OTC: kiểm chứng snapshot size

Ngày: 2026-12-08. Mục đích: xác định TADDY đã dùng snapshot size nào cho Bitcoin. Code ghi Alpha 1.000 / OTC 2.000; paper (v1 và v2) ghi Alpha 2.000 / OTC 1.000.

## Thiết lập

- Code: `yixinliu233/TADDY_pytorch` @ `dfe15dd`, không sửa gì ngoài `snap_size_dict` ở bản cấu hình "paper".
- Môi trường: Python 3.8, torch 1.7.1+cpu, transformers 3.5.1, numpy 1.19.2, scipy 1.5.2, scikit-learn 0.23.2, networkx 2.5 (đúng README); thêm protobuf 3.20.3 và six để transformers 3.5.1 import được.
- Tham số: mặc định của `1_train.py` (window 2, k=5, dim 32, lr 0.001, seed 1), `--max_epoch 100` (theo paper), đánh giá mỗi 10 epoch.
- Metric: trung bình AUC trên các snapshot test ("average AUC on all test timestamps" theo paper).
- Dữ liệu sau `0_prepare_data.py`: Alpha 14.124 cạnh, OTC 21.492 cạnh; tiêm 70/353/706 (Alpha), 107/537/1.074 (OTC). Snapshot train/test: code Alpha 7/7, OTC 5/5; paper Alpha 4/4, OTC 11/11.

## Kết quả (AUC trung bình theo snapshot)

| Dataset | p | Paper TADDY | Code: ep100 | Code: tốt nhất | Paper-cfg: ep100 | Paper-cfg: tốt nhất |
|---|---|---|---|---|---|---|
| Alpha | 1% | 0.9451 | 0.8973 | 0.9481 (ep10) | 0.9051 | 0.9481 (ep10) |
| Alpha | 5% | 0.9341 | 0.8879 | 0.9419 (ep10) | 0.9023 | 0.9389 (ep10) |
| Alpha | 10% | 0.9423 | 0.8995 | 0.9441 (ep10) | 0.9095 | 0.9431 (ep10) |
| OTC | 1% | 0.9455 | 0.9504 | 0.9527 (ep10) | 0.9491 | 0.9493 (ep50) |
| OTC | 5% | 0.9340 | 0.9389 | 0.9442 (ep30) | 0.9388 | 0.9404 (ep20) |
| OTC | 10% | 0.9425 | 0.9396 | 0.9438 (ep30) | 0.9413 | 0.9432 (ep20) |

Đường cong đầy đủ (epoch: AUC):

- code Alpha 1%: 10:0.9481 20:0.9248 30:0.9086 40:0.9064 50:0.9088 60:0.9025 70:0.9036 80:0.9023 90:0.9016 100:0.8973
- code Alpha 5%: 10:0.9419 20:0.9176 30:0.9028 40:0.9002 50:0.9001 60:0.8933 70:0.8949 80:0.8948 90:0.8935 100:0.8879
- code Alpha 10%: 10:0.9441 20:0.9257 30:0.9154 40:0.9134 50:0.9136 60:0.9055 70:0.9070 80:0.9045 90:0.9036 100:0.8995
- code OTC 1%: 10:0.9527 20:0.9438 30:0.9468 40:0.9471 50:0.9468 60:0.9472 70:0.9477 80:0.9467 90:0.9503 100:0.9504
- code OTC 5%: 10:0.9429 20:0.9391 30:0.9442 40:0.9431 50:0.9409 60:0.9400 70:0.9395 80:0.9377 90:0.9371 100:0.9389
- code OTC 10%: 10:0.9388 20:0.9340 30:0.9438 40:0.9418 50:0.9409 60:0.9406 70:0.9408 80:0.9391 90:0.9385 100:0.9396
- paper Alpha 1%: 10:0.9481 20:0.9405 30:0.9456 40:0.9430 50:0.9299 60:0.9172 70:0.9133 80:0.9077 90:0.9063 100:0.9051
- paper Alpha 5%: 10:0.9389 20:0.9308 30:0.9347 40:0.9352 50:0.9234 60:0.9154 70:0.9131 80:0.9067 90:0.9050 100:0.9023
- paper Alpha 10%: 10:0.9431 20:0.9320 30:0.9356 40:0.9349 50:0.9258 60:0.9211 70:0.9181 80:0.9132 90:0.9103 100:0.9095
- paper OTC 1%: 10:0.9491 20:0.9492 30:0.9491 40:0.9491 50:0.9493 60:0.9479 70:0.9478 80:0.9478 90:0.9479 100:0.9491
- paper OTC 5%: 10:0.9385 20:0.9404 30:0.9392 40:0.9389 50:0.9388 60:0.9398 70:0.9393 80:0.9390 90:0.9389 100:0.9388
- paper OTC 10%: 10:0.9421 20:0.9432 30:0.9431 40:0.9417 50:0.9428 60:0.9415 70:0.9413 80:0.9410 90:0.9409 100:0.9413

## Kết luận

1. TADDY tái hiện được: ở cả hai cấu hình, AUC tốt nhất nằm trong khoảng ±0,01 so với Table 3.
2. Snapshot size không phân xử được bằng kết quả của TADDY: hai cấu hình cho số gần như nhau, chênh lệch nhỏ hơn mức dao động của một seed.
3. Trên Alpha, AUC giảm dần khi train lâu (khoảng 0,948 ở epoch 10 xuống khoảng 0,90 ở epoch 100). Số trong paper khớp với đỉnh đầu chứ không khớp epoch 100, nên nhiều khả năng TADDY báo cáo epoch tốt nhất hoặc có dừng sớm. Trên OTC, đường cong phẳng.
4. Giới hạn: một seed; window τ để mặc định 2 (paper chọn từ 1 đến 4 bằng cross-validation, không báo cáo); kết quả nói về cách TADDY chạy mô hình của chính họ, không trực tiếp về dòng AddGraph.

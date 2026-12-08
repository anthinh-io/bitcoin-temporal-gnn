# AddGraph: code tham khảo, phiên bản PyTorch/PyG, và khả năng chạy trên Colab T4/L4

> Research cho issue #4 (anthinh-io/bitcoin-temporal-gnn). Ngày tra cứu: 2026-12-08.
> Phương pháp: đọc trực tiếp source code trên GitHub (`gh api`), paper gốc (IJCAI PDF), paper TADDY (arXiv PDF), Colab `backend-info` / release notes, PyPI và index wheel của PyG.
> **Chưa chạy bất kỳ repo nào.** Mọi nhận định kiểu "chạy được trên Colab" đều là suy luận từ dependency, đánh dấu **[chưa kiểm chứng]**.

---

## TL;DR

1. **Không có official code.** Paper IJCAI-19 không có link code [S1]. Repo được các awesome-list trỏ tới là `Ljiajie/Addgraph` [S3, S12], nhưng tác giả repo (Jiajie Lin) **không nằm trong 5 tác giả** của paper (Li Zheng, Zhenpeng Li, Jian Li, Zhao Li, Jun Gao) [S1]. Đây là một re-implementation không chính thức.
2. **TADDY và StrGNN không chứa code AddGraph.** Hai repo này chỉ có code của chính TADDY/StrGNN [S5, S6]. Tuy vậy, TADDY vẫn rất quan trọng: pipeline Bitcoin (MIT) và **Table 3** có số AUC của AddGraph trên Bitcoin-Alpha/OTC, chính là các con số luận văn sẽ được so sánh [S2].
3. **Re-implementation tìm được (xếp theo độ trung thành với paper):**
   - `rdaruwalla/AddGraph-...` (plain PyTorch, 2026)
   - `Ljiajie/Addgraph` (PyTorch cũ, 2020–21)
   - `Dastamn/dgadb` (DyGADBench, KDD'26; vendor lại code Ljiajie, **có Bitcoin**)
   - `frhuaaa/BAG` (AAAI'26; PyG, **có Bitcoin**, nhưng chỉ là "AddGraph-inspired")
   - `yul091/GraphLogAD` (chỉ trùng tên, không phải AddGraph)
4. **Môi trường Colab đã đổi.** Premise "Colab chạy Python 3.12" **đã lỗi thời**. Từ 2026-08 Colab mặc định dùng **Python 3.13.18**, Ubuntu 24.04, **torch 2.14.1+cu130**, và **không cài sẵn PyG** [S7, S8, S9]. Muốn dùng Python 3.12 thì phải pin runtime version 2026.07 (torch 2.11.0). Pin `requires-python = ">=3.14"` của repo **xung đột với cả hai**.
5. **Khuyến nghị:**
   - **Tự viết model** từ các phương trình (1)–(19) của paper. Dùng `rdaruwalla` và `Ljiajie` làm đối chiếu chỉ-đọc. Không copy code vì cả hai đều không có license.
   - Dùng **data pipeline + anomaly injection của TADDY (MIT)** cho Bitcoin.
   - Chạy trên **Colab default runtime** (Python 3.13, torch 2.14.1+cu130), chỉ cần plain PyTorch. `torch_geometric` là tuỳ chọn (pure Python, cài bằng `pip install torch_geometric`).
   - Đổi pin thành `requires-python = ">=3.12"` (chỉ là đề xuất, chưa sửa repo).

---

## 1. Paper gốc: những gì cần tái hiện (để đối chiếu các repo)

Nguồn: [S1] (IJCAI-19 PDF).

| Thành phần | Paper nói gì |
|---|---|
| GCN | `Current_t = GCN_L(H_{t-1})`, Kipf & Welling, `Â = D̃^-½(A+I)D̃^-½`, ReLU (eq. 1–4) |
| CAB (contextual attention) | `e = rᵀ tanh(Q_h C^T)`, `a = softmax(e)`, `short = (a C)^T` trên cửa sổ ω snapshot (eq. 5–10) |
| GRU | GRU tự định nghĩa: **input = Current, hidden = Short**: `H_t = (1-P)⊙Short + P⊙H̃` (eq. 12–15) |
| Score | `f(i,j,w) = w · σ(β(‖a⊙h_i + b⊙h_j‖² − µ))` (eq. 16) |
| Negative sampling | Bernoulli: thay `i` với xác suất `d_i/(d_i+d_j)`, thay `j` với xác suất `d_j/(d_i+d_j)` |
| Selective | **Bỏ cặp** (positive, negative) nếu `f(pos) > f(neg)` |
| Loss | Margin: `max(0, γ + f(pos) − f(neg))` (eq. 17) + `λ·L_reg` (L2 trên mọi weight, eq. 18–19) |

Lưu ý:
- Algorithm 1, dòng 10 ghi `+ f(i',j',w)`. Đây là **typo**; eq. 17 dùng dấu `−`.

Hyperparameter trong paper:
- **Static:** GCN 2 layer, `λ=5e-7`, `lr=0.002`, `dropout=0.2`.
  - UCI: `d=500`, `γ=0.5`, `β=1.0`, `µ=0.3`.
  - Digg: `d=200`, `γ=0.7`, `β=3.0`, `µ=0.5`.
- **Dynamic:** GCN 3 layer, `lr=0.001`, `γ=0.6`, train/test 50/50, 5% anomaly.
  - Snapshot size: 1,000 (UCI) và 6,000 (Digg).
  - Hidden: `d=100` (UCI) và `d=50` (Digg).
  - **Window ω không được nêu trong paper.**

Paper chỉ dùng UCI Message và Digg, **không có Bitcoin**.

---

## 2. Bảng so sánh các candidate

| Repo | Stars / commit cuối | License | Framework / versions | Bitcoin? | Độ trung thành |
|---|---|---|---|---|---|
| [Ljiajie/Addgraph](https://github.com/Ljiajie/Addgraph) | 23 ★ / 2021-09-29 | **Không có** | Plain PyTorch (dense N×N), tensorboardX; Python 3.6 (suy từ `cpython-36.pyc`), torch ~1.x **[chưa kiểm chứng]** | Không (UCI, Digg) | Cao (có lệch, xem §3.1) |
| [rdaruwalla/AddGraph-…](https://github.com/rdaruwalla/AddGraph-Anomaly-Detection-in-Dynamic-Graphs-Using-Attention-Based-Temporal-GCN) | 0 ★ / 2026-04-28 | **Không có** | Plain PyTorch (`torch numpy pandas scikit-learn`), "Python 3.10+"; có pycache `cpython-313` và `cpython-314` | Không (CICIDS2017) | **Cao nhất** (xem §3.2) |
| [Dastamn/dgadb](https://github.com/Dastamn/dgadb) (DyGADBench, KDD'26) | 1 ★ / 2026-05-18 | Apache-2.0 (*) | pixi: `python = "3.12.*"`, `pytorch>=2.7.1`, `torch-geometric>=2.7.0`, `torch-scatter`, `pyg-lib`, `ray[all]`; platform linux-64 / osx-arm64 | **Có** (bitcoin-alpha, bitcoin-otc) | Như Ljiajie (vendor lại) |
| [frhuaaa/BAG](https://github.com/frhuaaa/BAG) (AAAI'26) | 5 ★ / 2026-04-20 | **Không có** | Python 3.8, torch 2.0.1, PyG 2.4.0, torch-scatter/sparse (cu117), `torch-geometric-temporal 0.54.0` | **Có** (bit_alpha, bit_otc) | Thấp ("AddGraph-inspired") |
| [yul091/GraphLogAD](https://github.com/yul091/GraphLogAD) | 24 ★ / 2024-02-16 | Không có | Python 3.10.8, torch 1.13.1, PyG | Không (log) | Không phải AddGraph |
| [yuetan031/TADDY_pytorch](https://github.com/yuetan031/TADDY_pytorch) | 64 ★ / 2021-11-17 | **MIT** | Python 3.8, torch 1.7.1, transformers 3.5.1 | **Có** (raw CSV kèm repo) | Không có code AddGraph |
| [KnowledgeDiscovery/StrGNN](https://github.com/KnowledgeDiscovery/StrGNN) | 26 ★ / 2024-06-08 | NOASSERTION | PyTorch + C++ lib (DGCNN), Python 3.7 | Không | Không có code AddGraph |
| [changzong/STCAD](https://github.com/changzong/STCAD) | 3 ★ / 2023-07-13 | Apache-2.0 | — | — | Tree không có file AddGraph |

(*) Code AddGraph trong DyGADBench vẫn giữ header `# @author:Jiajie Lin`, tức là vendor từ repo Ljiajie (không có license) rồi relicense sang Apache-2.0. Về pháp lý, việc tái sử dụng phần code này **không sạch**.

**License và tái sử dụng:** repo không có license thì mặc định "all rights reserved": được đọc, nhưng không nên copy vào repo luận văn. Chỉ có TADDY (MIT) là tái sử dụng sạch.

---

## 3. Chi tiết từng candidate

### 3.1 `Ljiajie/Addgraph`

Nguồn: [S3]; file `UCI_U_Addgraph/framwork/model.py`, `negative_sample.py`, `train.py`.

Cấu trúc:
- 4 biến thể `UCI_U`, `UCI_D`, `Digg_U`, `Digg_D` (U/D = undirected/directed?).
  - Biến thể `_U` dùng **GCN 3 layer** tự viết.
  - Biến thể `_D` dùng **SpGAT** thay cho GCN, lệch khỏi paper.
- Có `HCA` (CAB đúng công thức `Q`, `r`, `tanh`, `softmax`).
- Có `GRU` tự viết, **đúng vai trò** current/short theo eq. 12–15.
- Có `Score` với tham số `a`, `b`, `β`, `µ`.
- Loss: margin `γ` + `weight_decay·Σ‖W‖²`, đúng eq. 17–19.

Các điểm lệch so với paper:
- **Score:** code tính `σ(β·‖·‖² − µ)` thay vì `w·σ(β(‖·‖² − µ))`. Thiếu `w`, và chỉ trùng với paper khi `β=1`.
- **Selective sampling:**
  - Bernoulli theo degree là đúng hướng: anchor `d=j` với xác suất `d_i/(d_i+d_j)`, tức là thay `i`.
  - Phần selective thì khác. Paper bỏ cặp nếu `f(pos)>f(neg)`. Code **resample tới 1.900 lần** cho tới khi tìm được negative "khó", nếu không tìm được thì set loss = 0.
  - Negative chỉ được lấy trong các node đã xuất hiện (`< th`) và chưa nối với anchor.
- **Window mặc định:** `--w 1`. Softmax trên 1 phần tử luôn bằng 1, nên **CAB không có tác dụng** ở default.

Default argparse (`UCI_U/train.py`):
- `lr=0.001`, `epochs=50`, `weight_decay=5e-7`
- `hidden=100`, `nmid1=nmid2=100`
- `beta=1.0`, `mui=0.3`, `gama=0.6`
- `w=1`, `dropout=0.2`
- `snapshots_=5300`, `anomaly_percent=0.05`, `ini_graph_percent=0.5`

Vấn đề thực tế:
- Adjacency dense N×N, update bằng vòng lặp Python từng cạnh; negative sampling cũng lặp Python từng cạnh. Rất chậm.
- `train.py` load `snapshot_5a53_.npz`, file này **không có trong repo**.
- Dùng `torch.set_default_tensor_type` (deprecated) và `DoubleTensor`.
- Chạy trên torch 2.x / Python 3.13 **[chưa kiểm chứng]**; nhiều khả năng cần sửa nhỏ.

### 3.2 `rdaruwalla/AddGraph-…`

Nguồn: [S4]; đồ án môn học CS5100 (Northeastern, Spring 2026), dataset CICIDS2017.

Thành phần:
- `ContextualAttentionBlock`: `tanh(Q_h·h)·r → softmax theo window`, đúng eq. 6–8.
- `nn.GRUCell(current, short)`: input = Current, hidden = Short, **đúng vai trò** của paper.
  - Lưu ý: `nn.GRUCell` của PyTorch có bias ở cả hai nhánh và cách đặt reset gate hơi khác eq. 14. Khác biệt này nhỏ.
- `AnomalyScorer`: `ws * sigmoid(beta * (norm_sq - mu))`, **khớp chính xác eq. 16**.
- `pairwise_margin_loss`: `relu(margin + pos − neg).mean()`, đúng eq. 17.
- `bernoulli_negative_sample`: thay `u` với xác suất `d_u/(d_u+d_v)`, đúng.
- `filter_selective_pairs`: giữ cặp khi `pos ≤ neg`, tức là **bỏ cặp khi `f(pos)>f(neg)`**. Đây là bản duy nhất **khớp chính xác** quy tắc selective của paper.
- Có sẵn 2 ablation: `temporal_no_attention` (mean pooling) và `static_gcn_baseline`. Hữu ích cho phần ablation của luận văn.

Default (`AddGraphConfig`):
- `hidden_dim=64`, `gcn_layers=3`, `window_size=3`
- `beta=1.0`, `mu=0.3`, `margin=0.6`
- `lr=1e-3`, `weight_decay=5e-7`, `dropout=0.2`
- `filter_training_pairs=True`

Hạn chế:
- `h0` là `nn.Parameter` (học được); paper chỉ nói "Initialize H0".
- Không có loader Bitcoin; không có license; 0 ★; chưa qua review.
- Pycache `cpython-313` / `cpython-314` cho thấy repo đã được import trên Python 3.13/3.14. Chạy trên Colab **[chưa kiểm chứng]**.

### 3.3 `Dastamn/dgadb` (DyGADBench, KDD'26)

Nguồn: [S10], [S11].

Cách tích hợp:
- `src/dgadb/models/addgraph/{model,negative_sample,layers}.py` là code Ljiajie (bản `_U`, GCN 3 layer) được vendor lại.
- `addgraph.py` bọc code đó vào interface `BaseADModel`.
- Negative sampling được sửa thêm guard cho pool rỗng và `count > nodes`.

Default (`AddGraphAD.__init__`):
- `hidden=100`, `nmid1=nmid2=100`, `window_size=1`
- `lr=0.001`, `weight_decay=5e-7`
- `beta=1.0`, `mui=0.3`, `gama=0.6`, `dropout=0.2`
- `tune.yaml` random search trên `hidden ∈ {64,100,128}`, `window ∈ {1,3,5}`, `lr ∈ {1e-4,1e-3,1e-2}`.

Dataset Bitcoin:
- Có `configs/datasets/bitcoin-{alpha,otc}.yaml` và `scripts/bitcoin.py`.
- Split `train_ratio 0.5`, `val_ratio 0.25`.

**Red flag:** `supplementary-materials/tables/addgraph.csv` cho AddGraph với random anomaly:

| Dataset | ROC-AUC (DyGADBench) | ROC-AUC (TADDY Table 3) |
|---|---|---|
| Bitcoin-Alpha | **0.11–0.46** (dưới mức ngẫu nhiên) | 0.84–0.87 |
| Bitcoin-OTC | 0.84–0.89 | khớp với TADDY |

Kết luận: không nên coi DyGADBench là baseline Bitcoin đã được kiểm chứng.

Các điểm khác cần biết:
- Lúc `_predict`, GCN chỉ dùng adjacency của snapshot hiện tại, không cộng dồn như lúc train.
- Môi trường pixi pin Python 3.12, kéo theo `ray[all]` và `torch-scatter`, nặng cho Colab. Repo không hỗ trợ Windows.

### 3.4 `frhuaaa/BAG` (AAAI'26)

Nguồn: [S13]. `models/dtdg/dtdg.py` có class `AddGraph`, `detectors/edge/DTDG.py` có `AddGraphDetector`.

Khác paper ở gần như mọi thành phần:
- `CAB` = `nn.Linear` + `nn.MultiheadAttention(num_heads=2)`, không phải CAB của paper.
- `nn.GRU(short_emb, h0=curr_emb)`: **đảo vai trò** (window làm input sequence, Current làm hidden).
- 1 `GCNConv` duy nhất. Scorer là `EdgeScorer` chung của benchmark, không phải eq. 16.
- Negative sampling dùng `torch_geometric.utils.negative_sampling` (uniform): **không có Bernoulli theo degree, không có selective**.
- Margin loss `relu(0.6 + pos − neg)` áp lên logits.

Default (`load_config.py`):
- `hidden_dim=32`, `w=3`, `lr=0.001`, `epochs=200`, `patience=50`
- `weight_decay=1e-4`, `loss='pairwise'`, `metric=AUPRC`
- Train/val/test = 0.5 / 0.2 / 0.3
- Anomaly injection theo TADDY, **chỉ inject vào val/test**.

Kết luận: chỉ là "AddGraph-inspired", không dùng làm reference reproduction. Ngoài ra repo import `torch_geometric_temporal` ở module level; package này phụ thuộc torch-scatter/sparse, nên khó cài trên torch 2.14 **[chưa kiểm chứng]**.

### 3.5 `yul091/GraphLogAD` (`models/AddGraph.py`)

Đây là model GCN encoder + GRU decoder kiểu reconstruction, dùng cho log anomaly. Không có CAB, margin loss hay negative sampling. **Chỉ trùng tên.**

### 3.6 TADDY: không có AddGraph, nhưng là nguồn chuẩn cho Bitcoin

Nguồn: [S2], [S5].

Repo TADDY có những gì hữu ích:
- MIT, kèm sẵn `data/raw/soc-sign-bitcoin{alpha,otc}.csv`.
- `0_prepare_data.py` và `codes/AnomalyGeneration.py` (inject anomaly theo NetWalk). Đây là protocol mà TADDY, BAG và DyGADBench đều theo.

Setting trong paper TADDY:
- 50% timestamp đầu là train (sạch), 50% sau là test.
- Inject `p_A ∈ {1%, 5%, 10%}` cặp node không nối nhau vào **mỗi snapshot test**.
- Bỏ cạnh lặp; xem cạnh là **unweighted**.
- Snapshot size 1.000 (UCI, **Bitcoin-OTC**) và 2.000 (**Bitcoin-Alpha**).

**AUC của AddGraph trong TADDY Table 3 (mục tiêu tham chiếu cho luận văn):**

| | 1% | 5% | 10% |
|---|---|---|---|
| Bitcoin-Alpha | 0.8665 | 0.8403 | 0.8498 |
| Bitcoin-OTC | 0.8352 | 0.8455 | 0.8592 |

- Số UCI/Digg trong Table 3 **trùng hệt** Table 1 của paper AddGraph, tức là chép từ paper. Số Bitcoin có vẻ do TADDY tự chạy, nhưng **không rõ họ dùng implementation nào** **[chưa kiểm chứng]**.
- Repo StrGNN chỉ có code StrGNN (format input `.npy` T×N×N); README không nhắc AddGraph [S6].

---

## 4. Môi trường: Colab, PyTorch, PyG, và pin Python 3.14

### 4.1 Colab hiện tại

| Hạng mục | Giá trị | Nguồn |
|---|---|---|
| Python | **3.13.18** (đổi từ 3.12.13 vào 2026-08/09) | [S7] `os-info-gpu.txt`, [S8] release notes 2026-09-16, [S9] issue #6081 |
| OS | Ubuntu 24.04.5 | [S7] |
| torch (GPU image) | **2.14.1+cu130** (CUDA runtime 13.0; có kèm `nvidia-cuda-runtime-cu12`) | [S7] `pip-freeze.gpu.txt` (commit 2026-12-04) |
| PyG | **Không cài sẵn** | [S7] |
| Runtime 2026.07 (pin được) | Python 3.12.13, torch 2.11.0 | [S14] |
| Runtime 2026.10 | Python 3.13.18, torch 2.11.0 | [S14] |

Lưu ý: README của `backend-info` cảnh báo nội dung có thể lệch production 1–2 ngày.

### 4.2 PyG trên Colab

- `torch_geometric` 2.8.1 (2026-10-06): `requires-python >=3.10`, classifier có 3.13 và 3.14 [S15].
- Base package là pure Python. README PyG ghi rõ `pyg-lib`, `torch-scatter` và `torch-sparse` "**fully optional**" cho usage cơ bản. Vì vậy `pip install torch_geometric` trên Colab là đủ để dùng `GCNConv` **[chưa kiểm chứng trên Colab]**.
- Index `data.pyg.org/whl/torch-2.14.0+cu130` chỉ có wheel **`pyg_lib`** (abi3, chạy được trên 3.13/3.14); **không có** `torch-scatter`/`torch-sparse` cho torch 2.14 [S16].
  - Hệ quả: các repo phụ thuộc torch-scatter/sparse hoặc `torch_geometric_temporal` (BAG, DyGADBench) sẽ khó cài trên Colab default.
- AddGraph chỉ cần GCN + GRU + attention. Viết bằng plain PyTorch (`torch.sparse.mm` với `Â`) là đủ; PyG chỉ là tiện ích.

### 4.3 GPU T4 / L4

- T4 = Turing (sm_75), L4 = Ada (sm_89).
- Build torch cu130 được cho là vẫn hỗ trợ sm_75; CUDA 13 bỏ các kiến trúc cũ hơn Turing **[chưa kiểm chứng]**.
- Cách kiểm tra trên Colab:
  ```python
  import torch
  print(torch.__version__, torch.cuda.get_device_name(), torch.cuda.get_arch_list())
  ```
  Kết quả cần có `sm_75` (T4) hoặc `sm_89` (L4).
- Kích thước: Bitcoin-OTC 5.881 node, Bitcoin-Alpha 3.777 node [S2]. Dense N×N float32 chỉ khoảng 138 MB / 57 MB, vừa VRAM T4 (16 GB) và L4 (24 GB). Bottleneck thật là **vòng lặp Python** trong negative sampling kiểu Ljiajie, không phải GPU. Nên vectorize.

### 4.4 Xung đột với `requires-python = ">=3.14"`

Repo đang pin `>=3.14` (`pyproject.toml`, `.python-version`).

- Colab default là 3.13, nên `pip install -e .` sẽ **bị từ chối** vì không thoả `requires-python`.
- Pin runtime 2026.07 cũng chỉ có 3.12.
- Local 3.14 vẫn khả thi: torch 2.14.1 có wheel `cp314` trên PyPI [S17], PyG cũng hỗ trợ 3.14. Vấn đề chỉ nằm ở Colab.
- **Đề xuất:** hạ thành `requires-python = ">=3.12"`. Như vậy chạy được cả Colab default (3.13), runtime pin 3.12 và local 3.14. Tránh cú pháp chỉ có ở 3.14. Đây chỉ là đề xuất, chưa sửa repo; nên ghi thành ADR vì đây là quyết định môi trường.

---

## 5. Khuyến nghị

**Điểm khởi đầu: tự implement theo paper, có đối chiếu.**

1. **Model:** viết module riêng theo eq. 1–19.
   - Đọc `rdaruwalla` làm mẫu cấu trúc; đây là bản gần paper nhất: score eq. 16, selective filter, Bernoulli sampler, có sẵn ablation.
   - Đọc `Ljiajie` để đối chiếu GRU/CAB viết tay và L2 reg.
   - **Không copy** vì cả hai không có license.
   - Nên vectorize negative sampling trên GPU.
2. **Data:** dùng protocol TADDY (MIT).
   - Raw CSV `soc-sign-bitcoin{alpha,otc}`, 50/50 theo thời gian, bỏ cạnh lặp.
   - Inject 1/5/10% vào snapshot test; snapshot size 1.000 (OTC) và 2.000 (Alpha).
   - Đây là điều kiện để so sánh được với **TADDY Table 3** (§3.6).
3. **Môi trường:** Colab default (Python 3.13, torch 2.14.1+cu130, đã cài sẵn), thêm `pip install torch_geometric` nếu cần. Không cần torch-scatter/sparse. Đổi pin repo thành `>=3.12`.
4. **Hyperparameter khởi điểm** (setting dynamic của paper):
   - GCN 3 layer, `lr=1e-3`, `γ=0.6`, `λ=5e-7`, `dropout=0.2`
   - `β=1.0`, `µ=0.3`, `d ∈ {50, 100}`
   - `ω`: paper không nêu; thử `{2, 3, 5}`. **Không dùng `ω=1`**, vì khi đó CAB vô hiệu.

**Các quyết định luận văn cần chốt** (nên đưa qua ADR / AskUserQuestion):
- **Edge weight:** Bitcoin có rating có dấu từ −10 đến +10, trong khi eq. 16 nhân với `w`. Có ba lựa chọn: unweighted như TADDY (khuyến nghị, để so sánh được); `|w|`; hoặc tách cạnh âm. Weight âm sẽ làm score âm và phá nghĩa xác suất.
- **Window ω** và **cách khởi tạo H0** (random cố định hay learnable).
- Có thêm BAG/DyGADBench làm "second opinion" hay không. Không khuyến nghị: BAG không trung thành với paper, còn DyGADBench cho kết quả Bitcoin-Alpha bất thường.

---

## 6. Mục chưa kiểm chứng

- Không chạy repo nào. Khả năng chạy trên Colab của mọi candidate đều là suy luận.
- Phiên bản torch của Ljiajie (suy từ pycache 3.6 và API cũ).
- Hỗ trợ sm_75 trong build cu130 của torch 2.14.1.
- TADDY dùng implementation AddGraph nào cho Bitcoin.
- `pip install torch_geometric` chạy sạch trên Colab 3.13 + torch 2.14.1 (rất có khả năng, vì là pure Python).
- Nguyên nhân AUC Bitcoin-Alpha thấp trong DyGADBench.

---

## Sources

- [S1] Zheng et al., *AddGraph*, IJCAI-19. PDF: https://ijcai.org/proceedings/2019/0614.pdf · trang: https://ijcai.org/proceedings/2019/614
- [S2] Liu et al., *Anomaly Detection in Dynamic Graphs via Transformer* (TADDY), TKDE 2021, arXiv v2: https://arxiv.org/abs/2106.09876 (Table 2, Table 3, §5.1.3–5.1.5)
- [S3] https://github.com/Ljiajie/Addgraph (`readme.md`, `UCI_U_Addgraph/train.py`, `framwork/model.py`, `framwork/negative_sample.py`, `Digg_D_Addgraph/framwork/model.py`)
- [S4] https://github.com/rdaruwalla/AddGraph-Anomaly-Detection-in-Dynamic-Graphs-Using-Attention-Based-Temporal-GCN (`README.md`, `capstone_addgraph/models/*.py`, `training/losses.py`, `training/negative_sampling.py`)
- [S5] https://github.com/yuetan031/TADDY_pytorch (README, tree; fork `yixinliu233/TADDY_pytorch`)
- [S6] https://github.com/KnowledgeDiscovery/StrGNN (README, `detection/Main.py`, `install.sh`)
- [S7] https://github.com/googlecolab/backend-info (`pip-freeze.gpu.txt`, `os-info-gpu.txt`, commit 2026-12-04/08)
- [S8] Colab release notes: https://colab.research.google.com/notebooks/relnotes.ipynb
- [S9] https://github.com/googlecolab/colabtools/issues/6081 (Python 3.13) · https://github.com/googlecolab/colabtools/issues/6087 (Ubuntu 24.04)
- [S10] https://github.com/Dastamn/dgadb (`pyproject.toml`, `src/dgadb/models/addgraph/*`, `configs/datasets/bitcoin-otc.yaml`, `configs/experiments/tune.yaml`, `supplementary-materials/tables/addgraph.csv`)
- [S11] Mezhoudi et al., *DyGADBench*, KDD'26: https://doi.org/10.1145/3770855.3817594
- [S12] https://github.com/Xtra-Computing/Awesome-Literature-ILoGs (AddGraph → link Ljiajie/Addgraph)
- [S13] https://github.com/frhuaaa/BAG (`README.md`, `BAG.yaml`, `models/dtdg/dtdg.py`, `detectors/edge/DTDG.py`, `detectors/utils.py`, `load_config.py`); paper: https://ojs.aaai.org/index.php/AAAI/article/view/38510
- [S14] Colab past runtime versions FAQ: https://research.google.com/colaboratory/runtime-version-faq.html
- [S15] https://github.com/pyg-team/pytorch_geometric (`pyproject.toml`, README "Additional Libraries", release 2.8.1)
- [S16] https://data.pyg.org/whl/torch-2.14.0+cu130.html
- [S17] https://pypi.org/pypi/torch/2.14.1/json (wheel `cp313`, `cp314` manylinux x86_64)
- [S18] https://github.com/yul091/GraphLogAD (`models/AddGraph.py`, README)
- [S19] https://github.com/changzong/STCAD (tree: không có file AddGraph)

# Hướng dẫn Thực hành Module 8 — Nâng cấp lên PhoBERT + ONNX + GPU

> **Mục tiêu Module 8:**
> 1. Nắm vững kỹ thuật fine-tune mô hình ngôn ngữ sâu **Transformer (`vinai/phobert-base-v2`)** vừa gọn trong giới hạn **8GB VRAM** (RTX 4060 Laptop GPU) bằng **`fp16`**, **`gradient accumulation`** và **`max_len = 128`**.
> 2. Hiểu bản chất của **ONNX & ONNX Runtime**, lý do môi trường serving dùng ONNX thay cho PyTorch nguyên bản, và sự đánh đổi giữa **độ chính xác — độ trễ — tài nguyên**.
> 3. Dựng **Jenkins GPU Inbound Agent** (nhãn `gpu`) tách biệt khỏi Controller CPU để chạy pipeline Continuous Training tự động xuất `phobert_onnx.zip`, đo đối chuẩn PyTorch vs ONNX và nạp nóng vào `visent-api`.

---

## PHẦN 1: LÝ THUYẾT CHI TIẾT (CORE CONCEPTS)

### 1. Fine-tune Transformer & Bài toán tối ưu 8GB VRAM
Mô hình **PhoBERT (`vinai/phobert-base-v2`)** có khoảng **135 triệu tham số** (nặng gấp hàng nghìn lần TF-IDF). Khi huấn luyện trên GPU chỉ có **8GB VRAM**, toàn bộ bộ nhớ phải chia cho 4 thành phần:
1. **Trọng số mô hình (Model Weights)**
2. **Gradient & Trạng thái của Optimizer (`AdamW` cần tới 8 bytes/tham số cho momentum + variance)**
3. **Activation (giá trị trung gian lưu lại để tính lan truyền ngược `backward()`)** — tăng rất nhanh theo `batch_size` và bình phương độ dài chuỗi (`max_len^2`).

Để không bị tràn VRAM (**OOM — Out Of Memory**), ta kết hợp 3 kỹ thuật cốt lõi:

| Kỹ thuật | Cơ chế hoạt động | Cấu hình trong ViSent |
| :--- | :--- | :--- |
| **Mixed Precision (`fp16`)** | Dùng `torch.amp.autocast("cuda")` tính forward/backward ở 16-bit kết hợp `GradScaler` chống tràn số dưới (`underflow`), giảm **~50% VRAM** và tăng tốc Tensor Cores gấp 2–3 lần. | `fp16: true` |
| **Gradient Accumulation** | Thay vì đưa cả `32` câu vào GPU một lúc gây tràn VRAM, chỉ nạp **`batch_size = 8`**, cộng dồn gradient qua `4` bước rồi mới gọi `optimizer.step()`. Batch hiệu dụng vẫn là `8 × 4 = 32`. | `batch_size: 8`, `grad_accum_steps: 4` |
| **Giới hạn độ dài (`max_len`)** | Độ phức tạp bộ nhớ Self-Attention tỉ lệ thuận với `O(max_len^2)`. Cắt chuỗi tối đa 128 token cho bình luận thương mại điện tử ngắn giúp giảm mạnh RAM activation. | `max_len: 128` |

---

### 2. ONNX & ONNX Runtime — Vì sao Serving dùng ONNX thay vì PyTorch nguyên bản?
**ONNX (Open Neural Network Exchange)** là định dạng đồ thị tính toán trung lập (chuẩn mở) cho mô hình AI, còn **ONNX Runtime (`onnxruntime`)** là bộ máy thực thi chuyên biệt cho suy luận (Inference).

Trong thực tế Production, kỹ sư MLOps gần như luôn xuất mô hình từ PyTorch sang ONNX để phục vụ API vì **4 lý do sống còn**:

1. **Kích thước Docker Image cực nhẹ & bảo mật:**
   - **PyTorch đầy đủ** đi kèm toàn bộ nhân huấn luyện, CUDA toolkit, thư viện phụ thuộc nặng **`2GB – 6GB`**, kéo thời gian build/push/pull container rất chậm và tăng bề mặt lỗ hổng bảo mật.
   - **ONNX Runtime CPU** chỉ nặng khoảng **`~50MB`**, giúp container `visent-api` khởi động nhanh và không đòi hỏi gắn GPU trên mọi máy chủ phục vụ web.
2. **Tối ưu đồ thị tĩnh & tăng tốc suy luận rõ rệt:**
   - PyTorch chạy đồ thị động (*eager execution*) và luôn gánh lớp quản lý Python + Autograd xung quanh từng phép tính.
   - Khi xuất ra ONNX với `do_constant_folding=True`, các hằng số được tính trước và các tầng liên tiếp (*MatMul + Add + LayerNorm*) được gộp làm một (*Operator Fusion*), chạy bằng nhân C++ đa luồng tối ưu SSE/AVX2 nên **nhanh hơn rõ rệt** (trên máy thực nghiệm đạt **`2.73x`** trên CPU mà sai số xác suất bằng **`0.0`**).
3. **Loại bỏ hoàn toàn bộ máy Autograd:**
   - Serving chỉ cần lan truyền xuôi (`forward`), không cần tính đạo hàm ngược (`backward`) nên ONNX dùng ít RAM hơn hẳn PyTorch.
4. **Độc lập framework & đa ngôn ngữ:**
   - Sau khi đã thành file `.onnx`, đội Backend có thể nạp nó từ Python, C++, Go, Rust hoặc triển khai lên TensorRT / thiết bị biên (Edge) mà không phụ thuộc vào phiên bản PyTorch lúc huấn luyện.

---

### 3. Đánh đổi giữa Độ chính xác và Độ trễ / Tài nguyên (Trade-off)
Không có mô hình nào tốt nhất cho mọi hoàn cảnh — chọn mô hình là bài toán cân bằng giữa **chất lượng ngữ nghĩa**, **độ trễ SLA** và **chi phí phần cứng**:

| Tiêu chí | Baseline TF-IDF + Logistic Regression | PhoBERT + ONNX Runtime |
| :--- | :--- | :--- |
| **Khả năng hiểu ngữ cảnh** | Đếm cụm từ bề mặt (`n-gram`), dễ nhầm trước câu phủ định phức tạp hoặc tiếng lóng dài | Hiểu sâu ngữ cảnh 2 chiều tiếng Việt, nắm bắt ngữ nghĩa tự nhiên tốt hơn |
| **Kích thước Artifact** | Rất nhỏ (`~30KB` file `.joblib`) | Lớn (`~450MB` gói `phobert_onnx.zip`) |
| **Độ trễ suy luận (CPU)** | Cực nhanh (`< 5–10 ms`) | Chậm hơn (`~31–45 ms` mỗi câu trên ONNX CPU; `124.86 ms` nếu chạy PyTorch CPU) |
| **Tài nguyên huấn luyện** | Train trên CPU trong `< 0.5 giây` | Cần GPU (`RTX 4060`) + `fp16` để fine-tune nhanh |

> [!NOTE]
> **Hiện tượng Cold-start GPU khi benchmark batch nhỏ (`488.38 ms` vs `31.60 ms`):**
> Với batch đơn lẻ (`batch_size = 1`), lần chạy đầu tiên trên CUDA phải khởi tạo cuBLAS context, cấp phát VRAM và truyền tensor từ RAM sang VRAM qua PCIe, nên tổng thời gian đo cả cold-start lên tới `488.38 ms` — chậm hơn cả ONNX CPU (`31.60 ms`). GPU chỉ thực sự phát huy vượt trội khi xử lý **batch lớn song song** (lúc huấn luyện hoặc batch inference hàng chục câu cùng lúc).

---

### 4. Kiến trúc Jenkins Controller + GPU Inbound Agent (`label 'gpu'`)
```mermaid
flowchart LR
    Gitea["Gitea Server"] -->|"Kích hoạt build"| Ctrl["Jenkins Controller CPU nhẹ"]
    Ctrl -->|"Điều phối job label gpu"| GPU["Container visent-jenkins-gpu RTX 4060"]
    GPU -->|"1. DVC Pull từ MinIO"| MinIO["MinIO Bucket visent-dvc"]
    GPU -->|"2. Fine-tune fp16 và Export ONNX"| MLflow["MLflow Server và MinIO Artifact"]
    GPU -->|"3. Promote production và gọi reload"| API["Container visent-api ONNX Runtime"]
```

---

## PHẦN 2: CÁC FILE ĐÃ XÂY DỰNG TRONG MODULE 8

1. **[ml/src/models/onnx_runtime.py](file:///d:/test%20claude/New%20folder/mlops%20practice/ml/src/models/onnx_runtime.py):** Wrapper `OnnxSentimentClassifier` chạy `onnxruntime.InferenceSession`, tính `softmax_rows` và tự nhận diện gói ZIP ONNX vs `joblib` qua `load_classifier_from_bytes()`.
2. **[ml/src/models/export_onnx.py](file:///d:/test%20claude/New%20folder/mlops%20practice/ml/src/models/export_onnx.py):** Xuất `model.onnx` (`dynamo=False`, `opset=17`, `dynamic_axes`), đóng gói `phobert_onnx.zip` và đo đối chuẩn PyTorch vs ONNX Runtime (`metrics/onnx_benchmark.json`).
3. **[ml/src/models/train_phobert.py](file:///d:/test%20claude/New%20folder/mlops%20practice/ml/src/models/train_phobert.py):** Fine-tune PhoBERT hỗ trợ `fp16`, `grad_accum_steps`, `max_len=128`, tự động xuất ONNX và log MLflow cùng giao diện với `train.py`.
4. **[Dockerfile.gpu-agent](file:///d:/test%20claude/New%20folder/mlops%20practice/Dockerfile.gpu-agent), [docker-compose.gpu.yml](file:///d:/test%20claude/New%20folder/mlops%20practice/docker-compose.gpu.yml), [requirements.gpu.txt](file:///d:/test%20claude/New%20folder/mlops%20practice/requirements.gpu.txt):** Jenkins Inbound Agent chạy `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime` gắn RTX 4060.
5. **[params.yaml](file:///d:/test%20claude/New%20folder/mlops%20practice/params.yaml), [requirements.prod.txt](file:///d:/test%20claude/New%20folder/mlops%20practice/requirements.prod.txt), [backend/api/main.py](file:///d:/test%20claude/New%20folder/mlops%20practice/backend/api/main.py), [scripts/promote_model.py](file:///d:/test%20claude/New%20folder/mlops%20practice/scripts/promote_model.py), [pipelines/Jenkinsfile.train](file:///d:/test%20claude/New%20folder/mlops%20practice/pipelines/Jenkinsfile.train):** Nâng cấp đồng bộ API (chỉ dùng `onnxruntime`, không chứa PyTorch), Smoke Test, Promotion và chạy CT trên `agent { label 'gpu' }`.
6. **[tests/test_module8.py](file:///d:/test%20claude/New%20folder/mlops%20practice/tests/test_module8.py):** Bộ kiểm thử toàn diện cho ONNX Runtime wrapper, export, fine-tune PhoBERT và cấu hình GPU.

---

## PHẦN 3: HƯỚNG DẪN THỰC HÀNH TỪNG BƯỚC

### Bước 1: Tạo Node `gpu-agent` & Khởi động Container GPU
- Trên Jenkins (`http://localhost:8081`) → **Manage Jenkins** → **Nodes** → **New Node** đặt tên **`gpu-agent`**, nhãn **`gpu`**, chế độ Inbound Agent để lấy `secret`.
```powershell
$env:JENKINS_AGENT_SECRET="<secret>"
docker compose -f docker-compose.gpu.yml up -d --build
docker exec visent-jenkins-gpu nvidia-smi
docker compose -p visent-app -f docker-compose.app.yml up -d --build api
```

### Bước 2: Chạy Continuous Training PhoBERT trên GPU Agent
- Trên Jenkins → job **`visent-train`** → **Build with Parameters** → chọn **`MODEL_BACKEND = phobert`** → **Build**.
- Job chạy trực tiếp trên `gpu-agent`, fine-tune PhoBERT bằng RTX 4060, xuất `phobert_onnx.zip`, vượt Quality Gate, Smoke Test trên `@staging` và cập nhật nóng vào `visent-api` qua `@production`.

---

## PHẦN 4: KẾT QUẢ "PHÁ THỬ" THỰC TẾ TRÊN RTX 4060 & BÀI HỌC SỰ CỐ

### 1. Phá thử A — Đo ngưỡng chiếm dụng VRAM trên RTX 4060 Laptop GPU (8GB VRAM vật lý)
Thực nghiệm tăng dần `batch_size` với `max_len=128`, `fp16=True` trong `visent-jenkins-gpu`:

| `batch_size` | Trạng thái | Peak VRAM đo thực tế | Ghi chú kỹ thuật |
| :--- | :--- | :--- | :--- |
| `8` *(Cấu hình ViSent)* | OK | **1,119 MB** (~1.1 GB) | Cực kỳ an toàn, chạy song song nhẹ nhàng |
| `16` | OK | **1,515 MB** (~1.5 GB) | Vẫn rất dư dả |
| `32` | OK | **2,299 MB** (~2.2 GB) | Mức tối ưu hiệu năng khi train tập nhỏ |
| `64` | OK | **3,883 MB** (~3.8 GB) | Chiếm gần một nửa VRAM vật lý |
| `128` | OK | **7,038 MB** (~6.9 GB) | **Sát ngưỡng trần 8GB VRAM vật lý** |
| `256` | OK trên Windows WDDM | **13,367 MB** (~13.0 GB) | Đã tràn quá 8GB VRAM vật lý, WSL2/Windows WDDM tự mượn RAM hệ thống (*Shared GPU Memory*) làm tốc độ sụt giảm mạnh; trên Linux thuần sẽ crash **`CUDA OutOfMemoryError`** ở mốc `batch_size = 256` (ngưỡng an toàn tối đa trên 8GB VRAM là `128`). |

### 2. Phá thử B — Đối chuẩn tốc độ PyTorch CPU vs PyTorch GPU vs ONNX Runtime CPU
Kết quả chạy thực tế `ml.src.models.export_onnx --benchmark-only` trên 3 câu mẫu:

| Cấu hình chạy | Độ trễ trung bình / mẫu | Tốc độ so với PyTorch | Độ lệch xác suất max | Khớp nhãn |
| :--- | :--- | :--- | :--- | :--- |
| PyTorch CPU | `124.86 ms` | `1.00x` | — | — |
| **ONNX Runtime CPU (lượt 1)** | **`45.82 ms`** | **Nhanh hơn `2.73x`** | **`0.0`** | **100% (`True`)** |
| PyTorch CUDA (gồm cold-start) | `488.38 ms` | *(chậm do khởi tạo CUDA batch=1)* | — | — |
| **ONNX Runtime CPU (lượt 2 warm)** | **`31.60 ms`** | **Nhanh hơn `15.46x` so với CUDA cold-start** | **`0.0`** | **100% (`True`)** |

### 3. Ba lỗi thực tế đã xử lý trong Module 8
1. **Xung đột ABI `RuntimeError: operator torchvision::nms does not exist`:** Khi `pip` kéo `transformers 5.x`, `image_utils.py` kéo `torchvision` bị lệch phiên bản với `torch 2.5.1`. Khắc phục bằng cách ghim `transformers>=4.44.0,<5.0.0` và gỡ `torchvision`, `torchaudio` không dùng trong `Dockerfile.gpu-agent`.
2. **Lỗi `ModuleNotFoundError: No module named 'onnxscript'`:** Bản PyTorch mới trong image bật mặc định `dynamo=True` cho `torch.onnx.export()`. Khắc phục bằng cách truyền `dynamo=False` tự động khi `inspect.signature(torch.onnx.export)` có tham số `dynamo`, giúp xuất `model.onnx` ổn định với `dynamic_axes` mà không cần rebuild lại container GPU.
3. **Lỗi font tiếng Việt (dấu ``) trên Jenkins log & timeout tải gói ~450MB:** Bổ sung `LANG=C.UTF-8` trong `Dockerfile.gpu-agent` và tăng timeout upload/download MLflow lên `300s` + API reload lên `180s`.


# Hướng dẫn Thực hành Module 7 — Pipeline Huấn luyện Tự động & Model Registry

> **Mục tiêu Module 7:**
> 1. Hiểu bản chất của **Continuous Training (CT)** và lý do tách **vòng đời mô hình (Model Lifecycle)** khỏi **vòng đời mã nguồn (Code Lifecycle)**.
> 2. Xây dựng cổng kiểm soát hai lớp: **Data Quality Gate** (`validate.py`) và **Model Quality Gate** (`promote_model.py`).
> 3. Quản lý vòng đời mô hình trên **MLflow Model Registry** bằng **Aliases** (`@staging` → `@production` trên MLflow 3.x).
> 4. Nâng cấp **FastAPI** nạp mô hình trực tiếp từ MLflow Registry qua mạng Docker, phân biệt `/health` (Liveness) với `/ready` (Readiness), hỗ trợ nạp nóng qua `/model/reload` mà **không cần build lại Docker image**.

---

## PHẦN 1: LÝ THUYẾT CHI TIẾT (CORE CONCEPTS)

### 1. Continuous Training (CT) khác gì CI/CD truyền thống?
Trong phát triển phần mềm truyền thống, **CI/CD** chỉ chạy khi lập trình viên sửa **mã nguồn** (`code`). Tuy nhiên, một hệ thống AI còn thay đổi bởi **dữ liệu mới** và **siêu tham số** (`params.yaml`) ngay cả khi không có dòng code Python nào đổi.

| Tiêu chí | CI/CD Code (`Jenkinsfile`) | Continuous Training (`Jenkinsfile.train`) |
| :--- | :--- | :--- |
| **Tác nhân kích hoạt** | `git push` sửa code API, UI, test | Dữ liệu mới từ DVC, đổi `params.yaml`, hoặc cảnh báo Drift |
| **Bước kiểm định đầu vào** | Lint (`ruff`), Unit Test & Coverage (`pytest`) | **Data Quality Gate** (kiểm tra schema, tỉ lệ nhiễu, cân bằng lớp) |
| **Sản phẩm tạo ra** | Docker Image gắn tag Git SHA | Phiên bản mô hình (`Model Version`) trong MLflow Registry |
| **Cổng kiểm duyệt** | Tỉ lệ bao phủ test (`>= 90%`) | **Model Quality Gate** (so sánh `test_macro_f1` & ngưỡng sàn với `@production`) |
| **Cách đưa lên Production** | Chạy container image mới | Gán alias `@production` → gọi `POST /model/reload` không cần build lại image |

Luồng hoạt động 6 giai đoạn của `pipelines/Jenkinsfile.train`:

```mermaid
flowchart LR
    S1["1. Checkout và Setup"] --> S2["2. DVC Pull từ MinIO"]
    S2 --> S3["3. Validate Data"]
    S3 --> S4["4. DVC Repro và MLflow Log"]
    S4 -->|"Đạt Quality Gate"| S5["5. Gán staging rồi Smoke Test"]
    S5 -->|"Đạt Smoke Test"| S6["6. Promote production và Reload API"]
```

---

### 2. MLflow Model Registry & Vòng đời Aliases (`@staging` → `@production`)
Ở Module 6 (**Tracking**), ta lưu hàng loạt lần thử nghiệm (`Runs`). Tuy nhiên, phần lớn các Run chỉ là bản nháp. **Model Registry** đóng vai trò "phòng kiểm soát phát hành" cho những mô hình đủ chuẩn phục vụ người dùng:

- Từ **MLflow 2.9+ và 3.x**, khái niệm *Stage* cứng cũ (`Staging`, `Production`) được thay thế dần bằng **Model Aliases** linh hoạt (`@staging`, `@production`):
  - **Chưa gán alias (Candidate):** Phiên bản mới đăng ký (`Version 3`), chỉ lưu vết lịch sử. Nếu bị Quality Gate từ chối (`REJECTED`), nó vĩnh viễn nằm ở trạng thái này và không chạm tới hệ thống thật.
  - **`@staging`:** Mô hình đã vượt qua Quality Gate về mặt điểm số, được đưa lên `@staging` để tải lại artifact thật từ MinIO về chạy **Smoke Test** (kiểm tra giải mã `joblib`, thời gian phản hồi, dự đoán đúng các câu mẫu và tổng xác suất hợp lệ).
  - **`@production`:** Sau khi qua được `@staging`, alias `@production` được trỏ sang phiên bản mới. Nếu muốn **Rollback** khẩn cấp về bản cũ, kỹ sư chỉ việc trỏ lại `@production` về `Version N-1` và gọi `POST /model/reload` (mất dưới 1 giây!).

```mermaid
flowchart LR
    R["MLflow Run mới"] -->|"Đăng ký Version N"| V["Model Version N"]
    V -->|"Vượt Quality Gate"| ST["Gán alias staging"]
    ST -->|"Đạt Smoke Test"| PR["Gán alias production"]
    PR -->|"Trigger reload"| API["FastAPI nạp Version N vào RAM"]
    V -.->|"Kém hơn bản cũ"| RJ["Gắn nhãn REJECTED và Dừng Pipeline"]
```

---

### 3. Quality Gate đa chiều: Ngoài F1 nên kiểm tra thêm những chỉ số nào?
Trong đồ án thực hành, ta ưu tiên `test_macro_f1` làm tiêu chí chính vì tập dữ liệu cảm xúc 3 lớp có thể bị lệch nhãn (khi đó Accuracy dễ gây ảo giác). Nhưng trong môi trường Production thực tế, một mô hình có `F1` cao vẫn có thể làm sập hệ thống nếu bỏ qua 5 tiêu chí sau:

1. **Độ trễ suy luận (Inference Latency p95 / p99):**
   - Ví dụ ở Module 8, PhoBERT bản PyTorch đạt F1 cao hơn TF-IDF +0.05 nhưng lại tốn `800ms` mỗi request trên CPU, vượt quá giới hạn SLA `100ms` của trang thương mại điện tử → cần chặn hoặc ép xuất sang ONNX trước khi lên Production.
2. **Chất lượng theo từng lớp & từng lát cắt dữ liệu (Per-class Precision/Recall & Slice Metrics):**
   - Hai lớp `positive` và `neutral` có thể kéo điểm `macro_f1` trung bình lên `0.88`, nhưng lớp **`negative` (khiếu nại của khách)** lại tụt Recall xuống `0.50` — làm hệ thống bỏ lọt hàng loạt bình luận tiêu cực nghiêm trọng. Gate nên đặt sàn riêng cho lớp quan trọng (ví dụ `recall_negative >= 0.80`).
3. **Smoke Test hành vi & hợp lệ toán học (Behavioral & Invariance Checks):**
   - Kiểm tra file artifact có giải mã nguyên vẹn từ MinIO hay không, xác suất trả ra có cộng lại bằng `1.0` không, và các câu "hiển nhiên" (Golden Test Cases) có bị đảo ngược nhãn vô lý hay không.
4. **Kích thước mô hình & Tiêu thụ RAM / VRAM:**
   - Nếu mô hình mới phình to bất thường từ `5MB` lên `4GB` vượt quá giới hạn RAM của container `visent-api`, container sẽ chết do lỗi OOMKill khi nạp nóng.
5. **Độ hiệu chỉnh xác suất (Confidence Calibration / Log-loss) & Phân bố nhãn:**
   - Đảm bảo mô hình không trả độ tự tin giả tạo (lúc nào cũng `0.999` dù đoán sai) và không sụp đổ về việc chỉ đoán một nhãn duy nhất.

---

### 4. Tách vòng đời Model khỏi Code & Phân biệt `/health` với `/ready`
Khi FastAPI đọc trực tiếp `models:/visent-sentiment@production` thay vì đóng gói file `model.joblib` vào Docker image:
- **Code ổn định, Model cập nhật liên tục:** Đội ML có thể huấn luyện lại mô hình hằng đêm trên dữ liệu mới và nâng cấp API lên `Version 4`, `Version 5` không cần build lại Docker image hay push Registry.
- **Liveness (`/health`) vs Readiness (`/ready`):**
  - **`/health` (Liveness Probe):** Trả `HTTP 200` (kèm `status: "degraded"` nếu chưa có model) để báo với Docker/Kubernetes rằng *"tiến trình web server vẫn đang sống, đừng tự ý restart liên tục"*, nhờ đó kỹ sư còn vào kiểm tra `model_error` hoặc gọi `/model/reload` khắc phục.
  - **`/ready` (Readiness Probe):** Trả **`HTTP 503 Service Unavailable`** nếu chưa nạp được mô hình vào RAM, báo cho Load Balancer / Nginx tạm thời không đẩy request của người dùng thật vào bản thể chưa sẵn sàng.

---

## PHẦN 2: CÁC FILE ĐÃ XÂY DỰNG TRONG MODULE 7

1. **[ml/src/tracking.py](file:///d:/test%20claude/New%20folder/mlops%20practice/ml/src/tracking.py):** Mở rộng `MlflowTracker` với các API của Model Registry (`get_or_create_registered_model`, `register_model_version`, `set_model_alias`, `get_model_version_by_alias`, `get_run_metrics`, `download_artifact_bytes`).
2. **[ml/src/data/validate.py](file:///d:/test%20claude/New%20folder/mlops%20practice/ml/src/data/validate.py):** Cổng kiểm định chất lượng dữ liệu trước khi train (`validate_dataset`).
3. **[ml/src/models/train.py](file:///d:/test%20claude/New%20folder/mlops%20practice/ml/src/models/train.py):** Xuất thêm `artifact_uri` và hỗ trợ `--run-metadata-out metrics/train_run.json`.
4. **[scripts/promote_model.py](file:///d:/test%20claude/New%20folder/mlops%20practice/scripts/promote_model.py):** Cổng Quality Gate (`evaluate_quality_gate`), Smoke Test artifact tải về từ `@staging` (`smoke_test_model_bytes`), gán alias `@production`, hỗ trợ `--status` và rollback nhanh qua `--version <N> --alias production`.
5. **[backend/api/schemas.py](file:///d:/test%20claude/New%20folder/mlops%20practice/backend/api/schemas.py) & [backend/api/main.py](file:///d:/test%20claude/New%20folder/mlops%20practice/backend/api/main.py):** Tích hợp `load_model_from_mlflow()`, bổ sung `/ready`, `POST /model/reload`, và hiển thị `model_version` trên `/predict`.
6. **[pipelines/Jenkinsfile.train](file:///d:/test%20claude/New%20folder/mlops%20practice/pipelines/Jenkinsfile.train):** Pipeline CT 6 stage tự động kéo dữ liệu DVC, kiểm định, tái huấn luyện, đánh giá Quality Gate, promote và verify API.
7. **[docker-compose.app.yml](file:///d:/test%20claude/New%20folder/mlops%20practice/docker-compose.app.yml) & [requirements.prod.txt](file:///d:/test%20claude/New%20folder/mlops%20practice/requirements.prod.txt):** Truyền biến môi trường `MLFLOW_TRACKING_URI`, `MLFLOW_MODEL_NAME`, `MLFLOW_MODEL_ALIAS=production` cho `visent-api`.
8. **[tests/test_module7.py](file:///d:/test%20claude/New%20folder/mlops%20practice/tests/test_module7.py):** Kiểm thử toàn bộ Model Registry client, data validation, Quality Gate, Smoke Test, hot-reload API và `/ready` 503.

---

## PHẦN 3: HƯỚNG DẪN THỰC HÀNH TỪNG BƯỚC

### Bước 1: Kiểm định dữ liệu, Train & Promote Model Version đầu tiên
```powershell
.\.venv\Scripts\dvc.exe add data/raw/reviews_sample.csv
.\.venv\Scripts\dvc.exe repro
.\.venv\Scripts\dvc.exe push

.\.venv\Scripts\python.exe -m ml.src.data.validate
.\.venv\Scripts\python.exe -m ml.src.models.train --tracking-uri http://localhost:5001 --run-name registry_v1 --run-metadata-out metrics/train_run.json
.\.venv\Scripts\python.exe -m scripts.promote_model --tracking-uri http://localhost:5001 --run-metadata metrics/train_run.json
.\.venv\Scripts\python.exe -m scripts.promote_model --tracking-uri http://localhost:5001 --status
```

### Bước 2: Build lại container App 1 lần để kích hoạt nạp động từ MLflow
```powershell
docker compose -p visent-app -f docker-compose.app.yml up -d --build
curl.exe http://localhost:8000/ready
curl.exe --% -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d "{\"text\": \"Sản phẩm đóng gói rất cẩn thận, cực kỳ hài lòng!\"}"
```

### Bước 3: Chạy Pipeline Continuous Training `visent-train` trên Jenkins
- Tạo job Pipeline `visent-train` trên Jenkins (`http://localhost:8081`) trỏ Script Path về `pipelines/Jenkinsfile.train` (nhánh `*/develop`).
- Chạy **Build with Parameters** để thấy pipeline tự động chạy đủ 6 stage và chuyển `visent-api` sang phiên bản mới mà **không cần `docker build`**.

---

## PHẦN 4: KỊCH BẢN "PHÁ THỬ" & BÀI HỌC THỰC TẾ

### 1. Phá thử A — Quality Gate chặn mô hình kém hơn `@production`
- Khi chạy `visent-train` (hoặc truyền `--min-f1 0.95`), ứng viên có F1 thấp hơn ngưỡng sàn hoặc thấp hơn `@production` bị chặn ngay tại Stage 5 với mã lỗi **`exit code 2` (`[QUALITY GATE REJECTED]`)**, bảo vệ an toàn cho API đang chạy.

### 2. Phá thử B — Ép API trỏ tới model không tồn tại trên Registry
```powershell
$env:MLFLOW_MODEL_NAME="model-khong-ton-tai"
docker compose -p visent-app -f docker-compose.app.yml up -d --no-build api
curl.exe -i http://localhost:8000/health
curl.exe -i http://localhost:8000/ready
```
- **Kết quả quan sát:** `/health` trả `200 OK` (`status="degraded"`, `model_loaded=false`, hiện rõ lỗi `model_error`), còn `/ready` trả **`503 Service Unavailable`** để ngăn điều hướng traffic lỗi vào container.

### 3. Ba bài học thực tế đã gặp và xử lý trong Module 7
1. **MLflow 3.18 trả HTTP `400 INVALID_PARAMETER_VALUE` khi alias chưa tồn tại:** Khác với bản 2.x (trả 404), MLflow 3.18 trả HTTP 400 với thông báo `"Registered model alias ... not found."` khi model đã tồn tại nhưng chưa gán alias. Đã khắc phục trong `ml/src/tracking.py`.
2. **Jenkins Build #1 để rỗng `parameters {}`:** Lần Build #1 của job Pipeline mới tạo mới chỉ đọc cấu trúc `Jenkinsfile`, chưa nạp biến môi trường từ `parameters {}`. Cần luôn đặt giá trị mặc định POSIX shell (`${MIN_F1_THRESHOLD:-0.65}`) trong `Jenkinsfile.train`.
3. **Bẫy Data Leakage tạo điểm `1.0000` ảo:** Khi lỡ chạy `train.py` trực tiếp trên 90 mẫu raw thay vì 72 mẫu qua `prepare.py`, mô hình "học thuộc lòng tập test" cho điểm `1.0000`, khiến mô hình trung thực (`0.8857`) chạy trên `visent-train` bị Quality Gate từ chối. Cách xử lý là dùng `scripts/promote_model.py --version 3 --alias production` để đưa bản trung thực làm chuẩn.


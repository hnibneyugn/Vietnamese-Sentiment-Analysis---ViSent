# Hướng dẫn Thực hành Module 6 — Theo dõi Thí nghiệm với MLflow (Experiment Tracking)

> **Mục tiêu Module 6:**
> 1. Hiểu sâu các khái niệm cốt lõi của **Experiment Tracking**: `Experiment`, `Run`, `Params`, `Metrics`, `Tags`, `Artifacts` và sự khác biệt giữa **MLflow Tracking** với **MLflow Model Registry**.
> 2. Dựng hạ tầng **MLflow Tracking Server** chuẩn Production gồm **PostgreSQL** làm *Backend Store* (lưu siêu dữ liệu) và **MinIO S3** (`visent-mlflow`) làm *Artifact Store* (lưu file mô hình, ma trận nhầm lẫn) thông qua cơ chế **Artifact Proxy (`--serve-artifacts`)**.
> 3. Tích hợp ghi log tự động vào `ml/src/models/train.py` (kèm mã băm dữ liệu `dvc_data_md5`) và chạy loạt **9 thực nghiệm** với `scripts/run_experiments.py` để so sánh trực quan bằng biểu đồ **Parallel Coordinates Plot** trên MLflow UI.

---

## PHẦN 1: LÝ THUYẾT CHI TIẾT (CORE CONCEPTS)

### 1. Vì sao DVC + Git là chưa đủ khi thử nghiệm nhiều mô hình?
Ở Module 5, **Git + DVC** đã giúp ta quản lý phiên bản của dữ liệu và tái lập pipeline tại một commit bất kỳ. Tuy nhiên, trong quá trình nghiên cứu và tinh chỉnh mô hình (Hyperparameter Tuning), một kỹ sư ML thường chạy **hàng chục đến hàng trăm lần thử nghiệm** với các tổ hợp `ngram_max`, `C`, `max_features`, `learning_rate` khác nhau:
- Nếu mỗi lần thử nghiệm đều phải `git commit` thì lịch sử Git sẽ ngập tràn các commit nháp.
- Rất khó trả lời nhanh câu hỏi: *"Trong 20 lần chạy hôm nay, tổ hợp siêu tham số nào cho điểm `test_macro_f1` cao nhất trên tập dữ liệu có mã băm `c5bbe29e`?"*

**MLflow Tracking** giải quyết bài toán này bằng cách cung cấp một máy chủ ghi nhật ký tập trung và giao diện biểu đồ để so sánh mọi lần chạy.

| Khái niệm trong MLflow | Ý nghĩa | Ví dụ trong dự án ViSent |
| :--- | :--- | :--- |
| **Experiment (Thí nghiệm)** | Thư mục nhóm các lần chạy có cùng mục tiêu bài toán | `visent-sentiment` |
| **Run (Lần chạy)** | Một lần thực thi huấn luyện cụ thể (`run_id` duy nhất) | `exp06_ng2_C1.0_mf5000` |
| **Parameters (`params`)** | Đầu vào cấu hình cố định của lần chạy (chuỗi/số bất biến) | `ngram_max=2`, `c_value=1.0`, `max_features=5000`, `dvc_data_md5` |
| **Metrics (`metrics`)** | Chỉ số đo lường chất lượng đầu ra (số thực, có thể vẽ đồ thị) | `train_accuracy`, `train_macro_f1`, `test_accuracy`, `test_macro_f1` |
| **Tags (`tags`)** | Nhãn bổ sung để phân loại và tìm kiếm Run | `model.type=tfidf-logreg`, `dvc.data_md5=...` |
| **Artifacts (`artifacts`)** | Các file kết quả sinh ra từ lần chạy (dung lượng từ vài KB đến vài GB) | `model.joblib`, `confusion_matrix.json` |

---

### 2. Kiến trúc MLflow Server: Tách biệt Backend Store và Artifact Store
Một hệ thống MLflow chuẩn công nghiệp **không bao giờ lưu chung** siêu dữ liệu (metadata) và file mô hình nặng vào cùng một nơi, mà chia làm 2 kho lưu trữ chuyên biệt:

```mermaid
flowchart LR
    subgraph Client["Máy trạm hoặc Jenkins Runner"]
        T["train.py và run_experiments.py"]
    end

    subgraph Server["Docker Network visent-net"]
        M["MLflow Server cổng 5001"]
        PG["PostgreSQL Backend Store cổng 5432"]
        S3["MinIO Artifact Store bucket visent-mlflow"]
    end

    T -->|"1. POST REST API params và metrics"| M
    T -->|"2. PUT Artifact qua serve-artifacts"| M
    M -->|"Lưu bảng experiments, runs, metrics"| PG
    M -->|"Đẩy file model.joblib và confusion_matrix.json"| S3
```

1. **Backend Store (`PostgreSQL` - container `visent-postgres`):**
   - Lưu trữ dữ liệu có cấu trúc dạng bảng quan hệ: danh sách Experiments, `run_id`, thời gian chạy, các cặp khoá-giá trị `params`, `metrics`, `tags`.
   - Nhờ lưu trong PostgreSQL có đánh chỉ mục (Index), khi bạn lọc hoặc sắp xếp hàng nghìn Runs theo `test_macro_f1 DESC` trên giao diện Web, truy vấn SQL trả kết quả trong vài mili-giây.
2. **Artifact Store (`MinIO S3` - bucket `visent-mlflow`):**
   - Lưu trữ các file nhị phân lớn (`model.joblib`, trọng số mạng nơ-ron, biểu đồ, `confusion_matrix.json`).
3. **Cơ chế `--serve-artifacts` (Artifact Proxy):**
   - Nếu không bật `--serve-artifacts`, máy chạy `train.py` phải tự giữ mật khẩu S3/MinIO (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`) để tải thẳng file lên MinIO.
   - Khi bật `--serve-artifacts`, chỉ một mình **MLflow Server** giữ khóa kết nối tới MinIO. Máy trạm chỉ cần gọi HTTP `PUT` lên cổng `5001` của MLflow Server, và MLflow Server sẽ làm cầu nối chuyển tiếp (proxy) file đó vào bucket `visent-mlflow` an toàn.

---

### 3. Phân biệt MLflow Tracking (Module 6) và MLflow Model Registry (Module 7)
Hai thành phần này nằm chung trên giao diện MLflow nhưng phục vụ hai giai đoạn khác nhau:

| Tiêu chí | MLflow Tracking (Module 6) | MLflow Model Registry (Module 7) |
| :--- | :--- | :--- |
| **Mục đích chính** | Ghi lại **mọi lần thử nghiệm** (kể cả các lần chạy nháp, điểm thấp) trong quá trình nghiên cứu. | Quản lý **vòng đời phát hành** của những mô hình đã được tuyển chọn để đưa lên môi trường thật. |
| **Đơn vị quản lý** | **Run** (`run_id` gắn với bộ tham số và điểm số). | **Registered Model Version** (`Version 1`, `Version 2` gắn với trạng thái `Staging`, `Production`, `Archived`). |
| **Ai sử dụng nhiều nhất?** | Data Scientist / ML Engineer khi tìm siêu tham số tối ưu. | Pipeline CI/CD/CT (Jenkins) và dịch vụ FastAPI khi nạp mô hình phục vụ người dùng. |

---

### 4. Bộ Ba Tái Lập Thí Nghiệm (The Reproducibility Triad)
Để một mô hình Học máy có thể tái lập chính xác 100% kết quả sau nhiều tháng, mỗi Run trên MLflow bắt buộc phải liên kết đủ 3 yếu tố:

```mermaid
flowchart TD
    R["Tái lập 100% Kết quả Mô hình"]
    G["1. Phiên bản Code và Cố định Seed"]
    D["2. Phiên bản Dữ liệu DVC Hash"]
    P["3. Siêu tham số trên MLflow Run"]

    G --> R
    D --> R
    P --> R
```

- Nếu chỉ lưu bộ siêu tham số (`c_value=1.0, max_features=5000`) mà **không lưu mã băm dữ liệu (`dvc_data_md5`)**: khi tập dữ liệu `train.csv` được cập nhật thêm 500 câu bình luận mới ở tuần sau, chạy lại cùng bộ siêu tham số đó sẽ ra một mô hình và điểm F1 hoàn toàn khác.
- Nhờ hàm `extract_dvc_data_hash()` đọc mã `md5` từ `dvc.lock` và log vào từng Run, bất kỳ lúc nào bạn mở một Run cũ trên MLflow cũng biết chính xác nó đã học trên phiên bản dữ liệu nào.

---

## PHẦN 2: CÁC FILE ĐÃ XÂY DỰNG TRONG MODULE 6

1. **[Dockerfile.mlflow](file:///d:/test%20claude/New%20folder/mlops%20practice/Dockerfile.mlflow):**
   - Đóng gói image `visent-mlflow:0.6.0` từ `python:3.12-slim`, cài đặt `mlflow`, driver PostgreSQL (`psycopg[binary]` v3 + `psycopg2-binary`) và thư viện S3 (`boto3`), kèm `HEALTHCHECK` kiểm tra `/health`.
2. **[docker-compose.data.yml](file:///d:/test%20claude/New%20folder/mlops%20practice/docker-compose.data.yml):**
   - Bổ sung 2 dịch vụ `postgres` (`postgres:16-alpine`, lưu tại volume `visent_postgres_data`) và `mlflow` (cổng `5001:5000`, kết nối Backend Store `postgresql+psycopg://...` và Artifact Store `s3://visent-mlflow/artifacts`).
3. **[ml/src/tracking.py](file:///d:/test%20claude/New%20folder/mlops%20practice/ml/src/tracking.py):**
   - Triển khai `MlflowTracker` giao tiếp chuẩn MLflow REST API 2.0 + Artifact Proxy và hàm `extract_dvc_data_hash()` đọc mã băm dữ liệu từ `dvc.lock`.
4. **[ml/src/models/train.py](file:///d:/test%20claude/New%20folder/mlops%20practice/ml/src/models/train.py):**
   - Bổ sung `save_confusion_matrix()` xuất file `metrics/confusion_matrix.json` và tích hợp ghi log tự động (`params`, `metrics`, `artifacts`) lên MLflow khi truyền `--tracking-uri`.
5. **[scripts/run_experiments.py](file:///d:/test%20claude/New%20folder/mlops%20practice/scripts/run_experiments.py):**
   - Tự động chạy lưới **9 thực nghiệm** với các tổ hợp `ngram_max`, `c_value`, `max_features` khác nhau, in bảng xếp hạng và lưu lại mô hình tốt nhất.
6. **[tests/test_module6.py](file:///d:/test%20claude/New%20folder/mlops%20practice/tests/test_module6.py):**
   - Kiểm thử toàn diện `MlflowTracker`, trích xuất hash DVC, ma trận nhầm lẫn, kiểm chứng tính tái lập khi cố định seed và cấu hình hạ tầng.

---

## PHẦN 3: HƯỚNG DẪN THỰC HÀNH TỪNG BƯỚC

### Bước 1: Khởi động cụm Data & MLflow Stack
```powershell
docker compose -f docker-compose.data.yml up -d --build
curl.exe http://localhost:5001/health
```
- Giao diện MLflow UI: **`http://localhost:5001`** *(Lưu ý trên MLflow 3.x: chọn chế độ **Model training** ở góc trên bên trái dưới logo MLflow)*.

### Bước 2: Chạy loạt 9 thực nghiệm và so sánh trên MLflow
```powershell
.\.venv\Scripts\python.exe -m scripts.run_experiments --tracking-uri http://localhost:5001
```
- Mở `http://localhost:5001` → vào experiment `visent-sentiment` → chọn tab **Model training**.
- Chọn cả 9 runs → bấm **Compare** → xem biểu đồ **Parallel Coordinates Plot** để thấy mối tương quan giữa `c_value`, `max_features`, `ngram_max` và độ chính xác.

---

## PHẦN 4: KỊCH BẢN "PHÁ THỬ" & BÀI HỌC THỰC TẾ

### 1. Thử nghiệm tính tái lập (Reproducibility Check)
Chạy 2 lần liên tiếp với cùng một bộ siêu tham số và cố định `random_state=42`:
```powershell
.\.venv\Scripts\python.exe -m ml.src.models.train --tracking-uri http://localhost:5001 --run-name repro_check_1
.\.venv\Scripts\python.exe -m ml.src.models.train --tracking-uri http://localhost:5001 --run-name repro_check_2
```
- **Kết quả:** Cả `repro_check_1` và `repro_check_2` đều cho `Train Accuracy / F1` và `Test Accuracy / F1` khớp nhau tuyệt đối đến từng chữ số thập phân, đồng thời mang cùng mã `dvc_data_md5`.

### 2. Lỗi thực tế đã xử lý trong Module 6
- **Lỗi `ModuleNotFoundError: No module named 'psycopg'` khi khởi động container `visent-mlflow`:**
  - *Nguyên nhân:* Bản MLflow 3.x kết hợp SQLAlchemy 2.x ưu tiên sử dụng driver `psycopg` (phiên bản 3) khi gặp chuỗi kết nối `postgresql://`, trong khi image ban đầu chỉ cài `psycopg2-binary`.
  - *Cách khắc phục:* Bổ sung `"psycopg[binary]>=3.2.0"` vào `Dockerfile.mlflow` và chỉ định rõ `postgresql+psycopg://mlflow:mlflow_pass@postgres:5432/mlflow_db`.
- **Giao diện MLflow 3.18 mặc định mở tab `GenAI` (Traces):**
  - *Cách khắc phục:* Chuyển công tắc `[ GenAI | Model training ]` ở góc trên cùng bên trái sang **Model training** để hiển thị danh sách Runs, Metrics và biểu đồ Parallel Coordinates.


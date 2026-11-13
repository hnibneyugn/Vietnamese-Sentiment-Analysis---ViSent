# Hướng dẫn Thực hành & Lý thuyết Chi tiết — Module 5: Version Dữ liệu với DVC & MinIO (`m5-done`)

---

## PHẦN 1: LÝ THUYẾT CHI TIẾT

### 1.1. Vì sao Git thất bại khi quản lý Dữ liệu lớn & File Model?
Trong phần mềm truyền thống, bạn chỉ có **Code**. Nhưng trong Machine Learning, một hệ thống được tạo thành từ:
$$\text{Hệ thống ML} = \text{Code} + \text{Dữ liệu (Data)} + \text{Siêu tham số (Hyperparameters)}$$

Tại sao không đẩy thẳng 5GB dữ liệu huấn luyện và các file `model.joblib` / `model.onnx` vào Git?
1. **Git lưu toàn bộ lịch sử tại mọi máy trạm (`.git/objects`):** Nếu bạn commit 10 phiên bản của một tập dữ liệu nặng 500MB vào Git, thư mục `.git` sẽ phình lên 5GB. Mỗi lần `git clone` hoặc mỗi lần Jenkins chạy `Checkout` sẽ làm nghẽn mạng và treo máy chủ.
2. **Git không thể `diff` hiệu quả file nhị phân hoặc CSV khổng lồ:** Chỉ cần thêm 100 dòng vào file CSV lớn, Git phải nén và lưu lại một bản sao mới hoàn toàn.

---

### 1.2. Kiến trúc bên dưới của DVC (Data Version Control) & S3 Storage (MinIO)
**DVC** giải quyết bài toán trên bằng cách kết hợp **Git** (lưu file con trỏ văn bản siêu nhẹ) và **Object Storage chuẩn S3 (MinIO / Pigsty Silo)** (lưu file dữ liệu nặng theo cơ chế **Content-Addressable Storage - CAS**):

```mermaid
flowchart TD
    CSV["reviews_sample.csv - Dữ liệu thật"]
    DVCFile["reviews_sample.csv.dvc - Chứa mã MD5"]
    DVCLock["dvc.lock - Khoá MD5 toàn bộ pipeline"]
    LocalCache["Thư mục .dvc cache nội bộ"]
    GitRepo["Gitea Server - Lưu Code, params.yaml, .dvc, dvc.lock"]
    S3Obj["MinIO Bucket visent-dvc - Lưu dữ liệu và model thật"]

    CSV -->|"dvc add"| DVCFile
    CSV -->|"Lưu bản gốc"| LocalCache
    DVCFile -->|"git push"| GitRepo
    DVCLock -->|"git push"| GitRepo
    LocalCache -->|"dvc push"| S3Obj
    S3Obj -->|"dvc pull"| LocalCache
```

- **Cơ chế Content-Addressable Storage (CAS) theo mã MD5:**
  - Khi bạn chạy `dvc add data/raw/reviews_sample.csv`, DVC tính mã băm MD5 của nội dung file: `0b33918c2ee3a26c02e7691e81595170`.
  - Nó lấy **2 ký tự đầu (`0b`)** làm tên thư mục và **30 ký tự còn lại (`33918c...`)** làm tên file trên MinIO: `storage/files/md5/0b/33918c2ee3a26c02e7691e81595170`.
  - **Lợi ích tuyệt vời:**
    - Nếu 2 commit dùng chung một tập dữ liệu không đổi, mã MD5 giống hệt nhau nên trên MinIO chỉ tốn dung lượng lưu trữ **1 lần duy nhất (Deduplication)**.
    - Nếu nội dung dữ liệu thay đổi dù chỉ 1 dấu phẩy, mã MD5 sẽ đổi sang chuỗi mới và tạo thành một đối tượng mới trên MinIO, **không bao giờ làm mất hay ghi đè phiên bản dữ liệu cũ**!

---

### 1.3. Đồ thị DAG (`dvc.yaml`) và Giải phẫu file `dvc.lock`
Thay vì viết một script khổng lồ làm tất cả mọi việc, DVC khuyến khích chia pipeline thành một **Đồ thị có hướng không chu trình (DAG - Directed Acyclic Graph)** trong [`dvc.yaml`](../dvc.yaml):

```mermaid
flowchart LR
    Raw["reviews_sample.csv"] --> Prep["Stage 1 - prepare"]
    ParamsPrep["params.yaml - test_size, random_state"] --> Prep
    Prep --> TrainCSV["train.csv"]
    Prep --> TestCSV["test.csv"]

    TrainCSV --> Train["Stage 2 - train"]
    ParamsTrain["params.yaml - max_features, c_value, ngram_max"] --> Train
    Train --> Model["model.joblib"]

    Model --> Eval["Stage 3 - evaluate"]
    TestCSV --> Eval
    Eval --> Metrics["eval_metrics.json"]
```

#### Giải phẫu bên trong file [`dvc.lock`](../dvc.lock):
Khi bạn chạy `uv run dvc repro`, DVC tự động sinh ra file `dvc.lock`. Hãy nhìn vào cấu trúc của 1 stage trong `dvc.lock`:
```yaml
  train:
    cmd: python -m ml.src.models.train --data-path data/processed/train.csv
    deps:
    - path: data/processed/train.csv
      md5: c5bbe29ea1f37bcf5d24394a2f96f29c
    - path: ml/src/models/train.py
      md5: e3f143c5587e3fdc0007a57fa4bf8a94
    params:
      params.yaml:
        train.c_value: 1.0
        train.max_features: 5000
    outs:
    - path: models/model.joblib
      md5: b865c692c926fdf411d05fa93205f471
```
**2 tác dụng sống còn của `dvc.lock`:**
1. **Caching thông minh theo từng chặng:** Khi bạn sửa `train.c_value` từ `1.0` sang `2.0` và gõ `dvc repro`, DVC kiểm tra thấy `deps` và `params` của stage `prepare` không hề đổi mã `md5` so với `dvc.lock`. Nó lập tức báo `Stage 'prepare' didn't change, skipping` và chỉ chạy lại từ stage `train` trở đi! (Trong thực tế nếu bước tiền xử lý dữ liệu mất 2 tiếng, tính năng này giúp bạn tiết kiệm 2 tiếng mỗi lần tinh chỉnh siêu tham số).
2. **Du hành thời gian (Time-travel Reproducibility):** Khi bạn cần quay lại đúng mô hình và dữ liệu của 3 tháng trước:
   ```powershell
   git checkout <commit_3_tháng_trước>
   uv run dvc checkout   # (hoặc uv run dvc pull)
   ```
   Git khôi phục lại file `dvc.lock` của 3 tháng trước, còn DVC đọc các mã `md5` trong `dvc.lock` đó để lấy đúng tập `reviews_sample.csv`, `train.csv` và `model.joblib` từ MinIO về!

---

## PHẦN 2: CÁC FILE LIÊN QUAN TRONG REPO
- [`docker-compose.data.yml`](../docker-compose.data.yml): Dựng S3 server bằng `pgsty/silo:latest` (thay thế cho `minio/minio` đã bị gỡ khỏi Docker Hub) và `pgsty/mc:latest` tự động tạo bucket `visent-dvc`, `visent-mlflow`.
- [`.dvc/config`](../.dvc/config): Lưu cấu hình remote `s3://visent-dvc/storage` (không chứa mật khẩu; mật khẩu nằm trong `.dvc/config.local` đã được `.gitignore` bảo vệ).
- [`data/raw/reviews_sample.csv.dvc`](../data/raw/reviews_sample.csv.dvc): File con trỏ DVC cho tập dữ liệu gốc.
- [`params.yaml`](../params.yaml): Chứa toàn bộ siêu tham số của `prepare` và `train`.
- [`ml/src/data/prepare.py`](../ml/src/data/prepare.py), [`ml/src/models/train.py`](../ml/src/models/train.py), [`ml/src/models/evaluate.py`](../ml/src/models/evaluate.py): Mã nguồn của 3 stage.
- [`dvc.yaml`](../dvc.yaml) & [`dvc.lock`](../dvc.lock): Khai báo DAG và khoá phiên bản.
- [`metrics/eval_metrics.json`](../metrics/eval_metrics.json): Kết quả đánh giá trên tập test (`test_accuracy`, `test_macro_f1`).
- [`tests/test_module5.py`](../tests/test_module5.py): Kiểm thử tự động cho toàn bộ pipeline DVC.

---

## PHẦN 3: CÁC BƯỚC THỰC HÀNH CHUẨN

### Bước 1: Khởi chạy MinIO (Pigsty Silo) & Kiểm tra Bucket
```powershell
docker compose -f docker-compose.data.yml up -d
docker logs visent-minio-init
```
- Truy cập Web Console tại **http://localhost:9001** (`minioadmin` / `minioadmin123`).

### Bước 2: Chạy Pipeline DVC & Đẩy dữ liệu lên MinIO
```powershell
uv run dvc repro
uv run dvc metrics show
uv run dvc push
```

---

## PHẦN 4: KỊCH BẢN "PHÁ THỬ" & BÀI HỌC THỰC TẾ
1. **Xoá sạch dữ liệu trên ổ cứng rồi khôi phục bằng `dvc pull`:**
   ```powershell
   Remove-Item -Force data/raw/reviews_sample.csv, data/processed/train.csv
   uv run dvc pull
   ```
   → DVC đối chiếu mã `md5` trong `.dvc` / `dvc.lock` và khôi phục lại toàn bộ file.
2. **Thử nghiệm sửa tham số và so sánh bằng `dvc diff`:**
   - Sửa `c_value: 2.0` trong `params.yaml` rồi chạy:
     ```powershell
     uv run dvc repro
     uv run dvc params diff
     uv run dvc metrics diff
     ```
   → Quan sát `Stage 'prepare' didn't change, skipping` và bảng so sánh sự thay đổi của tham số/metrics.

---

## PHẦN 5: LỆNH CHỐT TAG
```powershell
uv run dvc push
git add .
git commit -m "feat(m5): add DVC pipeline (prepare, train, evaluate), MinIO remote and tests"
git tag m5-done
git push gitea develop --tags
```

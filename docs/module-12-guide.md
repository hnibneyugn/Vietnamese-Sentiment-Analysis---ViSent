# Hướng dẫn Thực hành Module 12 — Capstone (Bootstrap 1 Lệnh & Kiến trúc Tổng thể)

> **Mục tiêu Module 12 (Chặng cuối 13/13):**
> 1. Đóng gói quy trình dựng lại toàn bộ **ViSent MLOps** từ con số 0 bằng 1 lệnh duy nhất (`make bootstrap && make up && make verify` hoặc `python -m scripts.bootstrap ...`).
> 2. Đảm bảo script khởi tạo có tính **idempotent** (chạy lặp nhiều lần an toàn), tự tạo `.env` không BOM, tự tạo mạng `visent-net`/volumes và tự động đăng ký mô hình `@production` khởi đầu khi MLflow Registry mới trống.
> 3. Hoàn thiện tài liệu kiến trúc tổng thể ([architecture.md](file:///d:/test%20claude/New%20folder/mlops%20practice/docs/architecture.md)) và [README.md](file:///d:/test%20claude/New%20folder/mlops%20practice/README.md) để người khác (hoặc chính bạn sau vài tháng) đọc vào là dựng và vận hành được ngay.

---

## PHẦN 1: TÓM TẮT TỔNG QUAN 13 MODULE ("ĐỌC 2 PHÚT NHỚ HẾT HỆ THỐNG")

Nếu lâu ngày bạn quay lại dự án này, chỉ cần đọc **7 gạch đầu dòng** sau là nhớ trọn vẹn bức tranh End-to-End của **ViSent MLOps**:

1. **Code & Bảo mật CI/CD (M3, M4, M11):** Đẩy code lên **Gitea** (`:3000`) → webhook gọi **Jenkins** (`:8081`) → chạy `ruff` → quét tĩnh **Gitleaks / Hadolint / Trivy FS** → `pytest` (coverage >= 90%) → build image gắn tag Git SHA → quét **Trivy Image** (chặn lỗ hổng `CRITICAL`) → đẩy lên **Local Registry** (`:5000`) → deploy staging & smoke test.
2. **Quản lý dữ liệu phiên bản hóa (M5):** Không nhét dữ liệu nặng vào Git; **DVC** lưu metadata (`dvc.lock`, `.dvc`), còn dữ liệu thật nằm trên **MinIO S3** (`:9000` / console `:9001`). Quay về commit Git cũ + `dvc checkout` sẽ khôi phục đúng tập dữ liệu thời điểm đó.
3. **Huấn luyện GPU & Tối ưu ONNX (M1, M8):** Bắt đầu từ baseline **TF-IDF + Logistic Regression** để làm nhanh vòng lặp MLOps, sau đó nâng cấp lên **PhoBERT** chạy trên **Jenkins GPU Agent** (`fp16` + `batch_size=8` + `grad_accum=4` vừa 8GB VRAM) và xuất sang **ONNX Runtime** (chạy CPU nhanh gấp **2.73x** PyTorch CPU, sai số xác suất `0.0`).
4. **Theo dõi thực nghiệm & Model Registry (M6, M7):** Mọi lần train đều log tham số, metrics (`macro_f1`), mã băm DVC và artifact lên **MLflow** (`:5001`, metadata lưu **PostgreSQL**, file model lưu **MinIO**). Chỉ mô hình vượt qua **Quality Gate** mới được gắn nhãn **`@production`**.
5. **Serving tách rời vòng đời & Hot-Reload (M2, M7):** **React + Nginx** (`:8080`, non-root `USER 101`) chuyển tiếp yêu cầu tới **FastAPI** (`:8000`, non-root `appuser`). API nạp model trực tiếp từ MLflow `@production` — khi có model mới chỉ cần gọi `/model/reload`, **không phải rebuild Docker image**.
6. **Giám sát thời gian thực (M9):** **Prometheus** (`:9090`) cào `/metrics` mỗi `5s` theo dõi 4 tín hiệu vàng (ưu tiên phân vị **`p95/p99`** thay vì số trung bình), **Promtail → Loki** (`:3100`) thu gom JSON log gắn `X-Request-ID`, còn **Grafana** (`:3001`) vẽ dashboard 6 panel & cảnh báo tự động.
7. **Vòng lặp tự cải tiến, Backup & Bootstrap (M10, M11, M12):** Người dùng bấm **Đúng/Sai** trên React → ẩn danh PII (`[PHONE]`, `[EMAIL]`, `[URL]`) → **`drift.py`** đo PSI/OOV/JSD → vượt ngưỡng tự gọi Jenkins **`visent-retrain`** (đi qua đúng Quality Gate M7). Định kỳ sao lưu Postgres + MinIO kèm SHA-256 (`backup_restore.py`), và dựng lại cả hệ thống từ đầu bằng **`bootstrap.py`**.

### Chu trình Bootstrap sạch từ con số 0

```mermaid
flowchart LR
    Clean["clean --yes xoa container va volume"] -->|"Moi truong trong"| Boot["bootstrap tao env mang volume model"]
    Boot -->|"Khoi dong 4 stack"| Up["up ci data app monitoring"]
    Up -->|"MLflow trong thi tu seed"| Seed["Dang ky baseline production va reload"]
    Seed -->|"Kiem tra 10 cong va predict"| Verify["verify dat 11 tren 11 OK"]
```

---

## PHẦN 2: CÁC FILE ĐÃ XÂY DỰNG & HOÀN THIỆN TRONG MODULE 12

1. **[scripts/bootstrap.py](file:///d:/test%20claude/New%20folder/mlops%20practice/scripts/bootstrap.py)** (**97% cov**): CLI đa nền tảng gồm 5 lệnh `bootstrap`, `up`, `verify`, `down`, `clean --yes` (tự sinh `.env` không BOM, tạo `visent-net` & volume, tự động đăng ký `visent-sentiment@production` khi MLflow mới trống và kiểm tra 10 endpoint + live `POST /predict`).
2. **[Makefile](file:///d:/test%20claude/New%20folder/mlops%20practice/Makefile):** Bổ sung `make bootstrap`, `make up`, `make verify`, `make down`, `make clean`.
3. **[docs/architecture.md](file:///d:/test%20claude/New%20folder/mlops%20practice/docs/architecture.md):** Tài liệu kiến trúc hoàn chỉnh gồm sơ đồ Mermaid tổng thể, bản đồ 12 dịch vụ/cổng/volume, 5 luồng dữ liệu, 4 quyết định ADR, kịch bản thuyết trình 10 phút và hướng mở rộng (`k3d`, `Helm`, `ArgoCD`).
4. **[README.md](file:///d:/test%20claude/New%20folder/mlops%20practice/README.md):** Bản README tự chủ để người mới clone repo là dựng được ngay bằng cả `make` lẫn PowerShell.
5. **[tests/test_module12.py](file:///d:/test%20claude/New%20folder/mlops%20practice/tests/test_module12.py):** Kiểm thử toàn bộ nhánh `bootstrap.py` (bao gồm auto-seed MLflow `@production`), `Makefile`, `README.md` và độ an toàn cú pháp Mermaid.

---

## PHẦN 3: HƯỚNG DẪN DỰNG SẠCH TỪ CON SỐ 0

### Cách A — Dùng GNU Make (WSL2 / Ubuntu / Git Bash)
```bash
make clean && make bootstrap && make up && make verify
```

### Cách B — Dùng PowerShell trực tiếp (Windows)
```powershell
.\.venv\Scripts\python.exe -m scripts.bootstrap clean --yes
.\.venv\Scripts\python.exe -m scripts.bootstrap bootstrap
.\.venv\Scripts\python.exe -m scripts.bootstrap up
.\.venv\Scripts\python.exe -m scripts.bootstrap verify
```

> **Kết quả mong đợi:** Toàn bộ **11/11 dòng** (`visent-api /health`, `/ready`, `visent-web`, `visent-mlflow`, `visent-minio`, `visent-prometheus`, `visent-loki`, `visent-grafana`, `visent-gitea`, `visent-jenkins`, `visent-api /predict`) đều hiện **`[OK  ]`**.

---

## PHẦN 4: BÀI HỌC THỰC TẾ KHI DỰNG SẠCH TỪ ĐẦU

- **Lỗi bắt được ngay khi `clean` + `up`:** 9/10 dịch vụ lên xanh ngay, nhưng `visent-api /ready` và `/predict` trả **`HTTP 503`**. Nguyên nhân không phải container lỗi, mà do **cơ chế an toàn của Module 7**: khi `MLFLOW_TRACKING_URI` bật mà MLflow Registry mới tinh chưa có phiên bản **`@production`**, API chủ động từ chối phục vụ.
- **Khắc phục triệt để:** Bổ sung hàm idempotent **`seed_mlflow_production_model()`** trong [scripts/bootstrap.py](file:///d:/test%20claude/New%20folder/mlops%20practice/scripts/bootstrap.py) — khi `up`, nếu MLflow Registry chưa có `@production`, script tự huấn luyện baseline TF-IDF + LR, log run lên MLflow/MinIO, gán alias `@production` (`v1`), và gọi `POST /model/reload` để `visent-api` chuyển ngay sang **11/11 `[OK]`** (còn nếu đã có `@production` rồi thì tuyệt đối không ghi đè).

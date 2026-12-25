# Kiến trúc Tổng thể Hệ thống — ViSent MLOps (Capstone Module 12)

Tài liệu này mô tả đầy đủ kiến trúc End-to-End của **ViSent MLOps** sau 13 module thực hành (từ môi trường WSL2/GPU, CI/CD, DevSecOps, DVC, MLflow, Continuous Training PhoBERT/ONNX, Giám sát Observability, Drift & Auto-Retrain cho đến Sao lưu/Khôi phục và Dựng lại từ đầu bằng 1 lệnh).

---

## 1. Tổng quan & Triết lý Thiết kế

**ViSent** là hệ thống phân tích cảm xúc tiếng Việt 3 lớp (`positive`, `negative`, `neutral`) vận hành khép kín trên **một máy trạm cục bộ** (Windows WSL2 + Docker Desktop + GPU RTX 4060 8GB VRAM) với 4 nguyên tắc cốt lõi:

1. **Mọi thứ nằm trong Git (Infrastructure & Pipeline as Code):** Toàn bộ Dockerfile, Compose, cấu hình Prometheus/Loki/Grafana, luật Gitleaks/Hadolint và 3 Jenkinsfile đều được phiên bản hóa.
2. **Tách vòng đời Code khỏi vòng đời Model:** Code ứng dụng đi qua CI/CD đóng gói Docker image gắn tag Git SHA; Model đi qua DVC + MLflow Model Registry và được API nạp nóng (`/model/reload`) không cần rebuild image.
3. **Phòng thủ theo chiều sâu (Defense in Depth):** Chặn sớm tại mọi ranh giới — Pydantic ở biên API, Coverage >= 90% & Quality Gate trước promote, Gitleaks/Hadolint/Trivy trước khi push Registry, container non-root & volume `:ro`.
4. **Khả năng tái lập & tự phục hồi:** `make bootstrap && make up` dựng lại toàn hệ thống từ con số 0; `scripts/backup_restore.py` sao lưu Postgres + MinIO kèm SHA-256 và diễn tập khôi phục định kỳ.

---

## 2. Sơ đồ Kiến trúc Tổng thể

```mermaid
flowchart TB
    Dev["Developer"] -->|"git push"| Gitea["Gitea Server cong 3000"]
    Gitea -->|"webhook"| Jenkins["Jenkins Controller cong 8081"]
    Jenkins -->|"Quet tinh Gitleaks Hadolint Trivy"| Gate["Quality va Security Gates"]
    Gate -->|"Build va push tag Git SHA"| Reg["Docker Registry cong 5000"]
    Jenkins -->|"Dieu phoi nhan gpu"| GPU["Jenkins GPU Agent RTX 4060"]
    GPU -->|"dvc pull du lieu"| MinIO["MinIO S3 cong 9000"]
    GPU -->|"Log run va model ONNX"| MLflow["MLflow Server cong 5001"]
    MLflow -->|"Metadata"| PG["PostgreSQL cong 5432"]
    MLflow -->|"Artifact zip"| MinIO
    Reg -->|"Deploy staging"| Web["Nginx React UI cong 8080"]
    Web -->|"Proxy API predict va feedback"| API["FastAPI ONNX cong 8000"]
    MLflow -->|"Hot reload nhan production"| API
    API -->|"Scrape metrics"| Prom["Prometheus cong 9090"]
    API -->|"Ghi JSON log va feedback an danh"| Logs["Volume visent_logs"]
    Logs -->|"Ship api log"| Tail["Promtail Agent"]
    Tail -->|"Push log"| Loki["Loki cong 3100"]
    Prom -->|"PromQL va Alerts"| Graf["Grafana cong 3001"]
    Loki -->|"LogQL"| Graf
    Logs -->|"Doc feedback an danh ro"| GPU
    Drift["Job drift.py PSI OOV JSD"] -->|"Vuot nguong kich hoat retrain"| Jenkins
```

---

## 3. Bản đồ 12 Dịch vụ, Cổng mạng & Volume chia sẻ

Tất cả container giao tiếp nội bộ qua mạng Docker bridge **`visent-net`** bằng tên dịch vụ (Docker DNS).

| Container | File Compose | Cổng Host | DNS nội bộ | Volume chính | Vai trò |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `visent-gitea` | `docker-compose.ci.yml` | `3000`, `2222` | `gitea:3000` | `gitea_data` | Git Server nội bộ & Webhook |
| `visent-jenkins` | `docker-compose.ci.yml` | `8081`, `50000` | `visent-jenkins:8080` | `jenkins_home` | CI/CD Controller + Security Gates |
| `visent-registry` | `docker-compose.ci.yml` | `5000` | `localhost:5000` | `registry_data` | Docker Registry lưu image theo Git SHA |
| `visent-minio` | `docker-compose.data.yml` | `9000`, `9001` | `minio:9000` | `visent_minio_data` | S3 storage cho DVC & MLflow artifacts |
| `visent-postgres` | `docker-compose.data.yml` | `5432` | `postgres:5432` | `visent_postgres_data` | Backend DB lưu MLflow metadata |
| `visent-mlflow` | `docker-compose.data.yml` | `5001` | `mlflow:5000` | *(dùng Postgres + MinIO)* | Tracking Server & Model Registry |
| `visent-jenkins-gpu` | `docker-compose.gpu.yml` | *(outbound JNLP)* | — | `visent_hf_cache`, `visent_jenkins_gpu_work`, `visent_logs:ro` | Inbound Agent GPU huấn luyện PhoBERT |
| `visent-api` | `docker-compose.app.yml` | `8000` | `visent-api:8000` | `visent_models:ro`, `visent_logs` | FastAPI inference (ONNX/Sklearn) + `/metrics` |
| `visent-web` | `docker-compose.app.yml` | `8080` | `visent-web:8080` | *(static build)* | React UI + Nginx reverse proxy |
| `visent-prometheus` | `docker-compose.monitoring.yml` | `9090` | `prometheus:9090` | `visent_prometheus_data` | Thu thập metrics & đánh giá Alert Rules |
| `visent-loki` | `docker-compose.monitoring.yml` | `3100` | `loki:3100` | `visent_loki_data` | Kho lưu trữ JSON structured logs |
| `visent-promtail` | `docker-compose.monitoring.yml` | — | — | `visent_logs:ro` | Đọc `api.log` và đẩy sang Loki |
| `visent-grafana` | `docker-compose.monitoring.yml` | `3001` | `grafana:3000` | `visent_grafana_data` | Dashboard 6 panel + Explore (Loki/Prom) |

---

## 4. Năm Luồng Vận hành Cốt lõi (End-to-End Flows)

### Luồng 1 — CI/CD & DevSecOps Gates (`pipelines/Jenkinsfile`)
`git push gitea develop` → Webhook → **Checkout** → **Setup & Lint** (`ruff`) → **Security Scan (Static)** (`Gitleaks`, `Hadolint`, `Trivy FS`) → **Test & Coverage** (`pytest >= 90%`) → **Build Docker Images** (tag = Git SHA) → **Trivy Image Scan** (chặn `CRITICAL`) → **Push to Registry** (`registry-creds`) → **Deploy Staging** → **Smoke Test** (`/health`, `/predict`).

### Luồng 2 — Continuous Training & Model Registry (`pipelines/Jenkinsfile.train`)
Agent `gpu` → **DVC Pull** (`minio-creds`) → **Validate Data** → **DVC Repro & Fine-tune PhoBERT** (`fp16`, `batch=8`, `grad_accum=4`) + **Export ONNX** → **MLflow Log** → **Quality Gate & Promote** (`test_macro_f1 >= 0.65`, không tụt so với `@production`) → **Hot-Reload** (`POST /model/reload`) → **Verify Live API**.

### Luồng 3 — Suy luận & Giám sát Observability
User → `visent-web` (`:8080`) → Nginx proxy `/api/*` → `visent-api` (`:8000`) kèm `X-Request-ID`. Prometheus scrape `/metrics` mỗi `5s` đo **4 tín hiệu vàng** (*Traffic, Latency p95/p99, Errors, Saturation*) + metrics ML; Promtail đọc `visent_logs/api.log` đẩy vào Loki; Grafana hiển thị trực tiếp tại `:3001`.

### Luồng 4 — Feedback Loop, Drift & Auto-Retrain (`pipelines/Jenkinsfile.retrain`)
React UI nút **Đúng / Sai** → `POST /feedback` ẩn danh PII (`[PHONE]`, `[EMAIL]`, `[URL]`) → ghi `feedback.jsonl` trên `visent_logs` → `drift.py` tính **Length PSI** (Laplace smoothed), **OOV Ratio**, **Label JSD**, **Feedback Error Rate** → vượt ngưỡng `--threshold` gọi Jenkins API (`CookieJar` / API Token) → **7 stage** gộp feedback, kiểm định, retrain GPU, qua đúng **Quality Gate Module 7**, rồi xác minh API sống.

### Luồng 5 — Sao lưu & Khôi phục thảm họa (`scripts/backup_restore.py`)
`backup` chạy `pg_dump` (PostgreSQL) + `mc mirror` (MinIO) và sinh `manifest.json` kèm mã băm **SHA-256** → `verify` kiểm định checksum & số lượng file → `restore` diễn tập khôi phục trên DB/bucket sạch (`mlflow_restore_drill`, `drill-*`) trước khi áp dụng thật.

---

## 5. Quyết định Kiến trúc & Đánh đổi Kỹ thuật (ADR)

| Mã | Quyết định | Lý do & Số đo thực tế | Đánh đổi |
| :--- | :--- | :--- | :--- |
| **ADR-01** | Tách vòng đời Model khỏi Code | Hot-reload qua MLflow `@production` giúp nâng cấp/rollback model trong vài giây mà không rebuild Docker image | Cần cơ chế `/ready` (503) & smoke test khi alias chưa có bản hợp lệ |
| **ADR-02** | Train bằng PyTorch GPU, Serve bằng ONNX Runtime CPU | Trên RTX 4060: `bs=128` chiếm `7,038 MB` VRAM; khi serve `batch=1`, **ONNX CPU (`31.6–45.8 ms`) nhanh hơn `2.73x` PyTorch CPU (`124.86 ms`)** với `max_prob_diff=0.0`, tránh `488 ms` cold-start PCIe | Phải duy trì thêm bước xuất & kiểm chứng ONNX (`dynamo=False`) |
| **ADR-03** | Zero Hardcoded Secrets & Least Privilege | Gỡ toàn bộ mật khẩu trần sang `.env` / Jenkins Credentials; API/Web chạy non-root; mount `:ro` cho volume log/model | Phải tạo `.env` & Jenkins Credentials khi dựng mới (đã tự động hóa qua `bootstrap.py`) |
| **ADR-04** | Tối ưu MLflow Artifact Proxy | Đổi `--workers 1`, `GUNICORN_CMD_ARGS=--timeout 300` và streaming PUT + retry 3 lần trong `tracking.py` để đẩy `phobert_onnx.zip` (~500 MB) ổn định | Giảm đồng thời request upload artifact song song trên máy local |

---

## 6. Kịch bản Thuyết trình 10 phút ("Dạy lại cho người khác")

1. **Phút 0–2 (Bài toán & Kiến trúc):** Giới thiệu ViSent, vì sao bắt đầu từ TF-IDF rồi mới nâng lên PhoBERT, và chỉ qua sơ đồ tổng thể 12 dịch vụ trên `visent-net`.
2. **Phút 2–4 (CI/CD + DevSecOps):** Mở `Jenkinsfile`, trình bày cách Gitleaks, Hadolint và Trivy Image từng bắt sống khóa giả và 3 CVE `CRITICAL` thật trên `visent-web` trước khi cho deploy.
3. **Phút 4–6 (Data & Continuous Training):** Giải thích DVC + MinIO (`dvc.lock`), MLflow Registry `@production`, chiến lược fit PhoBERT vào 8GB VRAM (`fp16`, `grad_accum`) và benchmark ONNX CPU vs PyTorch.
4. **Phút 6–8 (Observability & Closed-Loop Retrain):** Demo Grafana/Prometheus/Loki (truy vết `X-Request-ID`, giải thích `p95` thay vì Average), demo nút Feedback ẩn danh PII trên React, `drift.py` và `Jenkinsfile.retrain`.
5. **Phút 8–10 (Hardening, Backup & Capstone):** Kể câu chuyện diễn tập Restore Drill phát hiện lỗi `UTF-8 BOM` + `DROP DATABASE` transaction, và demo `make bootstrap && make up && make verify`.

---

## 7. Hướng Mở rộng Production Quy mô lớn (Tùy chọn)

- **Kubernetes GitOps:** Chuyển Compose sang `k3d` + Helm chart + ArgoCD.
- **Chiến lược triển khai an toàn:** Canary / Blue-Green rollout dựa trên Prometheus `p95` và tỉ lệ lỗi `5xx`.
- **Thực nghiệm trực tuyến:** A/B Testing giữa `baseline` và `phobert-onnx` qua header routing.
- **Tự động hóa máy chủ:** Dùng Ansible playbook để cài đặt Docker, NVIDIA Toolkit và cron backup tự động.

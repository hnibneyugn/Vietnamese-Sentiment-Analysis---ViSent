# ViSent — End-to-End MLOps + Jenkins Local Practice

Dự án thực hành **End-to-End MLOps** cho bài toán phân tích cảm xúc tiếng Việt (**Vietnamese Sentiment Analysis — ViSent**), hoàn thiện qua **13 module** (M0–M12): từ môi trường WSL2/GPU, FastAPI, Docker, Jenkins CI/CD, DevSecOps (Gitleaks/Hadolint/Trivy), DVC + MinIO, MLflow Registry, Continuous Training PhoBERT/ONNX, Giám sát Prometheus/Grafana/Loki, Drift Detection & Auto-Retrain, Backup/Restore cho đến dựng lại toàn hệ thống từ đầu bằng 1 lệnh.

---

## Kiến trúc tổng thể

```mermaid
flowchart LR
    Dev["Developer"] -->|"git push"| Gitea["Gitea Server"]
    Gitea -->|"webhook"| Jenkins["Jenkins CI CD va CT"]
    Jenkins -->|"Gitleaks Hadolint Trivy"| Gate["Security Gates"]
    Jenkins -->|"pull va push data"| MinIO["MinIO DVC va Artifacts"]
    Jenkins -->|"log runs va register"| MLflow["MLflow Tracking va Registry"]
    Gate -->|"push image tag SHA"| Registry["Local Docker Registry"]
    Registry -->|"deploy non-root"| API["FastAPI ONNX va Sklearn"]
    Web["React Web UI"] -->|"POST predict va feedback"| API
    API -->|"metrics"| Prom["Prometheus va Grafana"]
    API -->|"logs an danh"| Loki["Loki va Promtail"]
    Drift["Job drift.py PSI OOV JSD"] -->|"trigger retrain"| Jenkins
```

Xem chi tiết kiến trúc, các quyết định ADR, 5 luồng dữ liệu và kịch bản thuyết trình 10 phút tại: **[docs/architecture.md](docs/architecture.md)**.

---

## Yêu cầu hệ thống

- **Hệ điều hành:** Windows 10/11 + WSL2 Ubuntu (hoặc Linux / macOS)
- **Container:** Docker Desktop (WSL2 backend) + NVIDIA Container Toolkit (nếu chạy GPU Agent)
- **Công cụ cục bộ:** Python 3.12+ (khuyến nghị `uv`), Git, Node 20+ (nếu phát triển frontend)

---

## Dựng lại toàn hệ thống từ con số 0 (1 lệnh)

### Cách A — Dùng GNU Make (WSL2 / Ubuntu / Git Bash)
```bash
make bootstrap && make up && make verify
```

### Cách B — Dùng PowerShell trực tiếp (Windows)
```powershell
# 1. Kiểm tra môi trường máy
.\.venv\Scripts\python.exe scripts\doctor.py

# 2. Khởi tạo .env (tự sinh mật khẩu ngẫu nhiên không BOM), mạng visent-net, volume & model baseline
.\.venv\Scripts\python.exe -m scripts.bootstrap bootstrap

# 3. Khởi động lần lượt CI -> Data (MinIO/Postgres/MLflow) -> App (API/Web) -> Monitoring
.\.venv\Scripts\python.exe -m scripts.bootstrap up

# 4. Kiểm tra sức khỏe toàn bộ 10 dịch vụ + 1 lượt suy luận mẫu /predict
.\.venv\Scripts\python.exe -m scripts.bootstrap verify
```

> **Lưu ý khi dùng GPU Agent:** Sau khi cấu hình node nhãn `gpu` trên Jenkins và điền `JENKINS_AGENT_SECRET` thật trong `.env`, chạy thêm cờ `--with-gpu`:
> ```powershell
> .\.venv\Scripts\python.exe -m scripts.bootstrap up --with-gpu
> ```

---

## Bản đồ truy cập dịch vụ

| Dịch vụ | URL cục bộ | Ghi chú đăng nhập |
| :--- | :--- | :--- |
| **ViSent Web UI (React + Nginx)** | `http://localhost:8080` | Giao diện dự đoán & nút Feedback ẩn danh |
| **ViSent API (FastAPI + Swagger)** | `http://localhost:8000/docs` | Endpoints `/predict`, `/health`, `/ready`, `/metrics`, `/feedback` |
| **Jenkins (CI/CD/CT)** | `http://localhost:8081` | Tạo credentials `registry-creds` & `minio-creds` |
| **Gitea (Git Server)** | `http://localhost:3000` | Repo nguồn + Webhook về Jenkins |
| **Local Docker Registry** | `http://localhost:5000/v2/_catalog` | Lưu image gắn tag Git SHA |
| **MLflow Tracking & Registry** | `http://localhost:5001` | Lưu runs, metrics & alias `@production` |
| **MinIO S3 Console** | `http://localhost:9001` | Dùng `MINIO_ROOT_USER` / `MINIO_ROOT_PASSWORD` trong `.env` |
| **Prometheus & Alert Rules** | `http://localhost:9090/alerts` | Scrape `/metrics` mỗi `5s` |
| **Grafana Dashboard** | `http://localhost:3001` | Dùng `GF_SECURITY_ADMIN_USER` / `GF_SECURITY_ADMIN_PASSWORD` trong `.env` |
| **Loki (Logs API)** | `http://localhost:3100/ready` | Truy vấn qua Grafana Explore (datasource `Loki`) |

---

## Danh sách lệnh vận hành chuẩn

| Lệnh (`make` / Python CLI) | Chức năng |
| :--- | :--- |
| `make doctor` / `scripts/doctor.py` | Kiểm tra Docker, GPU, Python, Git, Node |
| `make bootstrap` / `scripts.bootstrap bootstrap` | Tạo `.env` không BOM, mạng `visent-net`, volume & nạp model baseline |
| `make up` / `scripts.bootstrap up` | Khởi động toàn bộ 4 stack theo đúng thứ tự phụ thuộc |
| `make verify` / `scripts.bootstrap verify` | Kiểm tra 10 endpoint + chạy smoke test `POST /predict` |
| `make down` / `scripts.bootstrap down` | Dừng container, **giữ nguyên** toàn bộ volume dữ liệu |
| `make clean` / `scripts.bootstrap clean --yes` | **Xóa sạch** container, volume & mạng để dựng lại từ đầu |
| `make lint` | Kiểm tra `ruff check` & `ruff format --check` |
| `make test` | Chạy `pytest` kèm đo branch coverage >= 90% |
| `make security-scan` / `scripts.security_scan` | Chạy Hadolint, Gitleaks & Trivy FS cục bộ |
| `make backup` / `scripts.backup_restore backup` | Sao lưu PostgreSQL + MinIO kèm SHA-256 manifest |
| `make restore-drill` / `scripts.backup_restore restore` | Diễn tập khôi phục trên DB/bucket sạch |

---

## Cấu trúc thư mục

```text
visent/
├── Makefile                    # Các lệnh chuẩn hoá (bootstrap, up, verify, test, security-scan, backup...)
├── .env.example                # Mẫu biến môi trường (KHÔNG commit .env thật)
├── .hadolint.yaml              # Cấu hình kiểm tra Dockerfile
├── .gitleaks.toml              # Cấu hình quét rò rỉ secret
├── docker-compose.ci.yml       # Gitea, Jenkins Controller, Docker Registry
├── docker-compose.data.yml     # MinIO S3, PostgreSQL, MLflow Server
├── docker-compose.gpu.yml      # Jenkins GPU Inbound Agent (PhoBERT + ONNX)
├── docker-compose.app.yml      # FastAPI API & React/Nginx Web UI
├── docker-compose.monitoring.yml # Prometheus, Loki, Promtail, Grafana
├── backend/api/                # FastAPI (/predict, /ready, /metrics, /feedback, /model/reload)
├── frontend/                   # React + TypeScript UI & Nginx Reverse Proxy
├── ml/src/                     # Tiền xử lý, TF-IDF, PhoBERT, ONNX export, MLflow tracking & Drift
├── monitoring/                 # Prometheus, Alert Rules, Loki, Promtail, Grafana provisioning & k6
├── pipelines/                  # Jenkinsfile (CI/CD/Sec), Jenkinsfile.train (CT), Jenkinsfile.retrain
├── scripts/
│   ├── doctor.py               # Kiểm tra môi trường
│   ├── bootstrap.py            # Khởi tạo, bật/tắt, verify và clean hệ thống (Module 12)
│   ├── security_scan.py        # Quét Hadolint, Gitleaks, Trivy FS/Image (Module 11)
│   ├── backup_restore.py       # Sao lưu, verify SHA-256 & restore drill (Module 11)
│   ├── promote_model.py        # Quality Gate & Promote alias MLflow (Module 7)
│   ├── run_experiments.py      # Grid search thực nghiệm MLflow (Module 6)
│   └── rollback.sh             # Rollback nhanh Docker image theo Git SHA (Module 4)
├── tests/                      # Unit & config tests (pytest, branch coverage >= 90%)
└── docs/                       # Toàn bộ tài liệu kiến trúc, runbook, roadmap, journal & 13 guides
```

---

## Tài liệu chi tiết theo từng Module

- Kiến trúc tổng thể: [docs/architecture.md](docs/architecture.md)
- Cẩm nang xử lý sự cố (Runbook): [docs/runbook.md](docs/runbook.md)
- Lộ trình 13 module: [docs/roadmap.md](docs/roadmap.md)
- Nhật ký học tập: [docs/journal.md](docs/journal.md)
- Hướng dẫn từng module:
  - [Module 0 – Môi trường (`m0-done`)](docs/module-00-guide.md)
  - [Module 1 – App ML tối thiểu (`m1-done`)](docs/module-01-guide.md)
  - [Module 2 – Container hoá (`m2-done`)](docs/module-02-guide.md)
  - [Module 3 – CI đầu tiên với Jenkins (`m3-done`)](docs/module-03-guide.md)
  - [Module 4 – CD: Registry, Gitea, Webhook (`m4-done`)](docs/module-04-guide.md)
  - [Module 5 – Version dữ liệu với DVC & MinIO (`m5-done`)](docs/module-05-guide.md)
  - [Module 6 – Theo dõi thí nghiệm với MLflow (`m6-done`)](docs/module-06-guide.md)
  - [Module 7 – Continuous Training & Model Registry (`m7-done`)](docs/module-07-guide.md)
  - [Module 8 – Nâng cấp lên PhoBERT + ONNX + GPU (`m8-done`)](docs/module-08-guide.md)
  - [Module 9 – Giám sát với Prometheus, Grafana, Loki & k6 (`m9-done`)](docs/module-09-guide.md)
  - [Module 10 – Drift & Retrain tự động (`m10-done`)](docs/module-10-guide.md)
  - [Module 11 – Hardening: DevSecOps, Secret, Backup/Restore & Runbook (`m11-done`)](docs/module-11-guide.md)
  - [Module 12 – Capstone: Bootstrap 1 lệnh & Kiến trúc tổng thể (`m12-done`)](docs/module-12-guide.md)

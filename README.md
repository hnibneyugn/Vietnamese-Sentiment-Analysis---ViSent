# ViSent — MLOps + Jenkins Local Practice

Dự án thực hành **End-to-End MLOps** cho bài toán phân tích cảm xúc tiếng Việt (**Vietnamese Sentiment Analysis - ViSent**), được thiết kế theo phương pháp **"Vừa học vừa làm"** qua 13 module tăng dần từ cơ bản đến hoàn chỉnh.

---

## Kiến trúc tổng thể (Sau 13 Module)

```mermaid
flowchart LR
    Dev["Developer"] -->|"git push"| Gitea["Gitea (Git Server)"]
    Gitea -->|"webhook"| Jenkins["Jenkins CI/CD + CT"]
    Jenkins -->|"pull & push data"| MinIO["MinIO (DVC & Artifacts)"]
    Jenkins -->|"log runs & register"| MLflow["MLflow (Tracking & Registry)"]
    Jenkins -->|"push image"| Registry["Local Docker Registry"]
    Jenkins -->|"deploy"| API["FastAPI Inference (ONNX/Sklearn)"]
    Web["React Web UI"] -->|"POST predict & feedback"| API
    API -->|"metrics"| Prom["Prometheus + Grafana"]
    API -->|"logs"| Loki["Loki + Promtail"]
    Evidently["Evidently Drift Job"] -->|"trigger retrain"| Jenkins
```

---

## Cấu trúc thư mục

```text
visent/
├── Makefile                    # Các lệnh chuẩn hoá (doctor, test, lint, train, up, down...)
├── scripts/
│   ├── doctor.py               # Kiểm tra môi trường (Docker, GPU, Python, Node, Git, WSL2)
│   └── wslconfig.example       # Mẫu cấu hình giới hạn RAM cho WSL2 (.wslconfig)
├── docs/
│   ├── roadmap.md              # Lộ trình chi tiết 13 module & bảng theo dõi tiến độ
│   ├── journal.md              # Nhật ký học tập, ghi chú lỗi & bài học sau mỗi module
│   ├── module-00-guide.md      # Hướng dẫn thực hành Module 0 (Môi trường, WSL2, GPU)
│   ├── module-01-guide.md      # Hướng dẫn thực hành Module 1 (FastAPI, TF-IDF, Pytest)
│   ├── module-02-guide.md      # Hướng dẫn thực hành Module 2 (Docker multi-stage, React, Nginx)
│   ├── module-03-guide.md      # Hướng dẫn thực hành Module 3 (Jenkins CI, Ruff, Coverage Gate)
│   ├── module-04-guide.md      # Hướng dẫn thực hành Module 4 (CD: Gitea, Registry, Webhook, Rollback)
│   ├── module-05-guide.md      # Hướng dẫn thực hành Module 5 (DVC Pipeline, MinIO S3)
│   ├── module-06-guide.md      # Hướng dẫn thực hành Module 6 (MLflow Tracking, Postgres, Artifacts)
│   ├── module-07-guide.md      # Hướng dẫn thực hành Module 7 (Continuous Training & Model Registry)
│   ├── module-08-guide.md      # Hướng dẫn thực hành Module 8 (PhoBERT GPU, ONNX Runtime & Benchmark)
│   ├── module-09-guide.md      # Hướng dẫn thực hành Module 9 (Prometheus, Grafana, Loki, k6 & Alerting)
│   ├── module-10-guide.md      # Hướng dẫn thực hành Module 10 (Feedback PII, Drift Detection & Auto-Retrain)
│   ├── module-11-guide.md      # Hướng dẫn thực hành Module 11 (Hardening: Gitleaks, Hadolint, Trivy, Backup/Restore)
│   ├── architecture.md         # Tài liệu kiến trúc hệ thống (cập nhật dần)
│   └── runbook.md              # Cẩm nang xử lý sự cố (Module 11)
├── data/
│   ├── raw/                    # Dữ liệu gốc (theo dõi qua DVC từ Module 5)
│   └── processed/              # Dữ liệu đã tiền xử lý
├── ml/
│   └── src/
│       └── models/             # Code huấn luyện (TF-IDF + LR ở M1, PhoBERT ở M8)
├── backend/
│   └── api/                    # FastAPI serving (`/predict`, `/health`, `/metrics`)
├── frontend/                   # React + TypeScript UI & Nginx Gateway (từ Module 2)
├── tests/                      # Unit tests & API integration tests (pytest)
└── pipelines/                  # Jenkinsfile cho CI/CD, Training & Retraining
```

---

## Bắt đầu nhanh (Quick Start)

### 1. Kiểm tra sức khoẻ môi trường (Module 0)
Chạy bằng `uv` (vì Python trên máy bạn được quản lý qua `uv`) hoặc `make` (nếu trong WSL2/Git Bash):

```powershell
# Trên PowerShell (Windows)
uv run python scripts/doctor.py

# Hoặc nếu có GNU Make (WSL2 / Git Bash)
make doctor
```

### 2. Xem hướng dẫn thực hành theo từng Module
- Đọc lộ trình tổng thể: [docs/roadmap.md](docs/roadmap.md)
- Ghi chép quá trình học: [docs/journal.md](docs/journal.md)
- Hướng dẫn chi tiết các module đã hoàn thành:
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

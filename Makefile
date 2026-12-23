# Makefile cho dự án ViSent MLOps
# Hỗ trợ chạy trên WSL2 Ubuntu, Linux, hoặc Git Bash trên Windows

PYTHON ?= python3

.PHONY: help doctor setup lint test train run-api security-scan backup restore-drill clean

help:
	@echo "================================================================="
	@echo "  ViSent MLOps - Danh sách lệnh hỗ trợ"
	@echo "================================================================="
	@echo "  make doctor    : Kiểm tra môi trường (Docker, GPU, Python, Git, Node)"
	@echo "  make setup     : Tạo môi trường ảo và cài đặt thư viện (Module 1)"
	@echo "  make train     : Huấn luyện model baseline TF-IDF + LR (Module 1)"
	@echo "  make run-api   : Chạy FastAPI server tại cổng 8000 (Module 1)"
	@echo "  make test      : Chạy pytest kèm kiểm tra coverage (Module 1+)"
	@echo "  make lint          : Kiểm tra code style với ruff (Module 3+)"
	@echo "  make security-scan : Quét bảo mật Hadolint, Gitleaks, Trivy FS (Module 11)"
	@echo "  make backup        : Sao lưu PostgreSQL + MinIO kèm SHA-256 (Module 11)"
	@echo "  make restore-drill : Diễn tập khôi phục trên DB/bucket sạch (Module 11)"
	@echo "================================================================="

doctor:
	@echo "[ViSent] Đang kiểm tra môi trường hệ thống..."
	@uv run python scripts/doctor.py || python3 scripts/doctor.py 2>/dev/null || py scripts/doctor.py || python scripts/doctor.py

setup:
	uv venv .venv || $(PYTHON) -m venv .venv
	uv pip install -r requirements.txt

train:
	uv run dvc repro || uv run python -m ml.src.models.train

run-api:
	uv run uvicorn backend.api.main:app --reload --host 0.0.0.0 --port 8000

test:
	uv run pytest -p no:anyio -v --cov=backend --cov=ml --cov=scripts --cov-branch --cov-report=term-missing

lint:
	uv run ruff check .
	uv run ruff format --check .

security-scan:
	uv run python -m scripts.security_scan --mode all

backup:
	uv run python -m scripts.backup_restore backup

restore-drill:
	uv run python -m scripts.backup_restore restore --backup-dir backups/latest --target-db mlflow_restore_drill --bucket-prefix drill- --create-db

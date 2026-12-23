# Hướng dẫn Thực hành Module 11 — Hardening (DevSecOps, Secret, Backup/Restore & Runbook)

> **Mục tiêu Module 11:**
> 1. Nắm vững **Supply Chain Security** và tích hợp 3 lớp quét DevSecOps (**Gitleaks**, **Hadolint**, **Trivy FS & Image**) trực tiếp vào [pipelines/Jenkinsfile](file:///d:/test%20claude/New%20folder/mlops%20practice/pipelines/Jenkinsfile).
> 2. Loại bỏ toàn bộ mật khẩu hardcode khỏi Docker Compose & Jenkinsfiles — chuyển sang `.env` (gitignored), `.env.example` và **Jenkins Credentials** (`minio-creds`, `registry-creds`).
> 3. Áp dụng nguyên tắc **Đặc quyền tối thiểu (Least Privilege)** trên container (`appuser`, `USER 101` non-root, volume `:ro`).
> 4. Xây dựng quy trình **Backup + Verify SHA-256 + Diễn tập Restore Drill** cho PostgreSQL & MinIO ([backup_restore.py](file:///d:/test%20claude/New%20folder/mlops%20practice/scripts/backup_restore.py)) và hoàn thiện cẩm nang sự cố ([runbook.md](file:///d:/test%20claude/New%20folder/mlops%20practice/docs/runbook.md)).

---

## PHẦN 1: LÝ THUYẾT CHI TIẾT (CORE CONCEPTS)

### 1. Supply Chain Security & Ba lớp quét DevSecOps

Code chạy đúng chức năng vẫn có thể gây rủi ro nghiêm trọng nếu lộ khóa bí mật trong Git, viết Dockerfile thiếu an toàn hoặc đóng gói thư viện chứa lỗ hổng CVE. ViSent đặt 3 chốt chặn tự động trước khi đẩy image lên Registry:

| Công cụ | Vị trí chặn trong CI | Mục tiêu phát hiện | Hành động khi lỗi |
| :--- | :--- | :--- | :--- |
| **Gitleaks** | `Security Scan (Static)` | Secret/API token/mật khẩu lọt vào mã nguồn | Chặn build (`exit 1`), buộc xoay (*rotate*) khóa đã lộ |
| **Hadolint** | `Security Scan (Static)` | Lỗi bảo mật & best-practice trong `Dockerfile` | Chặn build ở ngưỡng `failure-threshold: error` |
| **Trivy FS** | `Security Scan (Static)` | Lỗ hổng `CRITICAL` trong dependency/manifest | Chặn build (`exit 1`), bỏ qua thư mục nặng (`models/`, `.venv/`) |
| **Trivy Image** | `Trivy Image Scan` | Lỗ hổng `CRITICAL` đã có bản vá trong OS/base image | Chặn không cho `Push to Registry` và `Deploy Staging` |

---

### 2. Quản lý Secret & Nguyên tắc Đặc quyền tối thiểu (Least Privilege)

- **Zero Hardcoded Secrets:** Không ghi mật khẩu trần (`minioadmin123`, `mlflow_pass`, `admin123`) vào file cấu hình được commit.
  - Cục bộ dùng file `.env` (đã có trong [.gitignore](file:///d:/test%20claude/New%20folder/mlops%20practice/.gitignore)) và chỉ commit [.env.example](file:///d:/test%20claude/New%20folder/mlops%20practice/.env.example) chứa giá trị mẫu `change_me_*`.
  - Trên Jenkins dùng **Jenkins Credentials** qua khối `withCredentials(...)` (`registry-creds` cho Registry, `minio-creds` cho MinIO S3).
- **Least Privilege (Đặc quyền tối thiểu):**
  - `visent-api` chạy user non-root `appuser` (UID `10001`).
  - `visent-web` chạy `nginxinc/nginx-unprivileged` với `USER 101` (chỉ nâng `USER root` tạm để chạy `apk upgrade --no-cache` vá CVE rồi hạ quyền ngay).
  - Các container chỉ cần đọc dữ liệu (`promtail`, `jenkins-gpu-agent`) đều gắn volume ở chế độ read-only (`:ro`).

---

### 3. Kiến trúc DevSecOps & Backup/Restore trong ViSent

```mermaid
flowchart LR
    Dev["Developer git push"] -->|"Day ma nguon"| Gitea["Gitea Server"]
    Gitea -->|"Kich hoat CI"| Static["Security Scan Static"]
    Static -->|"Gitleaks Hadolint Trivy FS"| Build["Build Docker Images"]
    Build -->|"Quet CVE CRITICAL"| ImgScan["Trivy Image Scan"]
    ImgScan -->|"An toan moi push"| Reg["Local Docker Registry"]
    Reg -->|"Deploy staging"| App["API va Web non-root"]
    Data["Postgres va MinIO"] -->|"pg_dump va mc mirror"| Bak["Thu muc backups kem SHA-256"]
    Bak -->|"Verify va Restore Drill"| Drill["DB va Bucket dien tap sach"]
```

---

### 4. Chiến lược Backup (3-2-1, RPO/RTO) & Nghịch lý "Schrödinger's Backup"

- **RPO (Recovery Point Objective):** Khoảng dữ liệu tối đa chấp nhận mất khi gặp sự cố.
- **RTO (Recovery Time Objective):** Thời gian tối đa để khôi phục hệ thống hoạt động trở lại.
- **Quy tắc 3-2-1:** 3 bản sao, trên 2 phương tiện lưu trữ khác nhau, tối thiểu 1 bản nằm ngoài máy chính.
- **Backup chưa từng khôi phục thử có đáng tin không?**
  - **KHÔNG!** Chưa diễn tập khôi phục thì không thể đảm bảo hệ thống chạy lại bình thường khi sự cố xảy ra (*Schrödinger's Backup*). Ngay trong buổi diễn tập thực tế của Module 11, chúng ta đã phát hiện **2 lỗi ẩn** mà nếu không restore thử sẽ không bao giờ biết: (1) PowerShell 5.1 thêm ký tự ẩn `UTF-8 BOM` vào `.env`, và (2) `psql` bọc `DROP DATABASE` + `CREATE DATABASE` chung 1 cờ `-c` vào transaction block gây lỗi.

---

## PHẦN 2: CÁC FILE ĐÃ XÂY DỰNG & CẬP NHẬT TRONG MODULE 11

1. **Cấu hình secret & scanner:** [.env.example](file:///d:/test%20claude/New%20folder/mlops%20practice/.env.example), [.gitignore](file:///d:/test%20claude/New%20folder/mlops%20practice/.gitignore) (thêm `backups/`), [.hadolint.yaml](file:///d:/test%20claude/New%20folder/mlops%20practice/.hadolint.yaml), [.gitleaks.toml](file:///d:/test%20claude/New%20folder/mlops%20practice/.gitleaks.toml).
2. **Gỡ bỏ hardcode secret:** [docker-compose.data.yml](file:///d:/test%20claude/New%20folder/mlops%20practice/docker-compose.data.yml), [docker-compose.monitoring.yml](file:///d:/test%20claude/New%20folder/mlops%20practice/docker-compose.monitoring.yml), [Jenkinsfile.train](file:///d:/test%20claude/New%20folder/mlops%20practice/pipelines/Jenkinsfile.train), [Jenkinsfile.retrain](file:///d:/test%20claude/New%20folder/mlops%20practice/pipelines/Jenkinsfile.retrain).
3. **Vá bảo mật & Security Gates:** [Dockerfile.web](file:///d:/test%20claude/New%20folder/mlops%20practice/Dockerfile.web) (`apk upgrade --no-cache` + `USER 101`), [pipelines/Jenkinsfile](file:///d:/test%20claude/New%20folder/mlops%20practice/pipelines/Jenkinsfile) (`Security Scan (Static)` & `Trivy Image Scan`).
4. **CLI bảo mật & sao lưu:** [scripts/security_scan.py](file:///d:/test%20claude/New%20folder/mlops%20practice/scripts/security_scan.py) (98% cov), [scripts/backup_restore.py](file:///d:/test%20claude/New%20folder/mlops%20practice/scripts/backup_restore.py) (98% cov).
5. **Makefile, Runbook & Test:** [Makefile](file:///d:/test%20claude/New%20folder/mlops%20practice/Makefile), [docs/runbook.md](file:///d:/test%20claude/New%20folder/mlops%20practice/docs/runbook.md), [tests/test_module11.py](file:///d:/test%20claude/New%20folder/mlops%20practice/tests/test_module11.py).

---

## PHẦN 3: HƯỚNG DẪN THỰC HÀNH TỪNG BƯỚC

### Bước 1: Tạo `.env` không BOM & Jenkins Credential `minio-creds`
- Sao chép `.env.example` thành `.env`, điền mật khẩu khớp volume hiện có (`MINIO_ROOT_USER`, `MINIO_ROOT_PASSWORD`, `POSTGRES_PASSWORD`, `GF_SECURITY_ADMIN_PASSWORD`) và đảm bảo file lưu ở định dạng **UTF-8 không BOM**.
- Tạo credential `minio-creds` (`Username with password`) tại `http://localhost:8081/manage/credentials/`.

### Bước 2: Chạy bộ quét bảo mật cục bộ
```powershell
.\.venv\Scripts\python.exe -m scripts.security_scan --mode hadolint
.\.venv\Scripts\python.exe -m scripts.security_scan --mode gitleaks
.\.venv\Scripts\python.exe -m scripts.security_scan --mode trivy-fs
```

### Bước 3: Sao lưu, kiểm định SHA-256 và diễn tập khôi phục
```powershell
.\.venv\Scripts\python.exe -m scripts.backup_restore backup --out-dir backups\m11_drill
.\.venv\Scripts\python.exe -m scripts.backup_restore verify --backup-dir backups\m11_drill
.\.venv\Scripts\python.exe -m scripts.backup_restore restore `
  --backup-dir backups\m11_drill `
  --target-db mlflow_restore_drill `
  --bucket-prefix drill- `
  --create-db
```
- **Kết quả thực tế đã xác nhận:** Khôi phục thành công **71 bảng PostgreSQL** (`mlflow_restore_drill`) và 2 bucket MinIO (`drill-visent-dvc`, `drill-visent-mlflow`) khớp SHA-256 `ae1cf8dcdf05...`.

---

## PHẦN 4: KỊCH BẢN "PHÁ THỬ" & BÀI HỌC THỰC TẾ

### 1. Phá thử Gitleaks (Phát hiện secret giả)
- Tạo file tạm `_fake_secret_test.py` chứa khóa giả đúng định dạng AWS `AKIA...` (không chứa chữ `EXAMPLE`, vì Gitleaks v8 mặc định bỏ qua khóa tài liệu `AKIAIOSFODNN7EXAMPLE`) và chạy `scripts.security_scan --mode gitleaks`.
- **Kết quả:** **`[FAIL] gitleaks`**, `leaks found: 1`, `Exit code: 1` (đã xóa file tạm ngay sau khi kiểm tra).

### 2. Trivy Image Scan bắt sống 3 CVE `CRITICAL` thật trên `visent-web`
- Pipeline CI trên `http://localhost:8081/job/visent-cd/job/develop/` chặn đứng `Push to Registry` và `Deploy Staging` vì phát hiện 3 lỗ hổng `CRITICAL` trong base image Alpine 3.21.3:
  - `brotli-libs`: **`CVE-2026-111497`** (`1.1.0-r2` → `1.1.1-r0`).
  - `libcrypto3` & `libssl3`: **`CVE-2026-31789`** (`3.3.3-r0` → `3.3.7-r0`).
- **Khắc phục:** Bổ sung `USER root` → `RUN apk upgrade --no-cache` → `USER 101` trong [Dockerfile.web](file:///d:/test%20claude/New%20folder/mlops%20practice/Dockerfile.web).

### 3. Ba lỗi thực chiến gặp phải & cách xử lý
1. **`trivy fs` bị treo/chậm trên Windows bind-mount:** Do bật `--scanners vuln,secret` quét cả `models/` (~1.5 GB), `.venv/`, `node_modules/`. Đã chuyển sang `--scanners vuln` kèm `--skip-dirs` (secret đã có Gitleaks lo) và in tối đa 25 dòng cuối khi `FAIL`.
2. **PowerShell 5.1 chèn `UTF-8 BOM` vào `.env`:** `Set-Content -Encoding UTF8` thêm `\ufeff` đầu dòng 1 làm `MINIO_ROOT_USER` không khớp. Đã chuyển `load_env_file` sang `utf-8-sig` kèm regression test.
3. **`DROP DATABASE cannot run inside a transaction block`:** `psql` bọc 2 lệnh nằm chung 1 cờ `-c` vào transaction. Đã tách thành 2 cờ `-c` riêng biệt trong `restore_backup` kèm unit test kiểm chứng.

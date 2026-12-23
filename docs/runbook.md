# Cẩm nang Xử lý Sự cố (Incident Runbook) — ViSent MLOps

> Tài liệu chuẩn hóa quy trình phát hiện, chẩn đoán và khôi phục nhanh cho toàn bộ hệ thống **ViSent MLOps** (FastAPI, React/Nginx, Jenkins CI/CD/CT, MLflow, PostgreSQL, MinIO, Prometheus/Loki/Grafana).

---

## 1. Kiểm tra sức khỏe nhanh (Quick Triage)

```powershell
# 1. Kiểm tra tổng thể môi trường Docker, GPU, Python
.\.venv\Scripts\python.exe scripts\doctor.py

# 2. Kiểm tra trạng thái sống & nạp model của API
curl.exe -i http://localhost:8000/health
curl.exe -i http://localhost:8000/ready
curl.exe http://localhost:8000/metrics | Select-String "visent_"

# 3. Kiểm tra danh sách container đang chạy
docker ps --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}"
```

| Dịch vụ | Địa chỉ cục bộ | Nguồn log / kiểm tra |
| :--- | :--- | :--- |
| Web UI (Nginx) | `http://localhost:8080` | `docker logs --tail 50 visent-web` |
| API Inference | `http://localhost:8000` | `docker logs --tail 50 visent-api` |
| Jenkins CI/CD/CT | `http://localhost:8081` | `docker logs --tail 50 visent-jenkins` |
| MLflow Registry | `http://localhost:5001` | `docker logs --tail 50 visent-mlflow` |
| MinIO Console | `http://localhost:9001` | `docker logs --tail 50 visent-minio` |
| Prometheus / Alerts | `http://localhost:9090/alerts` | `docker logs --tail 50 visent-prometheus` |
| Grafana / Loki | `http://localhost:3001` | Chọn datasource **Loki** trong Explore |

---

## 2. Sáu kịch bản sự cố thường gặp

### Sự cố 1: API lỗi `5xx` hoặc độ trễ `p95` tăng cao (`VisentHighErrorRate`, `VisentHighLatencyP95`)
- **Triệu chứng:** Cảnh báo đỏ trên `http://localhost:9090/alerts`, người dùng phản ánh chậm hoặc timeout.
- **Chẩn đoán:**
  1. Mở Grafana Explore -> datasource **Loki**, chạy LogQL: `{job="visent-api"} |= "500"` hoặc tìm theo `X-Request-ID`.
  2. Kiểm tra biến môi trường Chaos Testing (`CHAOS_SLEEP_MS`, `CHAOS_ERROR_RATE`) trong `visent-api`.
- **Xử lý tức thì:**
  1. Gỡ biến Chaos (nếu đang test) và khởi động lại API: `docker compose -p visent-app -f docker-compose.app.yml up -d --no-build api`.
  2. Nếu do bản deploy mới: rollback về Git SHA ổn định trước đó bằng `scripts/rollback.sh`.
- **Khắc phục gốc rễ:** Sửa bug/tối ưu batch/ONNX, thêm regression test trong `tests/`.

---

### Sự cố 2: API `/ready` trả `503` (`VisentModelNotLoaded`) hoặc lỗi sau hot-reload
- **Triệu chứng:** `/health` trả `200`, nhưng `/ready` trả `503` và `/predict` báo lỗi chưa nạp model.
- **Chẩn đoán:**
  1. Kiểm tra `visent-mlflow` (`http://localhost:5001`) và alias `@production` trên Model Registry.
  2. Xem log API: `docker logs --tail 80 visent-api`.
- **Xử lý tức thì:**
  1. Promote lại phiên bản `@production` ổn định trước đó:
     ```powershell
     .\.venv\Scripts\python.exe -m scripts.promote_model --tracking-uri http://localhost:5001 --version <STABLE_VERSION> --alias production --reload-url http://localhost:8000/model/reload
     ```
  2. Gọi lại `curl.exe -i http://localhost:8000/ready` xác nhận `ready: true`.
- **Khắc phục gốc rễ:** Đảm bảo Stage `Verify Live API` chạy xanh trước khi báo hoàn tất pipeline.

---

### Sự cố 3: Pipeline CI bị chặn ở **Gitleaks**, **Hadolint** hoặc **Trivy**
- **Triệu chứng:** Build đỏ ngay tại stage `Security Scan (Static)` hoặc `Trivy Image Scan`.
- **Chẩn đoán & Xử lý:**
  1. **Gitleaks chặn (rò rỉ secret):**
     - **Bắt buộc xoay (rotate) ngay khóa bí mật bị lộ** vì coi như đã công khai.
     - Xóa secret khỏi code/Dockerfile, chuyển sang `.env` (gitignored) hoặc Jenkins Credentials (`minio-creds`, `registry-creds`).
     - Chạy kiểm tra lại cục bộ: `.\.venv\Scripts\python.exe -m scripts.security_scan --mode gitleaks`.
  2. **Hadolint chặn (lỗi Dockerfile):**
     - Đọc mã luật `DLxxxx` trong log, sửa đúng Dockerfile theo chuẩn an toàn (user non-root, dọn cache apt, kiểm tra lệnh `RUN`).
  3. **Trivy chặn (lỗ hổng `CRITICAL`):**
     - Nâng phiên bản base image (`python:3.12-slim`, `nginx-unprivileged`, `node:20-alpine`) hoặc nâng gói phụ thuộc có bản vá trong `requirements*.txt`.
     - Quét lại: `.\.venv\Scripts\python.exe -m scripts.security_scan --mode trivy-image --image localhost:5000/visent-api:<tag>`.

---

### Sự cố 4: Pipeline CT / Retrain lỗi trên GPU Agent
- **Triệu chứng:** `Jenkinsfile.train` hoặc `Jenkinsfile.retrain` đỏ ở Stage 2/5/6.
- **Chẩn đoán & Xử lý:**
  1. **Lỗi thiếu credential MinIO:** Kiểm tra Jenkins Credentials có đúng ID `minio-creds` (`Username with password`).
  2. **Lỗi `CUDA Out of Memory`:** Giảm `batch_size` (ví dụ `8` -> `4`), tăng `grad_accum_steps` (`4` -> `8`), giữ `fp16=true` và `max_len=128`.
  3. **Lỗi `RemoteDisconnected` khi upload `phobert_onnx.zip`:** Kiểm tra `docker logs --tail 50 visent-mlflow` và xác nhận `visent-mlflow` đang chạy với `--workers 1` và `GUNICORN_CMD_ARGS=--timeout 300`.
  4. **Quality Gate từ chối model mới:** Đây là hành vi bảo vệ bình thường; kiểm tra dữ liệu đầu vào/feedback và không ép hạ ngưỡng `MIN_F1_THRESHOLD` vô căn cứ.

---

### Sự cố 5: Mất hoặc hỏng dữ liệu PostgreSQL (MLflow) / MinIO (DVC & Artifacts)
- **Triệu chứng:** MLflow mất danh sách run/model hoặc MinIO báo thiếu object DVC/artifact.
- **Xử lý & Khôi phục chuẩn từ bản sao lưu:**
  ```powershell
  # 1. Kiểm định checksum SHA-256 và số file trước khi khôi phục
  .\.venv\Scripts\python.exe -m scripts.backup_restore verify --backup-dir backups\<TIMESTAMP>

  # 2. Diễn tập khôi phục trên DB và bucket sạch (không ghi đè dữ liệu đang chạy)
  .\.venv\Scripts\python.exe -m scripts.backup_restore restore `
    --backup-dir backups\<TIMESTAMP> `
    --target-db mlflow_restore_drill `
    --bucket-prefix drill- `
    --create-db

  # 3. Khi đã xác nhận bản backup toàn vẹn, khôi phục về DB và bucket chính
  docker compose -f docker-compose.data.yml stop mlflow
  .\.venv\Scripts\python.exe -m scripts.backup_restore restore --backup-dir backups\<TIMESTAMP> --create-db
  docker compose -f docker-compose.data.yml up -d mlflow
  ```

---

### Sự cố 6: Drift tăng đột biến hoặc nghi ngờ đầu độc Feedback Loop (*Feedback Poisoning*)
- **Triệu chứng:** `drift.py` liên tục trả `Exit code: 2` hoặc tỉ lệ bấm `Sai` tăng bất thường trong `/feedback/stats`.
- **Xử lý tức thì:**
  1. Tắt cờ `AUTO_PROMOTE=false` trong job `visent-retrain` để chặn tự động promote lên `@production`.
  2. Kiểm tra báo cáo `reports\drift_report.html` và mẫu mới nhất trong `/var/log/visent/feedback.jsonl`.
  3. Loại bỏ các mẫu spam/sai lệch trước khi gộp dữ liệu và chạy lại `Validate Merged Data`.

---

## 3. Lịch diễn tập khôi phục định kỳ (Backup Restore Drill Checklist)

- [ ] Chạy `scripts.backup_restore backup` mỗi tuần hoặc trước mỗi lần nâng cấp lớn (Postgres / MinIO / MLflow).
- [ ] Lưu trữ tối thiểu 1 bản sao ngoài máy chính (quy tắc **3-2-1**).
- [ ] Chạy `verify` kiểm tra SHA-256 không sai lệch.
- [ ] Chạy `restore --target-db mlflow_restore_drill --bucket-prefix drill- --create-db` và xác nhận `table_count > 0`.
- [ ] Dọn DB/bucket diễn tập sau khi hoàn tất và ghi nhận thời gian khôi phục thực tế (**RTO**).

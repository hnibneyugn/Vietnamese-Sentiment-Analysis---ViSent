# Hướng dẫn Thực hành & Lý thuyết Chi tiết — Module 4: CD với Registry, Gitea & Webhook (`m4-done`)

---

## PHẦN 1: LÝ THUYẾT CHI TIẾT

### 1.1. Phân biệt Continuous Integration (CI), Continuous Delivery (CD) & Continuous Deployment
Nhiều người thường gộp chung khái niệm "CI/CD", nhưng trong kiến trúc hệ thống, mỗi phần có ranh giới rất rõ ràng:

```mermaid
flowchart LR
    C1["1. Git Push"] --> C2["2. Lint và Type Check"]
    C2 --> C3["3. Unit Test và Coverage 90%"]
    C3 --> C4["4. Build Docker Image"]
    C4 --> D1["5. Push Image Tag Git SHA lên Registry"]
    D1 --> D2["6. Auto Deploy Staging"]
    D2 --> D3["7. Smoke Test health và predict"]
    D3 -->|"Đạt Quality Gate"| P1["8. Release lên Production"]
```

- **Phân biệt `Deploy` (Triển khai) và `Release` (Phát hành):**
  - **Deploy (Hành động kỹ thuật):** Là việc cài đặt và khởi chạy container phiên bản mới lên một môi trường máy chủ (ví dụ đưa lên môi trường Staging để kiểm tra lỗi tồn đọng, hoặc đưa lên Production ở chế độ chạy ngầm/Shadow).
  - **Release (Sự kiện nghiệp vụ):** Là thời điểm điều hướng luồng người dùng thật (real traffic) sang sử dụng phiên bản đã được kiểm chứng an toàn đó.

---

### 1.2. Chiến lược Tagging theo `Git Short SHA` & Vai trò của Container Registry
- **Container Registry (`registry:2` ở cổng `5000`):** Là kho lưu trữ trung gian nằm giữa Jenkins (nơi build image) và các máy chủ chạy ứng dụng (Staging / Production).
- **Vì sao dùng mã `Git Short SHA` (ví dụ `localhost:5000/visent-api:ee0f982`) làm Tag Image?**
  1. **Truy vết nguồn gốc tuyệt đối (Traceability):** Nhìn vào container đang chạy trên Staging (`visent-api:ee0f982`), bạn tra được ngay trong 1 giây nó được build từ commit nào, ai là người viết code, và đi kèm với phiên bản dữ liệu `dvc.lock` nào.
  2. **Tính bất biến (Immutability):** Mỗi commit có một mã SHA duy nhất nên image không bao giờ bị ghi đè nhầm như tag `:latest`.
  3. **Khôi phục tức thì (Instant Rollback):** Khi bản mới `b2c3d4e` gặp lỗi trên Staging/Production, bạn không cần tốn 5 phút sửa code và đợi build lại — chỉ cần chạy `rollback.sh` trỏ `IMAGE_TAG` về lại mã SHA `ee0f982` của commit liền trước (`HEAD~1`) là hệ thống sống lại trong 3 giây!

---

### 1.3. Cơ chế Event-driven Webhook vs Polling SCM trong Multibranch Pipeline
Làm sao Jenkins biết bạn vừa `git push` lên Gitea? Có 2 cơ chế:
1. **Polling SCM (Cũ, lãng phí):** Cứ mỗi 1 phút Jenkins lại hỏi Gitea *"Có code mới không?"*. Nếu cả ngày không ai push code, Jenkins hỏi vô ích 1.440 lần; còn khi vừa push xong thì lại phải đợi tới phút tiếp theo mới chạy.
2. **Webhook (Event-driven - Chuẩn hiện đại):**
   - Ngay khoảnh khắc bạn gõ `git push gitea develop`, Gitea chủ động bắn một gói tin HTTP POST (`Webhook`) sang địa chỉ nội bộ của Jenkins:
     `http://visent-jenkins:8080/multibranch-webhook-trigger/invoke?token=visent-webhook-token`
   - Jenkins nhận tín hiệu, tự động quét các nhánh trong **Multibranch Pipeline (`visent-cd`)**, phát hiện nhánh `develop` có commit mới và lập tức kích hoạt build trong chưa đầy 1 giây!
   - *Lưu ý bảo mật SSRF của Gitea:* Mặc định Gitea cấm gọi Webhook tới các dải IP nội bộ (LAN/Docker network) để chống tấn công Server-Side Request Forgery. Trong môi trường Docker Compose nội bộ, ta mở quyền này bằng biến môi trường `GITEA__webhook__ALLOWED_HOST_LIST=*`.

---

### 1.4. Vì sao bắt buộc phải có `Smoke Test` ngay sau khi Deploy?
Một câu hỏi phỏng vấn MLOps kinh điển: *"Đã có Unit Test (`pytest` đạt 97% coverage) ở Stage 3 rồi, tại sao Stage 7 vẫn phải chạy Smoke Test?"*
- **Unit Test (Stage 3):** Chỉ kiểm tra logic của từng hàm Python riêng lẻ trong môi trường giả lập (dùng `MagicMock`, `tmp_path`). Unit Test **không hề kiểm tra** `Dockerfile.api`, không kiểm tra `nginx.conf`, và không kiểm tra `docker-compose.app.yml`!
- **Các lỗi thực tế lọt qua Unit Test nhưng làm sập hệ thống khi Deploy:**
  - Gõ sai biến môi trường `MODEL_PATH` trong `Dockerfile.api`.
  - Quên nạp file `model.joblib` vào Volume `visent_models` khiến API khởi động ở trạng thái `degraded` (`503 Service Unavailable`).
  - Cấu hình sai cổng proxy giữa Nginx (`visent-web:8080`) và FastAPI (`visent-api:8000`).
- **Smoke Test (Stage 7):** Đóng vai một người dùng thật, gửi HTTP request đi xuyên qua **Nginx Gateway (`/api/health` và `/api/predict`) → FastAPI → Model** để xác nhận toàn bộ hệ thống sau khi ghép nối hoạt động đúng 100%.

---

## PHẦN 2: CÁC FILE LIÊN QUAN TRONG REPO
- [`docker-compose.ci.yml`](../docker-compose.ci.yml): Khởi chạy bộ ba `jenkins`, `gitea` (`:3000`) và `registry` (`:5000`) trên mạng `visent-net`.
- [`docker-compose.app.yml`](../docker-compose.app.yml): Nhận biến `${REGISTRY_URL}` và `${IMAGE_TAG}`, gắn Named Volume `visent_models`.
- [`pipelines/Jenkinsfile`](../pipelines/Jenkinsfile): Pipeline 7 chặng hoàn chỉnh (tích hợp `withCredentials`, `docker push`, nạp model vào volume, deploy với `-p visent-app` và chạy Smoke Test).
- [`scripts/rollback.sh`](../scripts/rollback.sh): Script tự động quay lui về tag `HEAD~1` và kiểm tra `/health`.
- [`tests/test_module4.py`](../tests/test_module4.py): Bộ kiểm thử tự động cho toàn bộ cấu hình CD.

---

## PHẦN 3: CÁC BƯỚC THỰC HÀNH CHUẨN

### Bước 1: Dựng hạ tầng Gitea + Registry + Jenkins
```powershell
docker compose -f docker-compose.ci.yml up -d
curl.exe http://localhost:5000/v2/_catalog
```

### Bước 2: Đẩy code lên Gitea để kích hoạt tự động CD qua Webhook
```powershell
git add .
git commit -m "feat(m4): trigger automated CD pipeline"
git push gitea develop
```
- Mở Jenkins tại **http://localhost:8081/job/visent-cd/job/develop/** để quan sát 7 Stage tự động chạy.
- Kiểm tra danh sách các tag Git SHA đã được lưu trên Registry:
  ```powershell
  curl.exe http://localhost:5000/v2/visent-api/tags/list
  ```

---

## PHẦN 4: KỊCH BẢN "PHÁ THỬ" & ROLLBACK KHẨN CẤP
1. **Đẩy commit làm hỏng đường dẫn Model trong Container:**
   - Sửa `MODEL_PATH="/app/models/missing.joblib"` trong `Dockerfile.api`, commit và push lên `develop`.
   - Quan sát Jenkins vượt qua Stage 1–6 nhưng **BÁO ĐỎ tại Stage 7 (`Smoke Test`)** vì `/api/health` trả về `"status": "degraded"`.
2. **Chạy Rollback cứu hệ thống trong 3 giây:**
   ```powershell
   $env:IMAGE_TAG = (git rev-parse --short HEAD~1)
   docker rm -f visent-api visent-web
   docker compose -p visent-app -f docker-compose.app.yml up -d
   curl.exe http://localhost:8000/health
   ```

---

## PHẦN 5: LỆNH CHỐT TAG
```powershell
git add .
git commit -m "feat(m4): complete CD pipeline, rollback script and module 4 tests"
git tag m4-done
git push gitea develop --tags
```

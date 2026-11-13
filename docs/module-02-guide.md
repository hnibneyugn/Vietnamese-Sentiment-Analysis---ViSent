# Hướng dẫn Thực hành & Lý thuyết Chi tiết — Module 2: Container hoá (`m2-done`)

---

## PHẦN 1: LÝ THUYẾT CHI TIẾT

### 1.1. Cơ chế Docker Layer Cache & Vì sao Thứ tự lệnh `COPY` quyết định tốc độ Build?
Mỗi chỉ thị trong `Dockerfile` (`FROM`, `WORKDIR`, `COPY`, `RUN`) tạo ra một **Layer** mới. Khi bạn chạy `docker build` lần thứ 2:
- Docker đi từ trên xuống dưới, kiểm tra mã băm (checksum) của từng file được `COPY` hoặc câu lệnh `RUN`.
- **Quy tắc dây chuyền (Cache Invalidation Rule):** Ngay khi **một layer bị thay đổi**, toàn bộ các layer nằm **bên dưới nó** đều bị mất hiệu lực cache và bắt buộc phải chạy lại từ đầu!

```mermaid
flowchart TD
    subgraph BadOrder["Thu tu SAI - Mat cache lien tuc"]
        B1["1. COPY frontend/ ./"] --> B2["2. RUN npm install - Phai chay lai moi khi sua App.tsx"] --> B3["3. RUN npm run build"]
    end

    subgraph GoodOrder["Thu tu CHUAN - Giu nguyen Layer Cache"]
        G1["1. COPY frontend/package.json ./"] --> G2["2. RUN npm install - CACHED 0.0s"] --> G3["3. COPY frontend/ ./"] --> G4["4. RUN npm run build"]
    end
```

Chính vì vậy, trong cả [`Dockerfile.api`](../Dockerfile.api) và [`Dockerfile.web`](../Dockerfile.web), ta luôn copy file khai báo thư viện (`requirements.prod.txt` hoặc `package.json`) và chạy cài đặt thư viện **trước**, rồi mới copy mã nguồn (`backend/`, `ml/`, `frontend/`) ở bước cuối.

---

### 1.2. Kiến trúc Multi-stage Build: Giảm kích thước & Tăng bảo mật
- **Vấn đề của Single-stage Dockerfile:** Để build ứng dụng React/TypeScript, bạn cần cài `node`, `npm`, `typescript`, `vite` và tải hàng chục nghìn file vào `node_modules` (tổng dung lượng ~350MB). Nhưng sau khi biên dịch xong (`npm run build`), trình duyệt chỉ cần đúng 3 file tĩnh `.html`, `.js`, `.css` trong thư mục `dist/` (nặng ~150KB)!
- **Giải pháp Multi-stage Build (`FROM ... AS builder` → `FROM ... AS runtime`):**
  1. **Giảm kích thước Image từ 8–10 lần:** Stage `runtime` chỉ dùng lệnh `COPY --from=builder /build/dist /usr/share/nginx/html` để nhấc đúng thành phẩm sang một image `nginx-unprivileged:1.27-alpine` siêu nhẹ, vứt bỏ hoàn toàn 350MB `node_modules` ở stage `builder`.
  2. **Giảm bề mặt tấn công bảo mật (Attack Surface Reduction):** Image chạy thực tế (`runtime`) không chứa trình biên dịch (`gcc`, `tsc`) hay trình quản lý gói (`npm`, `pip`). Nếu kẻ tấn công khai thác được lỗ hổng trong ứng dụng, chúng không có công cụ sẵn có trong container để tải và biên dịch mã độc, đồng thời giảm thiểu số lượng lỗ hổng CVE khi quét bằng Trivy (Module 11).

---

### 1.3. Nguyên tắc Đặc quyền tối thiểu (Non-root Container)
- Mặc định, tiến trình bên trong Docker container chạy dưới quyền **`root` (UID 0)** — trùng với `root` của nhân Linux máy chủ! Nếu xảy ra lỗ hổng Container Escape, kẻ tấn công chiếm quyền điều khiển toàn bộ máy chủ.
- **Chuẩn bảo mật trong dự án ViSent:**
  - Ở [`Dockerfile.api`](../Dockerfile.api): Tạo user `appuser` (UID `10001`, `--shell /bin/false` không có quyền đăng nhập shell) và chuyển sang `USER appuser` trước khi chạy `uvicorn`.
  - Ở [`Dockerfile.web`](../Dockerfile.web): Sử dụng `nginxinc/nginx-unprivileged:1.27-alpine` chạy sẵn bằng user non-root `nginx` (UID `101`) lắng nghe ở cổng `8080` (trên Linux, các cổng `< 1024` như cổng `80` chỉ cho phép quyền `root` mở).

---

### 1.4. Kiến trúc Nginx Reverse Proxy (API Gateway) & Tách vòng đời Model

```mermaid
flowchart LR
    Browser["Trình duyệt người dùng - Cổng 8080"]
    Nginx["Container visent-web - Nginx Gateway 8080"]
    FastAPI["Container visent-api - Uvicorn 8000"]
    Volume["Docker Volume visent_models - model.joblib Read-Only"]

    Browser -->|"GET Giao diện React"| Nginx
    Browser -->|"POST api predict"| Nginx
    Nginx -->|"proxy_pass sang api 8000"| FastAPI
    Volume -.->|"Mount Read-Only"| FastAPI
```

1. **Vì sao dùng Nginx làm Gateway đứng trước FastAPI?**
   - **Loại bỏ hoàn toàn rắc rối CORS:** Trình duyệt chỉ giao tiếp với một địa chỉ duy nhất (`http://localhost:8080`). Mọi request bắt đầu bằng `/api/` được Nginx âm thầm chuyển tiếp (`proxy_pass http://api:8000/`) sang container `api` bên trong mạng nội bộ Docker.
2. **Vì sao KHÔNG nhúng cứng `model.joblib` vào bên trong Docker Image?**
   - **Vòng đời của Code** và **Vòng đời của Model** khác nhau: bạn có thể retrain lại model mỗi ngày khi có dữ liệu mới (Module 7 & 10) mà không hề sửa một dòng code Python nào trong `backend/`.
   - Nếu nhúng cứng model vào image, mỗi lần retrain lại phải `docker build` lại image API, và khi đổi sang PhoBERT nặng 500MB (Module 8) sẽ làm mỗi bản image nặng thêm nửa GB!
   - Vì vậy, `.dockerignore` chặn `models/` và `*.joblib`, còn container nạp model thông qua **Read-Only Volume (`/app/models:ro`)**.

---

## PHẦN 2: CÁC FILE LIÊN QUAN TRONG REPO
- [`.dockerignore`](../.dockerignore): Loại trừ `.venv/`, `models/*.joblib`, `frontend/node_modules/`.
- [`requirements.prod.txt`](../requirements.prod.txt): Thư viện tối giản cho môi trường Production/Runtime.
- [`Dockerfile.api`](../Dockerfile.api): Multi-stage build cho Backend FastAPI.
- [`Dockerfile.web`](../Dockerfile.web) & [`frontend/nginx.conf`](../frontend/nginx.conf): Multi-stage build cho React + Nginx Gateway.
- [`frontend/src/App.tsx`](../frontend/src/App.tsx): Giao diện người dùng viết bằng TypeScript chặt chẽ.
- [`docker-compose.app.yml`](../docker-compose.app.yml): Điều phối `api` + `web` kèm kiểm tra `condition: service_healthy`.
- [`tests/test_module2.py`](../tests/test_module2.py): Kiểm thử tự động toàn bộ quy tắc bảo mật và cấu hình container.

---

## PHẦN 3: CÁC BƯỚC THỰC HÀNH CHUẨN

### Bước 1: Build kiểm tra từng Image
```powershell
docker build -f Dockerfile.api -t visent-api:0.2.0 .
docker build -f Dockerfile.web -t visent-web:0.2.0 .
```

### Bước 2: Khởi chạy toàn bộ ứng dụng bằng Docker Compose
```powershell
docker compose -f docker-compose.app.yml up -d --build
docker ps
```

### Bước 3: Trải nghiệm trên trình duyệt
- Mở **http://localhost:8080**, nhập câu đánh giá tiếng Việt và xem kết quả phân loại.

---

## PHẦN 4: KỊCH BẢN "PHÁ THỬ" & BÀI HỌC THỰC TẾ
1. **Thử nghiệm Layer Cache:** Sửa văn bản trong `frontend/src/App.tsx` và chạy lại `docker build -f Dockerfile.web .` → Bước `RUN npm install` hiện `CACHED` (0.0s).
2. **Đảo thứ tự `COPY` làm vỡ Cache:** Đưa `COPY frontend/ ./` lên trước `RUN npm install` → Mỗi lần sửa `App.tsx` đều bắt chạy lại `npm install`.
3. **Tại sao tag `:latest` nguy hiểm?**
   - `:latest` là nhãn động bị ghi đè liên tục: không biết container đang chạy tương ứng với commit code nào, không đảm bảo tính đồng nhất giữa các máy chủ, và không thể rollback nhanh khi bản mới gặp lỗi.

---

## PHẦN 5: LỆNH CHỐT TAG
```powershell
git add .
git commit -m "feat(m2): containerize backend and frontend with multi-stage Dockerfiles, Nginx gateway and Compose"
git tag m2-done
```

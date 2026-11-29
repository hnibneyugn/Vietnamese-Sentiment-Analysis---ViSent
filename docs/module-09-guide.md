# Hướng dẫn Thực hành Module 9 — Giám sát hệ thống (Observability)

> **Mục tiêu Module 9:**
> 1. Nắm rõ 3 trụ cột giám sát (**Metrics — Logs — Traces**) và **4 tín hiệu vàng** (*Latency, Traffic, Errors, Saturation*).
> 2. Hiểu bản chất của **PromQL** (`rate`, `sum by`, `histogram_quantile`) và lý do bắt buộc phải theo dõi phân vị **`p95` / `p99`** thay vì chỉ nhìn số trung bình (*Average*).
> 3. Bổ sung `/metrics` chuẩn Prometheus 0.0.4 và JSON Structured Logs gắn **`X-Request-ID`** vào `visent-api`.
> 4. Dựng stack **Prometheus + Alert Rules + Loki + Promtail + Grafana (Auto-Provisioning)**, chạy kiểm thử tải bằng **`k6`** và thực hành **Chaos Testing** kích hoạt cảnh báo thật.

---

## PHẦN 1: LÝ THUYẾT CHI TIẾT (CORE CONCEPTS)

### 1. Metrics vs Logs vs Traces — Ba trụ cột Observability
Một hệ thống Production không thể chỉ "chờ người dùng báo lỗi rồi mới mở terminal xem log". Ba trụ cột bổ trợ chặt chẽ cho nhau:

| Trụ cột | Dữ liệu lưu trữ | Chi phí lưu trữ | Câu hỏi trả lời | Công cụ trong ViSent |
| :--- | :--- | :--- | :--- | :--- |
| **Metrics** | Số liệu tổng hợp theo chuỗi thời gian (`Counter`, `Gauge`, `Histogram`) | Rất nhẹ | *"Hệ thống đang có bao nhiêu lỗi 5xx? Độ trễ p95 có đang tăng không?"* | FastAPI `/metrics` → **Prometheus** |
| **Logs** | Sự kiện chi tiết dạng JSON từng request rời rạc | Trung bình / Lớn | *"Tại sao request lúc 12:40 bị lỗi 500? Dữ liệu nào gây ra?"* | `/var/log/visent/api.log` → **Promtail → Loki** |
| **Traces** | Dấu vết định danh đi xuyên suốt nhiều thành phần | Tùy mức lấy mẫu | *"Một request cụ thể tên X đã đi qua những bước nào và tốn bao nhiêu ms?"* | Header **`X-Request-ID`** |

---

### 2. Bốn tín hiệu vàng (Four Golden Signals) & Chỉ số đặc thù cho ML
Theo chuẩn SRE của Google, mọi dịch vụ API cần giám sát tối thiểu 4 tín hiệu vàng, kèm thêm 2 chỉ số riêng cho mô hình AI:

1. **Traffic (Lưu lượng):** Tốc độ request đi vào API mỗi giây (`RPS` — *Requests Per Second*), tính từ `visent_http_requests_total`.
2. **Latency (Độ trễ):** Thời gian API xử lý xong một request (`visent_http_request_duration_seconds`).
3. **Errors (Tỉ lệ lỗi):** Phần trăm request trả mã `HTTP 5xx` trên tổng số request (`Errors / Traffic`).
4. **Saturation (Độ bão hòa):** Số request đang phải phục vụ đồng thời (`visent_http_requests_in_progress`), mức chiếm dụng CPU / RAM / VRAM.
5. **Model Monitoring (Riêng cho MLOps):**
   - **Phân bố nhãn dự đoán (`visent_predictions_total{label, model_version}`):** Phát hiện sớm khi mô hình bỗng nhiên dự đoán 99% về một lớp duy nhất.
   - **Độ tin cậy (`visent_prediction_confidence_bucket`):** Cảnh báo khi điểm confidence trung bình tụt dần theo thời gian (dấu hiệu Data Drift ở Module 10).

---

### 3. Kiến trúc đường ống Giám sát trong ViSent
```mermaid
flowchart LR
    K6["Kịch bản tải k6"] -->|"POST predict kèm X-Request-ID"| API["FastAPI visent-api cổng 8000"]
    API -->|"Xuất metrics Prometheus"| Prom["Prometheus cổng 9090"]
    API -->|"Ghi JSON log"| Vol["Volume chung visent_logs"]
    Vol -->|"Đọc log mới"| Tail["Promtail Agent"]
    Tail -->|"Đẩy log"| Loki["Loki cổng 3100"]
    Prom -->|"PromQL và Alerts"| Graf["Grafana cổng 3001"]
    Loki -->|"LogQL"| Graf
```

- **Prometheus dùng mô hình Pull (Kéo):** Cứ mỗi `5s`, Prometheus chủ động gọi HTTP `GET` vào `http://visent-api:8000/metrics` để thu thập số liệu.
- **Promtail + Loki dùng mô hình Push (Đẩy):** API ghi từng dòng log JSON vào volume chung `visent_logs` (`/var/log/visent/api.log`); Promtail đọc liên tục các dòng log mới, tách nhãn (`level`, `method`, `path`, `status_code`) và đẩy về Loki.

---

### 4. PromQL cơ bản & Vì sao dùng `p95` / `p99` thay vì Trung bình (Average)?
Ba biểu thức PromQL cốt lõi dùng trên Dashboard ViSent:
- **Tính RPS theo endpoint:** `sum(rate(visent_http_requests_total[1m])) by (path)`
- **Tính tỉ lệ lỗi 5xx:** `sum(rate(visent_http_requests_total{status=~"5.."}[5m])) / clamp_min(sum(rate(visent_http_requests_total[5m])), 1e-9)`
- **Tính độ trễ `p95`:** `histogram_quantile(0.95, sum(rate(visent_http_request_duration_seconds_bucket{path="/predict"}[1m])) by (le))`

#### Vì sao dùng `p95` / `p99` thay vì Trung bình (Average)?
Giá trị **Trung bình (Mean)** làm phẳng dữ liệu và dễ tạo ra "con số đẹp gây ảo giác an toàn", che giấu trải nghiệm tệ hại của nhóm người dùng gặp độ trễ đuôi dài (*Tail Latency*):
- Giả sử có 100 request vào `/predict`: **95 request** chạy mất `20 ms`, còn **5 request** bị nghẽn mất `2,000 ms` (`2 giây`).
- **Trung bình:** `(95×20 + 5×2000) / 100 = 119 ms` — trông có vẻ rất ổn!
- **`p95` / `p99`:** Khi sắp xếp 100 request từ nhanh tới chậm, phân vị **`p95`** chỉ thẳng ngưỡng chậm ở vị trí thứ 95 (`> 500 ms` / `~2,000 ms`), giúp đội vận hành phát hiện ngay lập tức sự suy giảm hiệu năng mà chỉ số trung bình đã che khuất.

---

## PHẦN 2: CÁC FILE ĐÃ XÂY DỰNG TRONG MODULE 9

1. **[backend/api/observability.py](file:///d:/test%20claude/New%20folder/mlops%20practice/backend/api/observability.py):** Bộ lưu trữ Prometheus 0.0.4 thread-safe (`PrometheusMetricsStore`), Structured JSON logger gắn `X-Request-ID` (`log_request_event`), và bộ chèn lỗi giả lập Chaos Testing (`apply_chaos_if_configured`).
2. **[backend/api/main.py](file:///d:/test%20claude/New%20folder/mlops%20practice/backend/api/main.py):** Tích hợp `observability_middleware` (tự động bỏ qua `/metrics` để không làm nhiễu RPS) và endpoint `GET /metrics`.
3. **[Dockerfile.api](file:///d:/test%20claude/New%20folder/mlops%20practice/Dockerfile.api) & [docker-compose.app.yml](file:///d:/test%20claude/New%20folder/mlops%20practice/docker-compose.app.yml):** Khai báo thư mục `/var/log/visent`, volume `visent_logs` và biến `CHAOS_SLEEP_MS` / `CHAOS_ERROR_RATE`.
4. **[docker-compose.monitoring.yml](file:///d:/test%20claude/New%20folder/mlops%20practice/docker-compose.monitoring.yml):** Khởi chạy Prometheus (`:9090`), Loki (`:3100`), Promtail, và Grafana (`:3001`).
5. **Cấu hình Prometheus, Loki & Grafana:** [prometheus.yml](file:///d:/test%20claude/New%20folder/mlops%20practice/monitoring/prometheus/prometheus.yml), [alert_rules.yml](file:///d:/test%20claude/New%20folder/mlops%20practice/monitoring/prometheus/alert_rules.yml), [loki-config.yml](file:///d:/test%20claude/New%20folder/mlops%20practice/monitoring/loki/loki-config.yml), [promtail-config.yml](file:///d:/test%20claude/New%20folder/mlops%20practice/monitoring/promtail/promtail-config.yml), [datasources.yml](file:///d:/test%20claude/New%20folder/mlops%20practice/monitoring/grafana/provisioning/datasources/datasources.yml), [dashboards.yml](file:///d:/test%20claude/New%20folder/mlops%20practice/monitoring/grafana/provisioning/dashboards/dashboards.yml), [visent-overview.json](file:///d:/test%20claude/New%20folder/mlops%20practice/monitoring/grafana/dashboards/visent-overview.json).
6. **[monitoring/k6/load_test.js](file:///d:/test%20claude/New%20folder/mlops%20practice/monitoring/k6/load_test.js):** Kịch bản tải k6 gửi câu mẫu lên `/predict` kèm `X-Request-ID`.
7. **[tests/test_module9.py](file:///d:/test%20claude/New%20folder/mlops%20practice/tests/test_module9.py):** Kiểm thử toàn bộ metrics store, JSON logging, Chaos Testing, middleware và toàn bộ file YAML/JSON cấu hình giám sát.

---

## PHẦN 3: HƯỚNG DẪN THỰC HÀNH TỪNG BƯỚC

### Bước 1: Khởi động API (`/metrics`) và Monitoring Stack
```powershell
docker compose -p visent-app -f docker-compose.app.yml up -d --build api
docker compose -f docker-compose.monitoring.yml up -d
curl.exe http://localhost:8000/metrics
```
- Mở **Prometheus**: `http://localhost:9090/targets` (xác nhận `visent-api` là **UP**) và `http://localhost:9090/alerts`.
- Mở **Grafana**: `http://localhost:3001` (`admin` / `admin123`) → **Dashboards** → **ViSent MLOps — API & Model Observability**.

### Bước 2: Chạy `k6` tạo tải và truy vết Request trên Loki
```powershell
# Chạy load test bằng container grafana/k6 trong 45 giây
docker run --rm --network visent-net -v "${PWD}\monitoring\k6:/scripts:ro" grafana/k6:latest run /scripts/load_test.js

# Gửi 1 request mang X-Request-ID tùy chỉnh để tìm log
curl.exe --% -i -X POST http://localhost:8000/predict -H "Content-Type: application/json" -H "X-Request-ID: visent-trace-999" -d "{\"text\": \"Sản phẩm đóng gói rất cẩn thận, cực kỳ hài lòng!\"}"
```
- Trong Grafana → **Explore** → chọn datasource **Loki** → chạy LogQL: `{job="visent-api"} |= "visent-trace-999"`.

---

## PHẦN 4: KỊCH BẢN "PHÁ THỬ" & BÀI HỌC THỰC TẾ

### 1. Phá thử Chaos Testing: Làm API chậm giả (`650ms`) + lỗi giả (`30%`)
```powershell
$env:CHAOS_SLEEP_MS="650"
$env:CHAOS_ERROR_RATE="0.3"
docker compose -p visent-app -f docker-compose.app.yml up -d --no-build api
docker run --rm --network visent-net -v "${PWD}\monitoring\k6:/scripts:ro" grafana/k6:latest run /scripts/load_test.js
```
- Sau ~1 phút quan sát trên `http://localhost:9090/alerts`, cả **`VisentHighErrorRate`** và **`VisentHighLatencyP95`** đều chuyển sang trạng thái **FIRING (đỏ)**.
- Khôi phục API về bình thường:
```powershell
Remove-Item Env:\CHAOS_SLEEP_MS
Remove-Item Env:\CHAOS_ERROR_RATE
docker compose -p visent-app -f docker-compose.app.yml up -d --no-build api
```

### 2. Hai bài học thực tế trong Module 9
1. **Lỗi `bad_data: parse error: unexpected character: '|'` trên Grafana Explore:** Do thanh chọn nguồn dữ liệu ở góc trên bên trái của Grafana Explore đang để mặc định là **`Prometheus`** (PromQL không hỗ trợ toán tử `|=` của LogQL). Phải đổi sang nguồn **`Loki`** trước khi chạy `{job="visent-api"} |= "visent-trace-999"`.
2. **Tránh xung đột cổng mặc định `3000` của Grafana và Gitea:** Vì Gitea (Module 4) đã chiếm cổng `3000`, Grafana được ánh xạ ra **`3001:3000`** trong `docker-compose.monitoring.yml` để toàn bộ hệ thống chạy song song không đụng cổng.


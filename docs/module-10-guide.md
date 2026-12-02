# Hướng dẫn Thực hành Module 10 — Phát hiện Drift & Retrain tự động (Closed-Loop MLOps)

> **Mục tiêu Module 10:**
> 1. Phân biệt rõ 3 dạng sai lệch mô hình trong thực tế (**Data Drift**, **Prediction Drift**, **Concept Drift**).
> 2. Xây dựng **Feedback Loop** ngay trên giao diện React (`Đúng` / `Sai (Cần sửa nhãn)`) kèm ẩn danh thông tin cá nhân (**PII Masking**: `[PHONE]`, `[EMAIL]`, `[URL]`).
> 3. Triển khai công cụ phát hiện Drift ([drift.py](file:///d:/test%20claude/New%20folder/mlops%20practice/ml/src/monitoring/drift.py)) tính **PSI**, **OOV Ratio**, **JSD**, **Feedback Error Rate**, xuất báo cáo HTML/JSON (tích hợp hook Evidently) và tự động kích hoạt Jenkins API.
> 4. Vận hành pipeline khép kín **7 stage** ([Jenkinsfile.retrain](file:///d:/test%20claude/New%20folder/mlops%20practice/pipelines/Jenkinsfile.retrain)): gộp feedback đã ẩn danh -> kiểm định dữ liệu -> tái huấn luyện PhoBERT/ONNX trên GPU -> đi qua đúng **Quality Gate Module 7** trước khi nạp nóng lên `@production`.

---

## PHẦN 1: LÝ THUYẾT CHI TIẾT (CORE CONCEPTS)

### 1. Ba loại Drift phổ biến trong MLOps

Sau khi đưa lên Production, mô hình AI không giữ nguyên độ chính xác mãi mãi vì ngôn ngữ người dùng và hành vi thị trường luôn biến động (*Model Decay*). ViSent giám sát đồng thời 3 loại Drift:

| Loại Drift | Thay đổi ở đâu | Chỉ số đo trong ViSent | Câu hỏi phát hiện |
| :--- | :--- | :--- | :--- |
| **Data Drift** *(Lệch dữ liệu đầu vào)* | Phân bố câu review $P(X)$ | **Length PSI** (Population Stability Index) & **OOV Ratio** (Tỉ lệ từ mới chưa từng xuất hiện trong tập train) | *"Khách hàng dạo này có viết dài bất thường hoặc dùng từ lóng mới như `livestream`, `flashsale`, `boom hàng` không?"* |
| **Prediction Drift** *(Lệch phân bố dự đoán)* | Phân bố nhãn đầu ra $P(\hat{Y})$ | **Label JSD** (Jensen-Shannon Divergence giữa tỉ lệ `positive` / `negative` / `neutral` gốc và hiện tại) | *"Mô hình bỗng dưng gán nhãn `negative` tới 80% câu review dù trước đây cân bằng 33% mỗi lớp?"* |
| **Concept Drift** *(Lệch quy luật nhãn)* | Quan hệ $P(Y \mid X)$ | **Feedback Error Rate** (Tỉ lệ người dùng bấm `Sai (Cần sửa nhãn)` trong `/feedback/stats`) | *"Cùng một câu nói nhưng nghĩa đánh giá của người dùng đã đảo chiều, làm tỉ lệ dự đoán sai tăng vọt?"* |

> **Lưu ý kỹ thuật về PSI:** Để tránh chia cho `0` hoặc `log(0)` khi tập mẫu mô phỏng/thực tế có bin rỗng làm PSI bùng nổ giả tạo, hàm `compute_psi` áp dụng làm mượt Laplace `(count + 1.0) / (total + num_bins)`.

---

### 2. Vòng lặp Phản hồi & Ẩn danh PII (Feedback Loop & Privacy)

Dữ liệu người dùng gửi ngoài thực tế thường dính **PII** (*Personally Identifiable Information*) như số điện thoại giao hàng, email hoặc đường dẫn đơn hàng. Trước khi ghi xuống đĩa (`feedback.jsonl`, `predictions.jsonl`) hay gộp vào tập huấn luyện:
- Hàm `anonymize_text` trong [feedback.py](file:///d:/test%20claude/New%20folder/mlops%20practice/backend/api/feedback.py) thay thế toàn bộ URL bằng `[URL]`, email bằng `[EMAIL]` và số điện thoại Việt Nam bằng `[PHONE]`.
- Bước gộp `--merge` tự động loại trùng lặp (*deduplicate*) dựa trên chuỗi đã ẩn danh + nhãn hiệu chỉnh trước khi đưa qua stage `Validate Merged Data`.

---

### 3. Kiến trúc Closed-Loop Retrain trong ViSent

```mermaid
flowchart LR
    Web["React Web UI"] -->|"Gui predict va feedback"| API["FastAPI visent-api cong 8000"]
    API -->|"An danh PII ghi JSONL"| Vol["Volume chung visent_logs"]
    Drift["Job drift.py va Evidently"] -->|"So sanh train goc voi JSONL"| Report["Bao cao HTML va JSON"]
    Drift -->|"Vuot nguong goi HTTP POST"| Jenkins["Jenkins Server cong 8081"]
    Jenkins -->|"Dieu phoi pipeline"| GPU["Agent GPU Jenkinsfile.retrain"]
    Vol -->|"Doc feedback an danh ro"| GPU
    GPU -->|"Log run va model ONNX"| MLflow["MLflow Registry cong 5001"]
    MLflow -->|"Dat Quality Gate Module 7"| Promote["Promote nhan production"]
    Promote -->|"Goi reload khong rebuild"| API
```

---

### 4. Chọn ngưỡng Drift & Đánh đổi False Positive vs False Negative

Điểm tổng hợp `drift_score` kết hợp các thành phần (PSI, OOV, JSD, Feedback Error Rate) và được so sánh với `--threshold` (mặc định `0.25`):

| Cấu hình ngưỡng | Ví dụ | Hậu quả thực tế | Tác động vận hành |
| :--- | :--- | :--- | :--- |
| **Quá nhạy** *(Quá thấp)* | `--threshold 0.01` | **False Positive** (báo động giả ngay cả với dữ liệu `normal`) | Chạy retrain liên tục dù model vẫn tốt, đốt tài nguyên GPU và gây nhiễu *alert fatigue* |
| **Cân bằng** *(Phù hợp)* | `--threshold 0.25` | Bỏ qua nhiễu nhỏ tự nhiên, bắt trúng khi dữ liệu/nhãn dịch chuyển thực sự | Kích hoạt `visent-retrain` đúng lúc |
| **Quá lỏng** *(Quá cao)* | `--threshold 0.99` | **False Negative** (bỏ lọt ngay cả khi dữ liệu `shifted` nặng) | Mô hình âm thầm xuống cấp ngoài production (*Silent Degradation*) |

---

### 5. Khi nào Retrain tự động là nguy hiểm & Vì sao vẫn cần Quality Gate / Người duyệt?

Phó mặc hoàn toàn cho hệ thống tự huấn luyện rồi tự đẩy thẳng lên Production mà không kiểm soát rất nguy hiểm vì lỗi có thể tích tụ âm thầm cho đến khi trở nên quá nặng và rất khó khắc phục:

1. **Đầu độc dữ liệu phản hồi (*Feedback Loop Poisoning*):** Người dùng hoặc bot cố tình bấm nhãn `Sai` hàng loạt khiến mô hình học theo dữ liệu nhiễu/lỗi, tự làm hỏng chính nó qua từng vòng lặp.
2. **Biến động mùa vụ ngắn hạn (*Seasonal Spike*):** Đợt flashsale lớn tạo ra nhiều từ lóng nhất thời; nếu retrain vội sẽ làm mô hình quên kiến thức tổng quát (*Catastrophic Forgetting*) ngay sau khi hết đợt sale.
3. **Lỗi từ đường ống thượng nguồn (*Upstream Bug*):** Lỗi frontend/client gửi chuỗi rác làm Drift job kích hoạt retrain vô nghĩa.
4. **Môi trường Production khác biệt hoàn toàn với Develop:** Dữ liệu Production phức tạp và chứa nhiều rủi ro tài chính/uy tín hơn; do đó **Quality Gate** (Module 7: kiểm tra `test_macro_f1 >= min_f1` và không tụt so với `@production`) kết hợp quyền phê duyệt thủ công (`AUTO_PROMOTE=false` ở trường hợp nhạy cảm) là hàng rào bắt buộc cuối cùng để chặn model kém lọt ra phục vụ người dùng.

---

## PHẦN 2: CÁC FILE ĐÃ XÂY DỰNG & CẬP NHẬT TRONG MODULE 10

1. **[backend/api/feedback.py](file:///d:/test%20claude/New%20folder/mlops%20practice/backend/api/feedback.py):** Ẩn danh PII (`anonymize_text`), lưu log phản hồi & suy đoán (`record_feedback`, `record_inference_sample`), thống kê `compute_feedback_stats`, và CLI `--merge` gộp dữ liệu chống trùng.
2. **[backend/api/schemas.py](file:///d:/test%20claude/New%20folder/mlops%20practice/backend/api/schemas.py), [backend/api/observability.py](file:///d:/test%20claude/New%20folder/mlops%20practice/backend/api/observability.py), [backend/api/main.py](file:///d:/test%20claude/New%20folder/mlops%20practice/backend/api/main.py):** Bổ sung `POST /feedback`, `GET /feedback/stats`, Prometheus counter `visent_feedback_total`, và tự ghi log suy đoán ra `PREDICTIONS_FILE`.
3. **[frontend/src/App.tsx](file:///d:/test%20claude/New%20folder/mlops%20practice/frontend/src/App.tsx):** Thêm cụm nút **"Đúng (Chính xác)" / "Sai (Cần sửa nhãn)"** và hiển thị văn bản đã che PII phản hồi từ API.
4. **[ml/src/monitoring/drift.py](file:///d:/test%20claude/New%20folder/mlops%20practice/ml/src/monitoring/drift.py):** Tính Length PSI (Laplace smoothed), OOV Ratio, Label JSD, Feedback Error Rate, sinh HTML/JSON report (kèm `--use-evidently`), mô phỏng `normal` / `shifted`, và `trigger_jenkins_retrain` (hỗ trợ API Token, CookieJar + CSRF Crumb và fallback Build #1).
5. **[pipelines/Jenkinsfile.retrain](file:///d:/test%20claude/New%20folder/mlops%20practice/pipelines/Jenkinsfile.retrain):** Pipeline **7 stage** chạy trên agent `gpu`: `Checkout & Setup` → `DVC Pull` → `Merge Feedback Data` → `Validate Merged Data` → `Retrain & MLflow Log` → `Quality Gate & Promote` → `Verify Live API`.
6. **[docker-compose.app.yml](file:///d:/test%20claude/New%20folder/mlops%20practice/docker-compose.app.yml), [docker-compose.gpu.yml](file:///d:/test%20claude/New%20folder/mlops%20practice/docker-compose.gpu.yml), [docker-compose.data.yml](file:///d:/test%20claude/New%20folder/mlops%20practice/docker-compose.data.yml), [ml/src/tracking.py](file:///d:/test%20claude/New%20folder/mlops%20practice/ml/src/tracking.py):** Chia sẻ volume `visent_logs` dạng read-only cho `visent-jenkins-gpu`, và tối ưu `visent-mlflow` (`--workers 1`, `GUNICORN_CMD_ARGS=--timeout 300`, streaming PUT + retry 3 lần) để đẩy artifact ~500 MB `phobert_onnx.zip` ổn định.
7. **[tests/test_module10.py](file:///d:/test%20claude/New%20folder/mlops%20practice/tests/test_module10.py):** Kiểm thử toàn bộ PII anonymization, feedback API, PSI/JSD/OOV, HTML/JSON report, Evidently hook, Jenkins trigger & các file cấu hình.

---

## PHẦN 3: HƯỚNG DẪN THỰC HÀNH TỪNG BƯỚC

### Bước 1: Dựng lại Web + API và kiểm tra Feedback Loop ẩn danh PII
```powershell
docker compose -p visent-app -f docker-compose.app.yml up -d --build
```
- Mở `http://localhost:8080`, dự đoán một câu có chứa số điện thoại/email mẫu (ví dụ: `"Gọi 0912345678 giao hàng quá chậm"`), bấm **"Sai (Cần sửa nhãn)"** rồi kiểm tra `curl.exe http://localhost:8000/feedback/stats` (hoặc `docker exec visent-api cat /var/log/visent/feedback.jsonl`) để xác nhận PII đã bị che thành `[PHONE]`.

### Bước 2: Tạo Job Jenkins `visent-retrain` và chạy Drift -> Auto-Retrain
1. Trên Jenkins (`http://localhost:8081`), tạo Pipeline job tên `visent-retrain` trỏ `Pipeline script from SCM` về `http://visent-gitea:3000/binh/visent.git`, nhánh `*/develop`, Script Path `pipelines/Jenkinsfile.retrain`.
2. Lấy API Token tại `http://localhost:8081/user/binh/security/` rồi kích hoạt job từ CLI phát hiện Drift:

```powershell
.\.venv\Scripts\python.exe -m ml.src.monitoring.drift `
  --simulate-drift shifted `
  --current reports\sim_shifted.jsonl `
  --trigger-jenkins `
  --jenkins-url http://localhost:8081 `
  --jenkins-job visent-retrain `
  --jenkins-user binh `
  --jenkins-token "<API_TOKEN>"
```
- Mở `reports\drift_report.html` bằng trình duyệt để xem biểu đồ phân bố nhãn và chỉ số Drift.
- Theo dõi 7 stage trên `http://localhost:8081/job/visent-retrain/` xanh toàn bộ từ `Merge Feedback Data` tới `Verify Live API`.

---

## PHẦN 4: KỊCH BẢN "PHÁ THỬ" & BÀI HỌC THỰC TẾ

### 1. Phá thử: Đặt ngưỡng Drift quá nhạy (`0.01`) vs quá lỏng (`0.99`)
```powershell
# Kịch bản A: Ngưỡng quá nhạy (0.01) trên dữ liệu bình thường -> False Positive (Exit code 2)
.\.venv\Scripts\python.exe -m ml.src.monitoring.drift `
  --simulate-drift normal `
  --current reports\sim_normal.jsonl `
  --threshold 0.01 `
  --html-out reports\drift_too_sensitive.html `
  --json-out reports\drift_too_sensitive.json
echo "Exit code: $LASTEXITCODE"

# Kịch bản B: Ngưỡng quá lỏng (0.99) trên dữ liệu lệch nặng -> False Negative (Exit code 0)
.\.venv\Scripts\python.exe -m ml.src.monitoring.drift `
  --simulate-drift shifted `
  --current reports\sim_shifted.jsonl `
  --threshold 0.99 `
  --html-out reports\drift_too_loose.html `
  --json-out reports\drift_too_loose.json
echo "Exit code: $LASTEXITCODE"
```

### 2. Ba lỗi thực tế gặp phải & cách khắc phục trong Module 10
1. **Không kích hoạt được job Jenkins (`HTTP 403` / `HTTP 400`):** Khi dùng **API Token**, Jenkins không cần CSRF Crumb; gửi Crumb không kèm session cookie `JSESSIONID` lại gây `403`, còn job mới chưa chạy Build #1 chưa đăng ký tham số gây `400`. Đã khắc phục trong `trigger_jenkins_retrain` bằng `CookieJar`, gửi Basic Auth trực tiếp cho API Token, tự động fallback sang `/build` khi gặp `400` và thêm gợi ý rõ mã lỗi `401/403/404`.
2. **`http.client.RemoteDisconnected` ở Stage 5 khi đẩy `phobert_onnx.zip` (~500 MB) lên MLflow:** Worker mặc định timeout 30s và client đọc hết file vào RAM (`read_bytes()`). Đã xử lý triệt để bằng `--workers 1` + `GUNICORN_CMD_ARGS=--timeout 300` trên `visent-mlflow` và streaming PUT kèm `Content-Length` + retry 3 lần trong `MlflowTracker.log_artifact`.
3. **PSI bùng nổ giả trên tập giả lập nhỏ:** Do mẫu ít có nhiều bin xác suất bằng `0`, đã thêm Laplace smoothing `(cnt + 1.0) / (total + num_bins)` và đa dạng hóa 12 mẫu độ dài trong `normal_pool`.

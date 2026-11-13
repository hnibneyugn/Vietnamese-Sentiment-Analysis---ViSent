# Hướng dẫn Thực hành & Lý thuyết Chi tiết — Module 1: App ML Tối thiểu (`m1-done`)

---

## PHẦN 1: LÝ THUYẾT CHI TIẾT

### 1.1. Tư duy MLOps: Vì sao bắt đầu bằng TF-IDF + Logistic Regression thay vì PhoBERT?
Một sai lầm phổ biến của người mới làm MLOps là đưa ngay mô hình Deep Learning khổng lồ (như PhoBERT/LLM nặng hàng trăm MB, train mất 15–30 phút) vào ngay từ ngày đầu tiên:
- Khi bạn đang xây dựng đường ống (FastAPI, Docker, Jenkins CI/CD, DVC, MLflow), bạn sẽ phải chạy đi chạy lại pipeline hàng chục lần để sửa lỗi cấu hình.
- Nếu mỗi lần chạy mất 20 phút đợi train model, bạn sẽ mất cả ngày chỉ để sửa 2 lỗi `Jenkinsfile`!
- **Nguyên tắc vàng:** Dùng mô hình **Baseline siêu nhẹ (`TF-IDF + Logistic Regression`)** huấn luyện trong **0.1 giây** nhưng có **cùng giao diện đầu vào/đầu ra** (nhận câu văn bản `str` → trả về `label` + `confidence`). Khi toàn bộ hệ thống tự động hoá từ Module 1 → Module 7 đã chạy trơn tru, đến Module 8 ta chỉ cần thay ruột mô hình sang PhoBERT/ONNX mà không phải đập đi xây lại hạ tầng.

---

### 1.2. Lý thuyết Tiền xử lý Tiếng Việt & Bẫy bảng mã Unicode (`NFC` vs `NFD`)
Trong tiếng Việt trên máy tính tồn tại 2 chuẩn biểu diễn ký tự Unicode trông giống hệt nhau bằng mắt thường nhưng **khác nhau hoàn toàn về mã byte**:
1. **Unicode Dựng sẵn (`NFC` - Normalization Form C):** Chữ `"ả"` là **1 ký tự duy nhất** (`\u1ea3`). Đây là chuẩn khi gõ bằng Unikey kiểu dựng sẵn.
2. **Unicode Tổ hợp (`NFD` - Normalization Form D):** Chữ `"ả"` được ghép từ **2 ký tự rời**: chữ `"a"` (`\u0061`) + dấu hỏi (`\u0309`). Thường xuất hiện khi copy văn bản từ macOS/iOS hoặc một số trang web.

> ⚠️ **Hậu quả nếu không chuẩn hoá `NFC` trong [`ml/src/preprocess.py`](../ml/src/preprocess.py):**
> Từ `"hài lòng"` (NFC) và `"hài lòng"` (NFD) sẽ bị `TfidfVectorizer` coi là **2 từ hoàn toàn khác nhau**! Khi người dùng gửi câu ở dạng NFD lên API, mô hình không khớp được từ vựng đã học và dự đoán sai. Do đó, dòng `unicodedata.normalize("NFC", text)` là bước bắt buộc đầu tiên.

---

### 1.3. Cơ chế Toán học của TF-IDF + Logistic Regression

```mermaid
flowchart LR
    Raw["Cau goc: San pham RAT tot!!!"] -->|preprocess_text| Clean["san pham rat tot"]
    Clean -->|TfidfVectorizer| Vec["Vector TF-IDF 1-2 gram"]
    Vec -->|LogisticRegression| Prob["Xac suat: Pos 0.88, Neg 0.05, Neu 0.07"]
    Prob -->|argmax| Out["label: positive, confidence: 0.88"]
```

1. **`TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)`:**
   - **N-gram `(1, 2)`:** Nếu chỉ tách từ đơn (1-gram: `"không"`, `"tốt"`), mô hình rất dễ nhầm câu *"không tốt"* với câu *"rất tốt"* vì đều có chữ *"tốt"*. Khi dùng `(1, 2)`-gram, mô hình học được cả cụm 2 từ liền nhau (**bigram**: `"không tốt"` vs `"rất tốt"`), giúp phân biệt sắc thái cảm xúc chính xác hơn nhiều.
   - **TF-IDF (Term Frequency – Inverse Document Frequency):** Đánh trọng số cao cho những từ mang tính đặc trưng cảm xúc (`"hài lòng"`, `"thất vọng"`) và hạ trọng số những từ xuất hiện ở mọi câu (`"sản phẩm"`, `"hàng"`).
   - **`sublinear_tf=True`:** Thay tần suất xuất hiện $tf$ bằng $1 + \ln(tf)$ để nếu một người dùng spam chữ `"tốt tốt tốt tốt tốt"`, trọng số của từ `"tốt"` không bị phóng đại gấp 5 lần làm lệch kết quả.
2. **`LogisticRegression` & `predict_proba()`:**
   - Tính tổng có trọng số $z_k = w_k^T x + b_k$ cho 3 lớp (`positive`, `negative`, `neutral`) và đưa qua hàm **Softmax**:
     $$P(y = k \mid x) = \frac{e^{z_k}}{\sum_{j=1}^{3} e^{z_j}}$$
   - Giá trị lớn nhất trong 3 xác suất này chính là **`confidence`** trả về cho người dùng.

---

### 1.4. Kiến trúc FastAPI: `lifespan` & Validation tại Biên API (API Boundary)

1. **Vì sao phải nạp model trong `lifespan` (thay vì nạp bên trong hàm `predict_sentiment`)?**
   - Đọc file `model.joblib` (hoặc sau này là PhoBERT nặng 500MB) từ ổ cứng vào RAM tốn hàng chục đến hàng trăm mili-giây.
   - Nếu viết `joblib.load()` bên trong hàm `@app.post("/predict")`, mỗi khi có 100 người gọi API cùng lúc, server sẽ phải đọc ổ cứng 100 lần và tràn bộ nhớ ngay!
   - Với `@asynccontextmanager async def lifespan(app)`: Mô hình chỉ được nạp **đúng 1 lần duy nhất khi server khởi động** và lưu vào `app.state.model` để tái sử dụng cho hàng triệu request với tốc độ mili-giây.
2. **Tại sao phải chặn dữ liệu xấu ngay tại biên API (`PredictRequest`)?**
   - **Chống "Dự đoán ma" (Silent Wrong Prediction):** Nếu chuỗi `"   !!! @@@   "` lọt qua biên API, `preprocess_text()` sẽ lọc hết ký tự đặc biệt và trả về chuỗi rỗng `""`. Lúc này vector TF-IDF toàn số $0$ ($x = \vec{0}$), nhưng phương trình Logistic Regression $z_k = w_k^T \cdot \vec{0} + b_k = b_k$ vẫn tính ra xác suất dựa trên hệ số chặn $b_k$ và trả về nhãn cảm xúc giả tạo!
   - **Phân tách mã lỗi HTTP chuẩn mực:**
     - `422 Unprocessable Entity`: Lỗi do Client gửi dữ liệu sai quy cách (chuỗi rỗng, quá 2000 ký tự, dư trường lạ).
     - `503 Service Unavailable`: Server đang sống nhưng chưa nạp được file mô hình (`model_loaded=False`).
     - `500 Internal Server Error`: Lỗi bất ngờ trong code hệ thống.

---

## PHẦN 2: CÁC FILE LIÊN QUAN TRONG REPO
- [`data/raw/reviews_sample.csv`](../data/raw/reviews_sample.csv): Tập dữ liệu mẫu 30 câu đánh giá tiếng Việt.
- [`ml/src/preprocess.py`](../ml/src/preprocess.py): Hàm chuẩn hoá văn bản tiếng Việt.
- [`ml/src/models/train.py`](../ml/src/models/train.py): Huấn luyện pipeline `TfidfVectorizer` + `LogisticRegression` và lưu `models/model.joblib`.
- [`backend/api/schemas.py`](../backend/api/schemas.py): Các schema Pydantic kiểm soát chặt dữ liệu đầu vào/đầu ra.
- [`backend/api/main.py`](../backend/api/main.py): Ứng dụng FastAPI (`/health` và `/predict`).
- [`tests/test_module1.py`](../tests/test_module1.py): Bộ kiểm thử tự động bao phủ cả happy path và error path.

---

## PHẦN 3: CÁC BƯỚC THỰC HÀNH CHUẨN

### Bước 1: Tạo môi trường ảo, cài thư viện & huấn luyện model
```powershell
uv venv .venv
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
.\.venv\Scripts\python.exe -m ml.src.models.train
```

### Bước 2: Khởi chạy FastAPI Server
```powershell
.\.venv\Scripts\uvicorn.exe backend.api.main:app --reload --port 8000
```

### Bước 3: Gọi thử API trên PowerShell
```powershell
curl.exe http://localhost:8000/health
curl.exe --% -i -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d "{\"text\": \"Sản phẩm đóng gói cẩn thận, giao hàng siêu nhanh!\"}"
```

---

## PHẦN 4: KỊCH BẢN "PHÁ THỬ" & BÀI HỌC THỰC TẾ
1. **Gửi chuỗi chỉ toàn ký tự đặc biệt (`"   !!! @@@   "`):**
   ```powershell
   curl.exe --% -i -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d "{\"text\": \"   !!! @@@   \"}"
   ```
   → Validator `validate_meaningful_text` gọi `preprocess_text()` kiểm tra trước và trả về ngay `422 Unprocessable Entity`.
2. **Gửi chuỗi 1 triệu ký tự hoặc trường lạ (`"hack": 1`):**
   ```powershell
   curl.exe --% -i -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d "{\"text\": \"Tot\", \"hack\": 1}"
   ```
   → Bị chặn bởi `max_length=2000` và `ConfigDict(extra="forbid")`.
3. **Bẫy ký tự `@` trên Windows PowerShell:**
   - Trong PowerShell, `@` bên trong dấu ngoặc kép `"..."` được hiểu là toán tử mảng/splatting nên gây lỗi `Unrecognized token in source text`. Sử dụng toán tử `--%` (stop-parsing) sau `curl.exe` giúp truyền nguyên vẹn chuỗi JSON.

---

## PHẦN 5: LỆNH CHỐT TAG
```powershell
git add .
git commit -m "feat(m1): complete minimal ML app with TF-IDF, FastAPI, Pydantic validation and tests"
git tag m1-done
```

# Nhật ký học tập — ViSent MLOps (`docs/journal.md`)

> Quy tắc: Cuối mỗi module, dành **15 phút** ghi tối thiểu 5 dòng về những gì đã làm, lỗi thực tế gặp phải (đặc biệt ở bước **Phá thử**), và câu trả lời cho phần **Tự kiểm tra** trước khi đánh tag `git tag m<số>-done`.

---

## Module 0 – Môi trường – 2026-11-04
- **Học được:**
  - Sự khác biệt giữa Docker Image (khuôn mẫu bất biến theo layer), Container (tiến trình đang chạy có lớp đọc-ghi tạm thời), và Volume (vùng lưu trữ bền vững nằm ngoài vòng đời container).
  - Cách WSL2 chia sẻ nhân Linux và chuyển tiếp GPU NVIDIA từ Windows Host vào container thông qua NVIDIA Container Toolkit.
- **Lỗi gặp phải & nguyên nhân:**
  - *(Ghi lại khi bạn thử tắt Docker Desktop rồi chạy `doctor.py`, hoặc khi hạ RAM `.wslconfig` xuống quá thấp)*
- **Trả lời câu hỏi Tự kiểm tra:**
  - *Image khác container ở điểm nào?* -> image là một bộ cấu hình được thiết kế sẵn còn container là một nơi để chứa những cái image đó
  - *Dữ liệu trong container mất khi nào?* -> dữ liệu trong coontainer mất khi container bị xóa
- **Điều còn chưa hiểu (hỏi lại sau):**
  - ...
- **Thời gian thực tế:** 0,5 giờ

---

## Module 1 – App ML tối thiểu – 2026-11-08
- **Học được:**
  - Xây dựng pipeline ML cơ bản gồm tiền xử lý tiếng Việt (`NFC`, chữ thường, lọc ký tự đặc biệt) + `TfidfVectorizer` + `LogisticRegression` và đóng gói bằng `joblib`.
  - Phục vụ mô hình qua FastAPI (`/health`, `/predict`) kết hợp kiểm tra dữ liệu đầu vào chặt chẽ bằng Pydantic (`min_length`, `max_length`, `extra="forbid"`, `@field_validator`).
- **Lỗi gặp phải & nguyên nhân:**
  - Khi chạy `curl.exe` trên Windows PowerShell với dấu `"..."` chứa ký tự `@` (`!!! @@@`), PowerShell hiểu nhầm `@` là toán tử splatting và làm vỡ cú pháp JSON gây lỗi `422` hoặc `ParserError`. Khắc phục bằng toán tử `--%` của PowerShell hoặc `Invoke-RestMethod`.
  - Plugin `anyio` của pytest gây treo trên Windows sandbox khi mở socket loopback; khắc phục bằng cờ `-p no:anyio` và tách hàm `initialize_app_state`.
- **Trả lời câu hỏi Tự kiểm tra:**
  - *Vì sao nên validate đầu vào ngay tại biên API?* ->
    1. **Tránh dự đoán rác (Garbage In, Garbage Out):** Chuỗi rỗng hoặc toàn ký tự `!!! @@@` sau khi lọc sẽ thành vector toàn số `0`, khiến model trả về một nhãn ngẫu nhiên với confidence ảo.
    2. **Bảo vệ tài nguyên & chống DoS (Fail-fast):** Chặn chuỗi 1 triệu ký tự ngay ở tầng HTTP/Pydantic giúp tránh tốn RAM/CPU (hoặc tràn VRAM với PhoBERT ở Module 8).
    3. **Phân tách trách nhiệm & mã lỗi rõ ràng:** Trả về đúng mã `422 Unprocessable Entity` (lỗi từ phía client gửi sai) thay vì để lọt vào `model.predict_proba()` gây crash `500 Internal Server Error`.
- **Điều còn chưa hiểu (hỏi lại sau):**
  - Cách đóng gói toàn bộ môi trường Python + FastAPI + Frontend vào Docker container mà không nhúng cứng file model vào image (sẽ học ở Module 2).
- **Thời gian thực tế:** 2.5 giờ

---

## Module 2 – Container hoá – 2026-11-09
- **Học được:**
  - Tách dự án thành 2 thư mục rõ ràng `backend/` (FastAPI) và `frontend/` (React + TypeScript + Nginx Gateway).
  - Viết `Dockerfile.api` và `Dockerfile.web` theo kiến trúc **Multi-stage build**, chạy bằng quyền **non-root** (`appuser` / `nginx-unprivileged`), có `HEALTHCHECK`, và nạp `model.joblib` qua Read-Only Volume (`./models:/app/models:ro`) thay vì nhúng cứng vào image.
  - Qua 2 thử nghiệm Layer Cache: đặt `COPY package.json` + `RUN npm install` trước `COPY frontend/ ./` giúp tận dụng `CACHED` khi chỉ sửa code giao diện (`App.tsx`); ngược lại nếu đảo thứ tự `COPY` lên trước sẽ làm vỡ cache và bắt chạy lại `npm install` mỗi lần sửa code.
- **Lỗi gặp phải & nguyên nhân:**
  - Ở `Dockerfile.api`: gõ nhầm tên user `appsuer` thay vì `appuser` khiến `docker run` báo lỗi `unable to find user appsuer: no matching entries in passwd file`, và gõ nhầm `model.jiblib` / `./model`.
  - Ở `Dockerfile.web`: truyền `--retries=3s` thay vì số nguyên `--retries=3` gây lỗi `strconv.ParseInt: parsing "3s": invalid syntax`, và thiếu một dấu `/` trong `http://127.0.0.1:8080/`.
- **Trả lời câu hỏi Tự kiểm tra:**
  - *Vì sao tag `latest` nguy hiểm?* -> Vì `:latest` là nhãn động (mutable) bị ghi đè liên tục: không thể biết chính xác container trên Production đang chạy commit nào để giám sát/debug, hai máy chủ kéo `:latest` ở hai thời điểm khác nhau có thể chạy hai bản code khác nhau, và không thể rollback nhanh về bản trước đó khi deploy lỗi.
  - *Multi-stage giúp gì cho kích thước và bảo mật của image?* ->
    1. **Giảm mạnh kích thước image:** Bỏ lại toàn bộ công cụ biên dịch nặng nề (`node_modules` ~200MB, trình biên dịch TypeScript, `pip` cache, `gcc`) ở stage `builder`, chỉ copy thành phẩm (`dist/` nặng vài trăm KB hoặc `/opt/venv`) sang stage `runtime`.
    2. **Tăng cường bảo mật (Giảm bề mặt tấn công - Attack Surface):** Image `runtime` càng ít công cụ thừa (không có `npm`, `pip`, trình biên dịch) thì khi kẻ tấn công khai thác lỗ hổng sẽ càng có ít công cụ để tải mã độc hoặc leo thang đặc quyền, đồng thời giảm số lượng lỗ hổng CVE khi quét bằng Trivy (Module 11).
    3. **Tách bạch các bước (Modular):** Giúp dễ dàng quan sát lỗi xảy ra ở bước cài thư viện/build hay ở bước cấu hình runtime.
- **Điều còn chưa hiểu (hỏi lại sau):**
  - Cách tự động hoá việc chạy lint, pytest và `docker build` mỗi khi push code bằng Jenkins CI (sẽ học ở Module 3).
- **Thời gian thực tế:** 2.0 giờ

---

## Module 3 – CI đầu tiên với Jenkins – 2026-11-10
- **Học được:**
  - Dựng Jenkins LTS bằng Docker Compose (`Dockerfile.jenkins` + `docker-compose.ci.yml`) với named volume `jenkins_home` bền vững và tích hợp Docker CLI (`COPY --from=docker:cli`) để thực thi Docker-outside-of-Docker qua `/var/run/docker.sock`.
  - Viết Declarative Pipeline (`pipelines/Jenkinsfile`) gồm 4 stage: `Checkout` → `Setup & Lint` (`ruff`) → `Test & Coverage` (`pytest --cov-fail-under=90` + xuất `reports/junit.xml`) → `Build Docker Images`.
- **Lỗi gặp phải & nguyên nhân:**
  - Lỗi `EXE002 The file is executable but no shebang is present`: Khi mount thư mục từ ổ đĩa NTFS của Windows vào container Linux, mọi file đều mang quyền `0777` (`+x`). Khắc phục bằng lệnh `find ... -exec chmod 644 {} +` ở stage `Checkout`.
  - Lỗi `ModuleNotFoundError: No module named 'ml'` ở Stage 4: Mỗi khối `sh` trong Jenkins chạy một subshell mới nên `export PYTHONPATH="."` ở Stage 3 không truyền sang Stage 4. Khắc phục bằng cách khai báo `PYTHONPATH = "${WORKSPACE}"` trong khối `environment {}` toàn cục và chạy `python -m ml.src.models.train`.
  - Lỗi `docker: not found`: Gói `apt` trên Debian 13 tách riêng CLI; khắc phục triệt để bằng cách copy binary từ image `docker:cli`.
- **Trả lời câu hỏi Tự kiểm tra:**
  - *Pipeline as Code (`Jenkinsfile` trong Git) có lợi gì so với cấu hình bằng giao diện Web?* ->
    1. **Tự động hoá theo nhánh & sự kiện Git:** Đi kèm với code trong mọi nhánh/PR, khi push lên Git sẽ tự động chạy đúng quy trình CI tương ứng với phiên bản code đó.
    2. **Quản lý phiên bản, Code Review & Khôi phục dễ dàng:** Mọi thay đổi trong pipeline đều có lịch sử `git commit`, được đồng nghiệp review qua Pull Request, có thể `git revert` nếu sửa sai, và không sợ mất cấu hình khi cài lại máy chủ Jenkins.
  - *Vì sao nên chạy build/test/train nặng trên Agent (Worker) thay vì trên Jenkins Controller?* ->
    1. **Giảm tải & chống treo máy chủ điều phối (Đúng như suy nghĩ của bạn):** Controller giữ nhiệm vụ quản lý giao diện Web, lập lịch job và lưu trữ trạng thái. Nếu chạy `docker build` hoặc train model nặng ngay trên Controller làm满 100% CPU/RAM hoặc đầy ổ cứng, toàn bộ hệ thống Jenkins sẽ bị đơ.
    2. **Bảo mật (Cô lập quyền hạn):** Controller giữ toàn bộ mật khẩu/khoá bí mật (`jenkins_home/secrets`). Nếu cho phép code từ các nhánh bất kỳ chạy lệnh shell trực tiếp trên Controller, một đoạn script độc hại hoặc lệnh `rm -rf` nhầm có thể phá hỏng hoặc đánh cắp toàn bộ dữ liệu của Controller.
    3. **Chuyên biệt hoá phần cứng (Sẽ dùng ở Module 8):** Controller chỉ cần máy CPU nhẹ, trong khi Agent có thể là máy gắn **GPU RTX 4060** (nhãn `agent { label 'gpu' }`) chuyên để fine-tune PhoBERT!
- **Điều còn chưa hiểu (hỏi lại sau):**
  - Làm sao để khi `git push` lên Git server thì Jenkins tự động nhận diện và chạy mà không cần bấm nút **Build Now** (sẽ giải quyết bằng Gitea + Webhook ở Module 4).
- **Thời gian thực tế:** 1.5 giờ

---

## Module 4 – CD: Registry, Gitea, Webhook – 2026-11-12
- **Học được:**
  - Dựng Gitea Server (`gitea/gitea:1.22` ở cổng `3000`) và Local Docker Registry (`registry:2` ở cổng `5000`) trên cùng mạng Docker `visent-net` với Jenkins.
  - Cấu hình Jenkins Credentials (`registry-creds`), Multibranch Pipeline (`visent-cd`) và nối Webhook từ Gitea (`http://visent-jenkins:8080/multibranch-webhook-trigger/invoke?token=...`) để mỗi khi `git push gitea develop` là pipeline tự động kích hoạt.
  - Nâng cấp `Jenkinsfile` lên 7 stage hoàn chỉnh: gắn tag Docker image theo mã `Git Short SHA`, đẩy lên Registry, nạp model vào Named Volume `visent_models`, deploy Staging và bắn Smoke Test kiểm tra `/health` + `/predict`.
  - Viết script `scripts/rollback.sh` để khôi phục nhanh về tag Git SHA của commit liền trước (`HEAD~1`).
- **Lỗi gặp phải & nguyên nhân:**
  - Lỗi YAML `additional properties 'gitea', 'registry' not allowed` trong `docker-compose.ci.yml` do khối `gitea` và `registry` chưa thụt lề vào trong `services:`, kèm gõ nhầm `getea`, `contain_name` và thiếu dấu gạch dưới kép trong `GITEA__webhook__ALLOWED_HOST_LIST=*`.
  - Lỗi `Conflict. The container name "/visent-api" is already in use` ở Stage 6: do container `visent-api` khởi tạo từ Windows ở Module 2 khác tên project Compose với Jenkins. Khắc phục bằng cờ `-p visent-app` và dọn container cũ trước khi `up -d`.
- **Trả lời câu hỏi Tự kiểm tra:**
  - *Deploy và Release khác nhau thế nào?* ->
    1. **Deployment (Triển khai - Kỹ thuật):** Là hành động đưa phiên bản code/model mới lên hạ tầng máy chủ (ví dụ chạy container trên Staging hoặc đưa một model ở chế độ ẩn/shadow lên Production để kiểm tra lỗi còn tồn đọng hay không). Lúc này người dùng cuối có thể chưa nhìn thấy hoặc chưa dùng phiên bản đó.
    2. **Release (Phát hành - Nghiệp vụ/Người dùng):** Là thời điểm điều hướng lưu lượng truy cập thật (traffic) của người dùng cuối sang phiên bản đã được kiểm chứng tốt nhất và ít lỗi nhất đó (ví dụ qua Gateway, Feature Flag, hoặc chuyển alias `Production` trong Model Registry ở Module 7).
  - *Vì sao bắt buộc phải có Smoke Test ngay sau khi Deploy dù trước đó đã qua Lint & Unit Test?* ->
    - Vì Lint và Unit Test chỉ kiểm tra cú pháp và từng hàm Python riêng lẻ trong môi trường giả lập (mock/`tmp_path`). Chúng không thể phát hiện các lỗi cấu hình hạ tầng khi ghép toàn bộ hệ thống lại với nhau như: sai biến môi trường `MODEL_PATH` trong `Dockerfile`, quên gắn Volume chứa model, lỗi phân quyền file trong container, hoặc Nginx cấu hình sai cổng proxy tới `api:8000`. Smoke Test gọi trực tiếp vào hệ thống vừa dựng lên để xác nhận toàn bộ luồng từ Gateway → API → Model hoạt động thật.
- **Điều còn chưa hiểu (hỏi lại sau):**
  - Cách quản lý phiên bản cho các tập dữ liệu huấn luyện lớn và file model mà không đẩy trực tiếp vào Git (sẽ giải quyết bằng DVC + MinIO ở Module 5).
- **Thời gian thực tế:** 2.0 giờ

---

## Module 5 – Version dữ liệu với DVC – 2026-11-13
- **Học được:**
  - Dựng kho lưu trữ đối tượng chuẩn S3 nội bộ bằng `pgsty/silo` và `pgsty/mc` (`docker-compose.data.yml`), tự động khởi tạo 2 bucket `visent-dvc` và `visent-mlflow`.
  - Khởi tạo DVC (`dvc init`), chuyển `data/raw/reviews_sample.csv` sang DVC quản lý (`reviews_sample.csv.dvc`), cấu hình remote S3 trỏ về MinIO (tách thông tin nhạy cảm vào `.dvc/config.local` bằng cờ `--local`) và đẩy dữ liệu bằng `dvc push`.
  - Thiết kế pipeline 3 chặng (`prepare` → `train` → `evaluate`) trong `dvc.yaml` kết hợp `params.yaml`. Thực nghiệm xoá dữ liệu và khôi phục bằng `dvc pull`, cũng như thay đổi tham số `train.c_value` để thấy DVC tự động bỏ qua stage `prepare` không thay đổi (`Stage 'prepare' didn't change, skipping`).
- **Lỗi gặp phải & nguyên nhân:**
  - Lỗi `pull access denied for minio/mc` và `minio/minio`: Do phía MinIO đã gỡ bỏ các image Community Edition trên Docker Hub; khắc phục bằng cách chuyển sang bộ image mã nguồn mở tương thích 100% là `pgsty/silo:latest` và `pgsty/mc:latest`.
  - Lỗi `mcli: command not found` trong `visent-minio-init`: Do binary bên trong container `pgsty/mc` giữ nguyên tên là `mc`; đổi thành `mc` thì tạo bucket thành công ngay.
- **Trả lời câu hỏi Tự kiểm tra:**
  - *`dvc.lock` lưu gì?* -> Lưu trạng thái chụp nhanh (snapshot) của toàn bộ các stage (`prepare` → `train` → `evaluate`), bao gồm: câu lệnh thực thi (`cmd`), giá trị cụ thể của từng siêu tham số (`params`), và quan trọng nhất là **mã băm `md5` + kích thước (`size`)** của tất cả các file đầu vào (`deps`: dữ liệu + code) lẫn file đầu ra (`outs`: `train.csv`, `test.csv`, `model.joblib`, `eval_metrics.json`).
  - *Vì sao nó giúp tái lập thí nghiệm?* ->
    1. **Liên kết chặt chẽ Git Commit ↔ Phiên bản Dữ liệu/Model trên Bucket (Đúng như bạn nêu):** Mỗi mã `md5` trong `dvc.lock` chính là địa chỉ định danh duy nhất của file đó nằm trong bucket `visent-dvc` trên MinIO (`storage/files/md5/...`). Khi `git checkout <commit_cũ>` kèm `dvc checkout` (hoặc `dvc pull`), DVC nhìn vào mã `md5` trong `dvc.lock` của commit đó để kéo đúng bộ dữ liệu `train.csv`, `test.csv` và `model.joblib` của thời điểm đó về.
    2. **Phát hiện sự thay đổi theo DAG (Caching thông minh):** Khi chạy `dvc repro`, DVC so sánh mã `md5` hiện tại của code/data/params với mã `md5` trong `dvc.lock`. Stage nào không đổi mã `md5` sẽ được bỏ qua ngay, giúp tiết kiệm hàng giờ huấn luyện lại không cần thiết.
- **Điều còn chưa hiểu (hỏi lại sau):**
  - Khi chạy thử nghiệm 10 lần với 10 bộ siêu tham số khác nhau, làm sao để nhìn thấy biểu đồ so sánh trực quan tất cả các lần chạy trên giao diện Web (sẽ giải quyết bằng MLflow Tracking ở Module 6).
- **Thời gian thực tế:** 1.5 giờ

---

## Module 6 – Theo dõi thí nghiệm với MLflow – 2026-11-14
- **Học được:**
  - Thiết kế hạ tầng MLflow Tracking Server tách biệt **Backend Store** (`postgres:16-alpine` lưu bảng `experiments`, `runs`, `params`, `metrics`, `tags`) và **Artifact Store** (`MinIO` bucket `visent-mlflow` lưu `model.joblib`, `confusion_matrix.json`) thông qua cơ chế `--serve-artifacts` (Artifact Proxy).
  - Xây dựng `ml/src/tracking.py` giao tiếp với MLflow REST API 2.0, tích hợp vào `ml/src/models/train.py` kèm tính toán ma trận nhầm lẫn (`metrics/confusion_matrix.json`) và tự động trích xuất mã băm dữ liệu `dvc_data_md5` từ `dvc.lock`.
  - Chạy loạt 9 thực nghiệm với `scripts/run_experiments.py` và trực quan hoá mối tương quan giữa `c_value`, `max_features`, `ngram_max` với độ chính xác bằng biểu đồ **Parallel Coordinates Plot** trên MLflow UI.
- **Lỗi gặp phải & nguyên nhân:**
  - Container `visent-mlflow` khởi động xong bị restart liên tục với lỗi `ModuleNotFoundError: No module named 'psycopg'`: Do MLflow 3.x + SQLAlchemy 2.x ưu tiên sử dụng driver `psycopg` (v3) khi gặp chuỗi kết nối `postgresql://`, trong khi image ban đầu chỉ cài `psycopg2-binary`. Khắc phục bằng cách cài thêm `"psycopg[binary]>=3.2.0"` vào `Dockerfile.mlflow` và chỉ định rõ `postgresql+psycopg://...`.
  - Giao diện MLflow 3.18 mặc định mở ở chế độ `GenAI` (hiển thị `Traces`, `Prompts` trống): Chỉ cần chuyển công tắc `[ GenAI | Model training ]` ở góc trên cùng bên trái sang **Model training** để hiển thị đầy đủ bảng Runs và biểu đồ so sánh.
- **Trả lời câu hỏi Tự kiểm tra:**
  - *Vì sao cần log cả phiên bản dữ liệu (hash DVC `dvc_data_md5`) vào mỗi Run trên MLflow?* ->
    1. **Truy vết & Kiểm soát chất lượng (Đúng như bạn nêu):** Giúp biết chính xác mô hình của Run đó được huấn luyện trên phiên bản dữ liệu nào. Khi chất lượng mô hình tăng hoặc giảm đột ngột giữa các lần chạy, ta phân biệt được ngay nguyên nhân là do đổi siêu tham số (`c_value`, `ngram_max`) hay do tập dữ liệu huấn luyện đã thay đổi.
    2. **Đảm bảo tính tái lập 100% (Reproducibility Triad):** Một bộ siêu tham số chỉ cho ra đúng kết quả cũ khi chạy trên đúng phiên bản code (`git commit`), đúng hạt giống ngẫu nhiên (`random_state=42`) và đúng phiên bản dữ liệu (`dvc_data_md5`). Có mã MD5 trong MLflow Run, ta có thể đối chiếu ngược lại `dvc.lock` / MinIO để kéo đúng tập dữ liệu đó về tái tạo lại mô hình bất kỳ lúc nào.
- **Điều còn chưa hiểu (hỏi lại sau):**
  - Sau khi chọn được Run tốt nhất trên MLflow Tracking, làm sao để tự động đăng ký mô hình đó vào **Model Registry**, kiểm định qua cổng chất lượng (Quality Gate), chuyển trạng thái `Staging` → `Production` và để FastAPI tự nạp mô hình Production mà không cần build lại Docker image (sẽ học ở Module 7).
- **Thời gian thực tế:** 1.5 giờ

---

## Module 7 – Pipeline huấn luyện tự động + Model Registry – 2026-11-20
- **Học được:**
  - Thiết kế pipeline **Continuous Training (CT)** (`pipelines/Jenkinsfile.train`) gồm 6 giai đoạn tự động: kéo dữ liệu DVC từ MinIO → kiểm định chất lượng dữ liệu (`ml/src/data/validate.py`) → tái huấn luyện (`dvc repro`) và log MLflow → đánh giá **Quality Gate** (`scripts/promote_model.py`) → đưa lên `@staging` chạy Smoke Test → gán alias `@production` và gọi `POST /model/reload` để API cập nhật nóng.
  - Quản lý vòng đời mô hình trong MLflow 3.x qua **Registered Model Aliases** (`@staging`, `@production`) và nâng cấp FastAPI (`backend/api/main.py`) nạp model động qua HTTP Artifact Proxy, phân biệt `/health` (Liveness `200 degraded`) với `/ready` (Readiness `503 Service Unavailable`).
  - Mở rộng tập dữ liệu [data/raw/reviews_sample.csv](file:///d:/test%20claude/New%20folder/mlops%20practice/data/raw/reviews_sample.csv) từ 30 lên 90 mẫu cân bằng (30 mẫu/lớp) giúp điểm đánh giá trung thực trên tập test nhảy từ `0.2667` lên `0.8857` (`accuracy = 0.8889`).
- **Lỗi gặp phải & nguyên nhân:**
  - *MLflow 3.18 trả HTTP 400 `INVALID_PARAMETER_VALUE` khi alias chưa tồn tại:* Khi Registered Model đã có nhưng chưa gán alias `staging`, REST API trả `400` kèm `"not found"` thay vì `404`. Khắc phục bằng cách bắt thêm `"not found"` trong `MlflowTracker.get_model_version_by_alias()`.
  - *Jenkins Build #1 để rỗng biến `parameters {}`:* Lần chạy đầu tiên của job mới tạo chỉ đăng ký định nghĩa tham số nên `${MIN_F1_THRESHOLD}` bị rỗng khiến `promote_model.py` lỗi parse `float`. Khắc phục bằng fallback POSIX shell `${VAR:-default}` trong `pipelines/Jenkinsfile.train`.
  - *Hiện tượng Data Leakage tạo mốc `1.0000` ảo:* Bản train thử trên đủ 90 mẫu bị lẫn tập test nên đạt `F1=1.0000`, khiến Quality Gate từ chối bản Version 3 trung thực (`F1=0.8857 < 1.0000`, `exit code 2`) đúng như thiết kế. Đã promote thủ công Version 3 làm chuẩn `@production`, sau đó Jenkins tự động lên Version 4 xanh đủ 6/6 stage và API tự chuyển sang Version 4 không cần `docker build`.
- **Trả lời câu hỏi Tự kiểm tra:**
  - *Vì sao nên tách vòng đời mô hình (Model Lifecycle) khỏi vòng đời mã nguồn (Code Lifecycle)?* ->
    - *(Đúng như bạn nêu)* Hai thành phần này có cách phát triển, kiểm thử, triển khai và quản lý phiên bản hoàn toàn khác nhau: **Code** thay đổi theo tính năng phần mềm, được quản lý bằng Git + kiểm thử bằng `ruff`/`pytest` + đóng gói vào Docker Image; còn **Model** thay đổi liên tục theo dữ liệu mới/siêu tham số, được quản lý bằng DVC + MLflow Registry và kiểm thử bằng Quality Gate + tập test thực tế. Tách riêng giúp nâng cấp hoặc rollback mô hình trong vài giây mà không phải rebuild lại Docker image của API.
  - *Ngoài F1, Quality Gate thực tế nên dựa thêm trên những chỉ số/tiêu chí nào?* ->
    1. **Độ trễ suy luận (Inference Latency p95/p99):** Chặn mô hình quá chậm vượt SLA.
    2. **Per-class Recall/Precision & Slice Metrics:** Tránh tình trạng F1 trung bình cao nhưng riêng lớp quan trọng (ví dụ `negative` khiếu nại) lại bị tụt Recall.
    3. **Smoke Test hành vi & tổng xác suất:** Đảm bảo artifact không hỏng và các mẫu chuẩn (Golden Cases) dự đoán đúng.
    4. **Kích thước model & RAM/VRAM:** Đảm bảo nạp nóng không gây tràn bộ nhớ container.
    5. **Độ hiệu chỉnh xác suất (Calibration / Log-loss) & Phân bố nhãn dự đoán.**
- **Điều còn chưa hiểu (hỏi lại sau):**
  - Cách thay thế mô hình baseline TF-IDF + Logistic Regression hiện tại bằng mô hình ngôn ngữ sâu **PhoBERT** chạy trên GPU RTX 4060, xuất sang định dạng **ONNX** tối ưu tốc độ mà vẫn cắm trơn tru vào cùng pipeline CT và Model Registry ở Module 7 (sẽ học ở Module 8).
- **Thời gian thực tế:** 2.0 giờ

---

## Module 8 – Nâng cấp lên PhoBERT + ONNX + GPU – 2026-11-28
- **Học được:**
  - Thiết kế quy trình fine-tune **PhoBERT (`vinai/phobert-base-v2`)** tối ưu vừa gọn trong **8GB VRAM** của RTX 4060 Laptop GPU bằng **`fp16` (`torch.amp.autocast` + `GradScaler`)**, **`batch_size = 8` + `grad_accum_steps = 4`** (`effective_batch = 32`), và **`max_len = 128`**.
  - Dựng **Jenkins GPU Inbound Agent** (`Dockerfile.gpu-agent`, `docker-compose.gpu.yml`) gắn nhãn `gpu` chạy `pytorch:2.5.1-cuda12.4-cudnn9-runtime` tách biệt khỏi Jenkins Controller CPU, cắm thẳng vào cùng pipeline CT `pipelines/Jenkinsfile.train` ở Module 7.
  - Xuất mô hình PyTorch sang **ONNX (`model.onnx`)** đóng gói thành `phobert_onnx.zip` và nâng cấp `visent-api` chỉ dùng **ONNX Runtime (`onnxruntime`)** nhẹ nhàng, tương thích ngược cả `model.joblib` lẫn `phobert_onnx.zip`.
  - Số đo "Phá thử" thực tế trên **RTX 4060 Laptop GPU**:
    - Ngưỡng Peak VRAM (`max_len=128`, `fp16`): `bs=8` (`1,119 MB`) → `bs=64` (`3,883 MB`) → `bs=128` (`7,038 MB`, sát trần 8GB vật lý) → `bs=256` (`13,367 MB`, vượt 8GB vật lý phải mượn Shared GPU Memory của Windows WDDM).
    - Tốc độ suy luận: **ONNX Runtime CPU (`45.82 ms` / `31.60 ms`) nhanh gấp `2.73x` PyTorch CPU (`124.86 ms`)** với sai số xác suất `max_prob_diff = 0.0` (khớp nhãn 100%).
- **Lỗi gặp phải & nguyên nhân:**
  - *Lỗi `RuntimeError: operator torchvision::nms does not exist`:* Khi cài `transformers 5.x` lên base image `pytorch:2.5.1`, `transformers/image_utils.py` kéo `torchvision` không tương thích ABI. Khắc phục bằng cách ghim `transformers>=4.44.0,<5.0.0` và gỡ `torchvision`/`torchaudio` không sử dụng trong `Dockerfile.gpu-agent`.
  - *Lỗi `ModuleNotFoundError: No module named 'onnxscript'`:* Bản PyTorch mới bật mặc định `dynamo=True` ở `torch.onnx.export()`. Khắc phục bằng cách tự động truyền `dynamo=False` trong `ml/src/models/export_onnx.py` (kèm tăng timeout upload/download artifact lên `300s` cho gói `phobert_onnx.zip` ~450MB và `epochs=15`, `lr=5e-5` để hội tụ tốt).
  - *Lỗi hiển thị ký tự tiếng Việt trong Jenkins console:* Khắc phục bằng `LANG=C.UTF-8` và `LC_ALL=C.UTF-8` trong `Dockerfile.gpu-agent`.
- **Trả lời câu hỏi Tự kiểm tra:**
  - *Vì sao serving thường dùng ONNX thay vì PyTorch nguyên bản?* ->
    1. **Image siêu nhẹ & giảm bề mặt bảo mật:** Container serving chỉ cần `onnxruntime` (~50MB) thay vì mang cả PyTorch (~2.5GB+).
    2. **Nhanh hơn nhờ tối ưu đồ thị tĩnh:** ONNX gộp phép toán (*Operator Fusion*, *Constant Folding*) và bỏ hoàn toàn bộ máy `autograd`, giúp chạy CPU nhanh gấp ~2.73x PyTorch CPU mà vẫn giữ nguyên độ chính xác (`max_prob_diff = 0.0`).
    3. **Độc lập framework & đa ngôn ngữ:** Dễ dàng chạy từ Python, C++, Go, Rust hoặc đẩy sang TensorRT/Edge.
  - *Đánh đổi giữa độ chính xác và độ trễ/tài nguyên khi nâng cấp lên PhoBERT là gì?* ->
    - **Được:** Hiểu ngữ cảnh tiếng Việt hai chiều sâu sắc hơn hẳn TF-IDF.
    - **Mất:** Artifact nặng lên hàng nghìn lần (~30KB → ~450MB), cần GPU để fine-tune, độ trễ suy luận trên CPU cao hơn (`~31–45 ms` vs `<5 ms` của TF-IDF), và với request đơn lẻ (`batch=1`) không nên dùng GPU trực tiếp vì chi phí khởi tạo/truyền PCIe (`488.38 ms` cold-start) còn chậm hơn ONNX CPU.
- **Điều còn chưa hiểu (hỏi lại sau):**
  - Cách gắn các bộ đo trực tiếp vào FastAPI (`/metrics`) để theo dõi lưu lượng RPS, độ trễ `p95`, tỉ lệ lỗi và gom toàn bộ log tập trung bằng **Prometheus + Grafana + Loki + k6** (sẽ học ở Module 9).
- **Thời gian thực tế:** 2.5 giờ

---

## Module 9 – Giám sát – 2026-11-29
- **Học được:**
  - Phân biệt rõ **Metrics** (Prometheus đo tổng hợp theo chuỗi thời gian, bắn Alert), **Logs** (Promtail → Loki lưu sự kiện JSON từng request để điều tra lỗi) và **Traces** (dùng `X-Request-ID` nối xuyên request từ client tới log).
  - Bốn tín hiệu vàng (**Traffic**, **Latency**, **Errors**, **Saturation**) cùng 2 chỉ số riêng cho ML (`visent_predictions_total` theo nhãn và `visent_prediction_confidence_bucket`).
  - Tự triển khai chuẩn **Prometheus 0.0.4** (`backend/api/observability.py`), `observability_middleware` (tự động bỏ qua `/metrics`), volume log chung `visent_logs` và dựng stack **Prometheus + Alert Rules + Loki + Promtail + Grafana** (`http://localhost:3001`) tự động provision datasource & dashboard 6 panel.
  - Chạy kịch bản tải **`k6`**, xem biểu đồ nhảy số thời gian thực, truy vết đích danh `X-Request-ID: visent-trace-999` trên Loki, và chạy Chaos Testing (`CHAOS_SLEEP_MS=650`, `CHAOS_ERROR_RATE=0.3`) để kích hoạt cảnh báo `VisentHighErrorRate` và `VisentHighLatencyP95`.
- **Lỗi gặp phải & nguyên nhân:**
  - Lỗi `bad_data: invalid parameter "query": 1:20: parse error: unexpected character: '|'` trong Grafana Explore: Do dropdown nguồn dữ liệu đang để mặc định ở **`Prometheus`** thay vì chuyển sang **`Loki`** trước khi chạy câu truy vấn LogQL `{job="visent-api"} |= "visent-trace-999"`.
  - Chủ động ánh xạ Grafana sang cổng **`3001:3000`** để không bị trùng cổng `3000` đang cấp cho Gitea (Module 4).
- **Trả lời câu hỏi Tự kiểm tra:**
  - *Vì sao dùng phân vị `p95` / `p99` thay vì trung bình (Average)?* ->
    - *(Đúng như bạn trả lời)* Giá trị trung bình dễ tạo ra "con số đẹp" gây ảo tưởng hệ thống đang chạy tốt dù thực tế có một nhóm request bị giật lag rất nặng (*Tail Latency*). Đo **`p95` / `p99`** giúp quan sát chính xác ngưỡng trải nghiệm của 95%–99% người dùng và phát hiện sớm các điểm nghẽn / chậm trễ bị số trung bình che khuất.
- **Điều còn chưa hiểu (hỏi lại sau):**
  - Cách phát hiện dữ liệu ngoài thực tế bị sai lệch so với dữ liệu huấn luyện (**Data Drift / Prediction Drift**) bằng **Evidently**, thu thập phản hồi đúng/sai từ giao diện React và tự động gọi Jenkins để **Retrain** qua Quality Gate (sẽ học ở Module 10).
- **Thời gian thực tế:** 1.5 giờ

---

## Module 10 – Drift và Retrain tự động – 2026-12-02
- **Học được:**
  - Phân biệt rõ **Data Drift** (Length PSI, OOV Ratio), **Prediction Drift** (Label JSD) và **Concept Drift** (tỉ lệ sai `Feedback Error Rate` thu thập từ người dùng).
  - Xây dựng **Feedback Loop ẩn danh PII** trên giao diện React (`Đúng` / `Sai (Cần sửa nhãn)` -> che `[PHONE]`, `[EMAIL]`, `[URL]` -> `POST /feedback` -> ghi JSONL vào volume chung `visent_logs` -> xuất Prometheus `visent_feedback_total`).
  - Viết job phát hiện Drift ([drift.py](file:///d:/test%20claude/New%20folder/mlops%20practice/ml/src/monitoring/drift.py)) sinh báo cáo HTML/JSON (hỗ trợ hook Evidently), áp dụng Laplace smoothing cho PSI và tự động gọi Jenkins API kích hoạt [Jenkinsfile.retrain](file:///d:/test%20claude/New%20folder/mlops%20practice/pipelines/Jenkinsfile.retrain) chạy 7 stage (gộp feedback -> kiểm định dữ liệu -> tái huấn luyện PhoBERT trên GPU -> đi qua đúng Quality Gate Module 7 -> Verify Live API).
  - Thực hành "Phá thử" đặt sai ngưỡng (`--threshold 0.01` trên `normal` gây báo động giả False Positive đốt GPU; `--threshold 0.99` trên `shifted` gây False Negative bỏ lọt suy giảm mô hình).
- **Lỗi gặp phải & nguyên nhân:**
  - *Quên gắn API Token & lỗi kích hoạt Jenkins API:* Ban đầu quên truyền `--jenkins-token` và logic `trigger_jenkins_retrain` lấy CSRF Crumb tách biệt mất cookie `JSESSIONID` + chưa fallback cho Build #1. Đã sửa hoàn chỉnh dùng `CookieJar`, ưu tiên API Token Basic Auth trực tiếp, fallback `/build` khi gặp `HTTP 400` và bổ sung gợi ý `401/403/404`.
  - *`http.client.RemoteDisconnected` ở Stage 5 khi đẩy `phobert_onnx.zip` (~500 MB) lên MLflow:* `visent-mlflow` timeout mặc định ngắn và client nạp toàn bộ 500 MB vào RAM. Đã khắc phục bằng `--workers 1` + `GUNICORN_CMD_ARGS=--timeout 300` trong `docker-compose.data.yml` và streaming PUT + retry 3 lần trong `ml/src/tracking.py`.
- **Trả lời câu hỏi Tự kiểm tra:**
  - *Khi nào retrain tự động là nguy hiểm?* ->
    - *(Đúng như bạn nêu)* Khi phó mặc hoàn toàn cho tự động hóa mà thiếu kiểm soát, sai sót có thể tích tụ âm thầm cho đến khi hậu quả quá nặng và rất khó khắc phục (ví dụ dữ liệu feedback bị đầu độc/spam nhãn `Sai`, biến động mùa vụ flashsale nhất thời gây mất kiến thức tổng quát, hoặc lỗi dữ liệu thượng nguồn).
  - *Vì sao dù đã có Drift Detection tự động, hệ thống production vẫn bắt buộc phải có Quality Gate (hoặc bước người duyệt) trước khi đẩy mô hình mới lên `@production`?* ->
    - *(Đúng như bạn trả lời)* Môi trường Production khác biệt hoàn toàn với Develop cả về dữ liệu thực lẫn mức độ rủi ro vận hành; bắt buộc phải có hàng rào kiểm tra cuối (**Quality Gate** đo `test_macro_f1` + độ trễ + smoke test, và tùy chọn duyệt tay `AUTO_PROMOTE=false`) mới đủ chắc chắn trước khi phục vụ người dùng thật.
- **Điều còn chưa hiểu (hỏi lại sau):**
  - Cách quét lỗ hổng bảo mật cho Docker image, Dockerfile và ngăn chặn lộ secret trong Git (`Trivy`, `hadolint`, `gitleaks`), cũng như chiến lược sao lưu & diễn tập khôi phục Postgres + MinIO + Runbook sự cố (sẽ học ở Module 11).
- **Thời gian thực tế:** 2.0 giờ

---

## Module 11 – Hardening – 2026-12-23
- **Học được:**
  - Áp dụng **Supply Chain Security** và gắn 3 lớp quét DevSecOps (**Gitleaks**, **Hadolint**, **Trivy FS & Image**) vào 2 stage mới `Security Scan (Static)` và `Trivy Image Scan` trong [pipelines/Jenkinsfile](file:///d:/test%20claude/New%20folder/mlops%20practice/pipelines/Jenkinsfile).
  - Loại bỏ toàn bộ mật khẩu hardcode khỏi Docker Compose và Jenkinsfiles; chuyển sang `.env` (gitignored), `.env.example` và **Jenkins Credentials** (`minio-creds`, `registry-creds`).
  - Xây dựng CLI [security_scan.py](file:///d:/test%20claude/New%20folder/mlops%20practice/scripts/security_scan.py) (98% cov), [backup_restore.py](file:///d:/test%20claude/New%20folder/mlops%20practice/scripts/backup_restore.py) (98% cov) và cẩm nang xử lý sự cố [runbook.md](file:///d:/test%20claude/New%20folder/mlops%20practice/docs/runbook.md).
  - Thực hiện thành công diễn tập khôi phục (**Restore Drill**): xác minh SHA-256 (`ae1cf8dcdf05...`), khôi phục **71 bảng PostgreSQL** (`mlflow_restore_drill`) và 2 bucket MinIO (`drill-visent-dvc`, `drill-visent-mlflow`).
  - Thực hành "Phá thử" Gitleaks bắt secret giả (`AKIA...` -> `leaks found: 1`, `Exit code: 1`).
- **Lỗi gặp phải & nguyên nhân:**
  - *`trivy fs` bị treo/chậm:* Quét `--scanners vuln,secret` không loại trừ `models/`, `.venv/`, `node_modules/`. Đã sửa sang `--scanners vuln` kèm `--skip-dirs` và hiển thị 25 dòng cuối khi `FAIL`.
  - *PowerShell 5.1 chèn `UTF-8 BOM` vào `.env`:* `Set-Content -Encoding UTF8` thêm `\ufeff` khiến thiếu `MINIO_ROOT_USER`. Đã sửa `load_env_file` sang `utf-8-sig` kèm test hồi quy.
  - *`DROP DATABASE cannot run inside a transaction block`:* Do gộp 2 lệnh vào 1 cờ `-c` của `psql`. Đã tách thành 2 cờ `-c` riêng biệt.
  - *`Trivy Image Scan` bắt 3 CVE `CRITICAL` thật trên `visent-web` (Alpine 3.21.3):* `CVE-2026-111497` (`brotli-libs`), `CVE-2026-31789` (`libcrypto3`, `libssl3`). Đã vá bằng `apk upgrade --no-cache` và hạ quyền về `USER 101` trong `Dockerfile.web`.
  - *Lưu ý Gitleaks v8:* Khóa ví dụ AWS có chữ `EXAMPLE` (`AKIAIOSFODNN7EXAMPLE`) nằm trong allowlist mặc định để tránh báo nhầm tài liệu.
- **Trả lời câu hỏi Tự kiểm tra:**
  - *Backup chưa từng khôi phục thử có đáng tin không? Vì sao?* ->
    - *(Đúng như bạn trả lời)* **Đương nhiên là không** — nếu chưa từng diễn tập khôi phục thì không thể đảm bảo hệ thống chạy lại bình thường khi gặp sự cố thật (*Schrödinger's Backup*). Minh chứng trực tiếp là trong buổi diễn tập Module 11, chúng ta đã phát hiện và sửa được ngay lỗi `UTF-8 BOM` trên `.env` và lỗi transaction `DROP DATABASE` trong `psql`.
- **Điều còn chưa hiểu (hỏi lại sau):**
  - Cách đóng gói tự động dựng lại toàn bộ hệ thống từ con số 0 bằng 1 lệnh (`make bootstrap && make up`) và hoàn thiện tài liệu kiến trúc tổng thể `docs/architecture.md` (sẽ làm ở Module 12 – Capstone).
- **Thời gian thực tế:** 2.0 giờ

---

## Module 12 – Capstone – 2026-12-25
- **Học được:**
  - Thiết kế cơ chế dựng lại toàn hệ thống **idempotent** từ con số 0 bằng 1 lệnh (`make bootstrap && make up && make verify` hoặc [scripts/bootstrap.py](file:///d:/test%20claude/New%20folder/mlops%20practice/scripts/bootstrap.py)).
  - Hoàn thiện tài liệu kiến trúc tổng thể [docs/architecture.md](file:///d:/test%20claude/New%20folder/mlops%20practice/docs/architecture.md) (sơ đồ 12 dịch vụ, 5 luồng dữ liệu, 4 ADR, khung thuyết trình 10 phút) và nâng cấp [README.md](file:///d:/test%20claude/New%20folder/mlops%20practice/README.md) tự chủ hoàn toàn.
  - Toàn bộ dự án đạt **66/66 tests passed**, **0 lỗi `ruff`**, **0 lỗi `mypy --strict` (42 files)**, và **97% tổng branch/line coverage**.
- **Tóm tắt End-to-End 7 ý cốt lõi (ôn lại nhanh khi quay lại dự án):**
  1. Push code lên **Gitea** → **Jenkins** chạy lint, **Gitleaks / Hadolint / Trivy FS**, `pytest >= 90%`, build tag Git SHA, quét **Trivy Image** rồi mới đẩy lên **Registry** & staging.
  2. Dữ liệu lớn quản lý bằng **DVC + MinIO S3** (`dvc.lock`), không commit vào Git.
  3. Train **PhoBERT** (`fp16` + `grad_accum` vừa 8GB VRAM) trên **GPU Agent**, xuất **ONNX Runtime** chạy CPU nhanh gấp **2.73x** PyTorch CPU.
  4. Mọi lần train log lên **MLflow** (`Postgres` + `MinIO`); qua **Quality Gate** mới được gắn alias **`@production`**.
  5. **React + Nginx** (`USER 101`) → **FastAPI** (`appuser`) nạp nóng model qua `/model/reload`, không phải rebuild image.
  6. **Prometheus** (4 tín hiệu vàng, **`p95/p99`**) + **Promtail/Loki** (`X-Request-ID`) + **Grafana** giám sát thời gian thực.
  7. **Feedback ẩn danh PII** → **`drift.py`** → tự gọi **`Jenkinsfile.retrain`**, kèm **`backup_restore.py`** (SHA-256 + restore drill) và **`bootstrap.py`** dựng lại từ đầu.
- **Lỗi gặp phải & nguyên nhân:**
  - *`visent-api /ready` và `/predict` trả `HTTP 503` sau khi `clean --yes` + `up`:* Cơ chế bảo vệ của Module 7 chặn phục vụ khi MLflow Registry mới trống chưa có `@production`. Khắc phục bằng hàm idempotent `seed_mlflow_production_model()` trong `scripts/bootstrap.py` tự train baseline, gán `@production` và gọi `/model/reload` khi Registry trống (không ghi đè nếu đã có model).
- **Điều còn chưa hiểu (hỏi lại sau):**
  - Các hướng mở rộng Production quy mô lớn (tùy chọn): chuyển Compose sang **`k3d` + Helm + ArgoCD** (GitOps), rollout Canary/Blue-Green, A/B testing 2 model, và tự động hóa bootstrap máy chủ bằng Ansible.
- **Thời gian thực tế:** 1.5 giờ

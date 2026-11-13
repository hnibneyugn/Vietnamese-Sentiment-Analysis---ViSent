# Hướng dẫn Thực hành & Lý thuyết Chi tiết — Module 3: CI đầu tiên với Jenkins (`m3-done`)

---

## PHẦN 1: LÝ THUYẾT CHI TIẾT

### 1.1. Bản chất của Continuous Integration (CI) & Pipeline as Code
- **Vấn đề "Chạy được trên máy em mà!" (Works on my machine):** Lập trình viên sửa code, quên chạy linter, quên cài thư viện mới vào `requirements.txt`, hoặc viết code làm hỏng một tính năng cũ rồi đẩy thẳng lên nhánh chung.
- **Giải pháp CI (Tích hợp liên tục):** Mọi thay đổi mã nguồn đều phải đi qua một "trạm kiểm soát tự động" (Jenkins) chạy trong một môi trường sạch hoàn toàn (`Workspace`). Trạm này thực thi tuần tự các cổng kiểm định (**Quality Gates**):
  1. Kiểm tra quy chuẩn code & định dạng (`ruff check` & `ruff format --check`).
  2. Chạy toàn bộ bộ kiểm thử tự động & đo độ bao phủ nhánh (`pytest --cov-branch --cov-fail-under=90`).
  3. Kiểm tra khả năng huấn luyện mô hình baseline và đóng gói Docker Image (`docker build`).
- **Pipeline as Code (`Jenkinsfile`):** Thay vì bấm chuột cấu hình từng ô trong giao diện Web của Jenkins (không có lịch sử sửa đổi, hỏng server là mất trắng), toàn bộ quy trình CI được viết bằng cú pháp **Declarative Pipeline** trong file `pipelines/Jenkinsfile` và lưu vào Git cùng với code.

---

### 1.2. Kiến trúc Jenkins Controller vs Agent & Cơ chế Docker-outside-of-Docker (DooD)

```mermaid
flowchart LR
    JProc["Tiến trình Jenkins - Container visent-jenkins"]
    Venv["Môi trường ảo .venv-ci - Ruff và Pytest"]
    DockerCLI["Binary docker CLI"]
    Sock["Unix Socket docker.sock"]
    HostDaemon["Docker Engine trên Máy chủ"]
    BuiltImg["Images visent-api và visent-web"]

    JProc --> Venv
    JProc --> DockerCLI
    DockerCLI -->|"Gửi lệnh qua Socket"| Sock
    Sock --> HostDaemon
    HostDaemon -->|"Build và quản lý"| BuiltImg
```

1. **Tại sao trong thực tế Production cần tách riêng `Controller` và `Agent` (Worker)?**
   - **Jenkins Controller (Bộ não):** Quản lý giao diện Web, lưu trữ thông tin mật (`jenkins_home/secrets`), nhận sự kiện Webhook và điều phối lịch chạy.
   - **Jenkins Agent (Cơ bắp):** Là các máy/container chuyên chạy các tác vụ nặng (`docker build`, `pytest`, huấn luyện mô hình AI).
   - **3 lý do phải tách:**
     - *Chống treo hệ thống:* Nếu một job train AI ngốn 100% RAM/CPU ngay trên Controller, toàn bộ giao diện Jenkins sẽ sập.
     - *Bảo mật (Cô lập):* Code từ một nhánh thử nghiệm bất kỳ nếu chạy trực tiếp trên Controller có thể đọc trộm khoá bí mật của hệ thống.
     - *Chuyên biệt phần cứng:* Controller chỉ cần CPU nhỏ, trong khi Agent có thể gắn card **GPU RTX 4060** (nhãn `agent { label 'gpu' }`, sẽ dùng ở Module 8).
2. **Tại sao dùng Docker-outside-of-Docker (DooD) qua `/var/run/docker.sock`?**
   - Thay vì chạy một Docker Daemon lồng bên trong một Docker Container (**Docker-in-Docker - DinD**, đòi hỏi quyền `--privileged` nguy hiểm và làm mất toàn bộ bộ nhớ đệm Layer Cache của máy chủ), ta chỉ cần copy trình khách `docker` CLI vào container Jenkins và nối ống `/var/run/docker.sock` ra Docker Engine bên ngoài. Nhờ đó Jenkins tận dụng được 100% Layer Cache sẵn có trên máy của bạn!

---

### 1.3. Cơ chế Subshell trong Jenkins & Xung đột quyền File NTFS ↔ Linux
Khi viết `Jenkinsfile`, có 2 cơ chế hệ thống bên dưới cực kỳ quan trọng mà bạn đã trực tiếp trải nghiệm:
1. **Mỗi khối `sh '''...'''` là một tiến trình Subshell độc lập:**
   - Khi bạn gõ `export PYTHONPATH="."` ở Stage 3, biến môi trường đó chỉ sống trong tiến trình shell của Stage 3. Khi sang Stage 4, một tiến trình shell mới tinh được sinh ra và không hề biết `PYTHONPATH` là gì!
   - **Giải pháp chuẩn:** Khai báo biến trong khối `environment { PYTHONPATH = "${WORKSPACE}" }` của Declarative Pipeline để Jenkins tự động tiêm biến này vào mọi subshell ở tất cả các stage.
2. **Xung đột quyền thực thi giữa ổ đĩa Windows (NTFS) và Linux (POSIX):**
   - Hệ thống file NTFS của Windows không có bit thực thi (`rwx`) như Linux. Do đó, khi Docker Desktop mount thư mục từ Windows vào Linux, toàn bộ file được gán mặc định quyền `0777` (`-rwxrwxrwx`).
   - Linter `ruff` trên Linux thấy file `.py` có cờ thực thi (`+x`) nhưng đầu file không có dòng `#!/usr/bin/env python3` (shebang) nên báo lỗi **`EXE002`**.
   - **Giải pháp chuẩn:** Chạy `find backend ml scripts tests -type f -name "*.py" -exec chmod 644 {} +` để trả quyền file về chuẩn `rw-r--r--` (`644`).

---

## PHẦN 2: CÁC FILE LIÊN QUAN TRONG REPO
- [`Dockerfile.jenkins`](../Dockerfile.jenkins): Tích hợp `docker` CLI, `docker-compose` v2 và `python3-venv` vào image Jenkins LTS.
- [`docker-compose.ci.yml`](../docker-compose.ci.yml): Khởi chạy Jenkins kèm volume `jenkins_home` bền vững.
- [`pipelines/Jenkinsfile`](../pipelines/Jenkinsfile): Pipeline CI/CD tự động.
- [`tests/test_module3.py`](../tests/test_module3.py): Bộ kiểm thử cấu hình CI và cổng chặn coverage.

---

## PHẦN 3: CÁC BƯỚC THỰC HÀNH CHUẨN

### Bước 1: Khởi chạy Jenkins bằng Docker Compose
```powershell
docker compose -f docker-compose.ci.yml up -d --build
docker exec visent-jenkins cat /var/jenkins_home/secrets/initialAdminPassword
```

### Bước 2: Thiết lập tài khoản & Chạy Pipeline
- Mở **http://localhost:8081**, nhập mật khẩu khởi tạo, cài đặt các plugin gợi ý và chạy thử pipeline từ `pipelines/Jenkinsfile`.

---

## PHẦN 4: KỊCH BẢN "PHÁ THỬ" & BÀI HỌC THỰC TẾ
1. **Cố tình làm sai Lint hoặc giảm độ bao phủ Test:**
   - Thêm một dòng `import sys` thừa vào `backend/api/main.py` hoặc sửa sai một `assert` trong `tests/test_module1.py`.
   - **Quan sát:** Pipeline lập tức dừng và báo **ĐỎ** ngay tại Stage `Setup & Lint` (hoặc `Test & Coverage`), đồng thời tự động khoá không cho chạy Stage `Build Docker Images` (`skipped due to earlier failure(s)`).
2. **Khối `post { always { junit ... } }`:**
   - Kể cả khi bài test bị fail ở Stage 3, khối `post { always }` vẫn luôn chạy để thu thập file `reports/junit.xml`, giúp hiển thị chi tiết bài test nào bị gãy ngay trên giao diện Jenkins.

---

## PHẦN 5: LỆNH CHỐT TAG
```powershell
git add .
git commit -m "feat(m3): setup Jenkins CI container, declarative Jenkinsfile and CI tests"
git tag m3-done
```

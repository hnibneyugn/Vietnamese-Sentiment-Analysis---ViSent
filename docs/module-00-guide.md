# Hướng dẫn Thực hành & Lý thuyết Chi tiết — Module 0: Môi trường (`m0-done`)

---

## PHẦN 1: LÝ THUYẾT CHI TIẾT

### 1.1. Kiến trúc WSL2 (Windows Subsystem for Linux 2) hoạt động thế nào?
Trong MLOps thực tế, 99% các máy chủ huấn luyện và triển khai mô hình (Jenkins, Kubernetes, Docker, MLflow) đều chạy trên **Linux**. Để lập trình viên dùng máy Windows vẫn có môi trường chuẩn Linux mà không bị nặng nề như máy ảo truyền thống (VirtualBox/VMware), Microsoft thiết kế **WSL2**:

```mermaid
flowchart TD
    subgraph WindowsHost["Máy chủ Windows - Host OS"]
        WinDriver["NVIDIA Windows GPU Driver - WDDM"]
        DockerDesktop["Docker Desktop"]
    end

    subgraph WSL2VM["Máy ảo nhẹ WSL2 - Utility VM"]
        LinuxKernel["Nhân Linux thật - WSL2 Kernel"]
        DXG["Cầu nối ảo hoá GPU dev-dxg"]
        CUDA["NVIDIA Container Toolkit"]
        Container["Container CUDA và FastAPI"]
    end

    WinDriver -->|"Paravirtualization"| DXG
    DXG --> CUDA
    CUDA --> Container
    DockerDesktop --> LinuxKernel
    LinuxKernel --> Container
```

- **Khác biệt giữa Máy ảo truyền thống (VM) và WSL2:**
  - **VM truyền thống:** Phải cấp phát cứng (hard-allocate) một lượng RAM cố định (ví dụ cắt đứt 8GB RAM ngay khi bật), khởi động mất 1–2 phút và rất khó chia sẻ card đồ hoạ (GPU Passthrough phức tạp).
  - **WSL2:** Sử dụng công nghệ **Hyper-V Lightweight Utility VM** khởi động trong 1 giây, tự động co giãn RAM theo nhu cầu (và trả lại RAM cho Windows khi cấu hình `.wslconfig` có `autoMemoryReclaim=gradual`).
- **Vì sao cần file `.wslconfig`?**
  - Nhân Linux có cơ chế tận dụng RAM trống để làm bộ nhớ đệm đọc đĩa (**Page Cache**). Khi bạn chạy nhiều container (Jenkins + Gitea + MinIO + MLflow) và huấn luyện dữ liệu lớn, WSL2 sẽ giữ lại Page Cache khiến Windows tưởng WSL2 đang dùng hết RAM thật. Đặt `memory=8GB` trong `.wslconfig` tạo ra một "trần an toàn" bảo vệ hệ điều hành Windows không bị đơ.

---

### 1.2. Giải phẫu Docker: Image vs Container vs Volume
Để không bao giờ bị mất dữ liệu hoặc nhầm lẫn khi vận hành, bạn cần nắm rõ cấu trúc **Union File System (OverlayFS)** của Docker:

| Khái niệm | Bản chất kỹ thuật | Tính chất dữ liệu | Ví dụ trong dự án ViSent |
|---|---|---|---|
| **Docker Image** | Tập hợp các **lớp chỉ đọc (Read-only Layers)** xếp chồng lên nhau. Mỗi dòng lệnh `FROM`, `RUN`, `COPY` trong `Dockerfile` tạo ra 1 layer bất biến. | **Bất biến (Immutable):** Không thể sửa đổi sau khi đã build; nhiều container có thể dùng chung các layer này để tiết kiệm ổ cứng. | `visent-api:0.2.0`, `postgres:16-alpine` |
| **Docker Container** | Là một tiến trình Linux được cô lập bằng **Namespaces** (cô lập PID, mạng, mount) và **cgroups** (giới hạn RAM/CPU), đặt thêm một **Lớp đọc-ghi mỏng (Thin Writable Layer)** lên trên cùng của Image. | **Tạm thời (Ephemeral):** Dữ liệu ghi vào lớp này sẽ **mất vĩnh viễn** ngay khi chạy `docker rm` hoặc khi cập nhật container mới. | Container `visent-api` đang chạy |
| **Docker Volume** | Thư mục lưu trữ đặc biệt nằm trên ổ đĩa máy chủ, được ánh xạ (mount) xuyên qua lớp Writable Layer vào thẳng bên trong container. | **Bền vững (Persistent):** Tồn tại độc lập với vòng đời container. Xoá container đi tạo lại thì dữ liệu trong Volume vẫn còn nguyên. | `jenkins_home`, `visent_models`, `minio_data` |

---

### 1.3. Cơ chế truyền GPU vào Container (NVIDIA Container Toolkit)
- Bình thường, một Docker container bị cô lập hoàn toàn khỏi các thiết bị phần cứng của máy chủ (nó chỉ nhìn thấy CPU và RAM ảo hoá).
- Để container chạy được lệnh `nvidia-smi` hoặc huấn luyện mô hình **PhoBERT trên RTX 4060**, ta cần cờ `--gpus all` kết hợp với **NVIDIA Container Toolkit**:
  1. Trên Windows chỉ cần cài **NVIDIA Driver chuẩn** (không cài driver Linux bên trong WSL2!).
  2. WSL2 tự động ánh xạ driver của Windows vào bên trong Linux dưới dạng thư viện `/usr/lib/wsl/lib/libcuda.so`.
  3. Khi chạy `docker run --gpus all`, **NVIDIA Container Toolkit** tự động gắn (mount) các file thiết bị `/dev/dxg` và thư viện CUDA từ máy chủ vào bên trong container ngay lúc khởi động.

---

## PHẦN 2: CÁC FILE LIÊN QUAN TRONG REPO
- [`Makefile`](../Makefile): Chuẩn hoá giao diện lệnh (`make doctor`, `make test`, `make train`) giúp lập trình viên và CI/CD gọi cùng một câu lệnh ngắn gọn.
- [`scripts/doctor.py`](../scripts/doctor.py): Script kiểm tra tự động toàn bộ chuỗi công cụ (Python, `uv`, Git, Node.js, GPU Host, Docker Daemon, GPU trong Container).
- [`scripts/wslconfig.example`](../scripts/wslconfig.example): Cấu hình giới hạn tài nguyên cho WSL2.
- [`tests/test_doctor.py`](../tests/test_doctor.py): Bộ unit test sử dụng `unittest.mock.patch` để giả lập mọi kịch bản thành công/thất bại/timeout của hệ thống (đạt 96% coverage).

---

## PHẦN 3: CÁC BƯỚC THỰC HÀNH CHUẨN

### Bước 1: Thiết lập giới hạn RAM cho WSL2 (`.wslconfig`)
```powershell
Copy-Item .\scripts\wslconfig.example "$env:USERPROFILE\.wslconfig"
```

### Bước 2: Xác minh Container nhìn thấy GPU RTX 4060
Bật **Docker Desktop** chờ trạng thái **Engine running**, sau đó chạy:
```powershell
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

### Bước 3: Chạy trình chẩn đoán môi trường (`doctor.py`)
```powershell
uv run python scripts/doctor.py
```

---

## PHẦN 4: KỊCH BẢN "PHÁ THỬ" & BÀI HỌC THỰC TẾ
1. **Tắt Docker Desktop rồi chạy `doctor.py`:**
   - **Hiện tượng:** Lệnh `docker info` thất bại vì không kết nối được tới Named Pipe `//./pipe/docker_engine` trên Windows.
   - **Bài học thiết kế code:** Trong [`scripts/doctor.py`](../scripts/doctor.py), hàm `check_container_gpu(docker_running)` kiểm tra trạng thái của `check_docker_daemon()` trước. Nếu Daemon đang tắt, nó báo bỏ qua bước kiểm tra GPU trong container ngay lập tức thay vì treo chờ 60 giây.
2. **Lỗi bảng mã tiếng Việt trên Windows PowerShell (`UnicodeEncodeError: 'charmap'`):**
   - **Nguyên nhân:** Mặc định bảng mã console của Windows Python dùng `cp1252`, không in được ký tự tiếng Việt có dấu hoặc emoji.
   - **Cách khắc phục:** Gọi `sys.stdout.reconfigure(encoding="utf-8", errors="replace")` ở đầu hàm `main()`.

---

## PHẦN 5: LỆNH CHỐT TAG
```powershell
git add .
git commit -m "feat(m0): setup workspace, Makefile and environment doctor"
git tag m0-done
```

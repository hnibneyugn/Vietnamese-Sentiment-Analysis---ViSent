"""Bộ kiểm thử toàn diện cho Module 12 Capstone: Bootstrap, Up/Down/Clean, Verify & Tài liệu kiến trúc."""

import http.client
import io
import json
import re
import subprocess
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from scripts import bootstrap as boot
from scripts.bootstrap import (
    bootstrap_system,
    check_endpoint,
    ensure_docker_prerequisites,
    ensure_env_file,
    seed_baseline_model_volume,
    seed_mlflow_production_model,
    start_stacks,
    stop_stacks,
    verify_stack,
)
from scripts.bootstrap import main as bootstrap_main

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# =====================================================================
# 1. KIỂM THỬ ENSURE_ENV_FILE & DOCKER PREREQUISITES
# =====================================================================
def test_ensure_env_file_branches(tmp_path: Path) -> None:
    """Kiểm tra tạo mới .env ngẫu nhiên, thiếu file mẫu, giữ nguyên file cũ và gỡ UTF-8 BOM."""
    missing_example = tmp_path / "missing.example"
    env_file = tmp_path / ".env"

    with pytest.raises(FileNotFoundError, match=r"Không tìm thấy file mẫu môi trường"):
        ensure_env_file(env_file, missing_example)

    example = tmp_path / ".env.example"
    example.write_text(
        "MINIO_ROOT_USER=change_me_minio_user\n"
        "MINIO_ROOT_PASSWORD=change_me_minio_password\n"
        "POSTGRES_PASSWORD=change_me_postgres_password\n"
        "GF_SECURITY_ADMIN_PASSWORD=change_me_grafana_password\n"
        "JENKINS_AGENT_SECRET=change_me_jenkins_agent_secret\n",
        encoding="utf-8",
    )

    assert ensure_env_file(env_file, example) is True
    created_text = env_file.read_text(encoding="utf-8")
    assert "MINIO_ROOT_USER=minioadmin" in created_text
    assert "change_me_postgres_password" not in created_text
    assert "change_me_minio_password" not in created_text
    assert "change_me_grafana_password" not in created_text
    assert "change_me_jenkins_agent_secret" in created_text

    # Gọi lại khi .env đã tồn tại -> giữ nguyên nội dung, trả False
    assert ensure_env_file(env_file, example) is False

    # Trường hợp .env bị PowerShell 5.1 chèn UTF-8 BOM -> tự động gỡ BOM sạch
    bom_env = tmp_path / ".env.bom"
    bom_env.write_bytes(b"\xef\xbb\xbfMINIO_ROOT_USER=custom\n")
    assert ensure_env_file(bom_env, example) is False
    assert not bom_env.read_bytes().startswith(b"\xef\xbb\xbf")


def test_docker_prerequisites_and_model_seeding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kiểm tra tạo mạng/volume, nhánh mạng đã có, nạp model baseline và các nhánh lỗi."""
    # Dry-run
    assert len(ensure_docker_prerequisites(dry_run=True)) == 3
    assert len(seed_baseline_model_volume(tmp_path / "m.joblib", dry_run=True)) == 3

    # Mạng chưa tồn tại -> tạo mới mạng và 2 volume
    def fake_net_missing(
        cmd: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        code = 1 if cmd[:3] == ["docker", "network", "inspect"] else 0
        return subprocess.CompletedProcess(
            args=cmd, returncode=code, stdout="", stderr=""
        )

    monkeypatch.setattr(subprocess, "run", fake_net_missing)
    cmds_created = ensure_docker_prerequisites(dry_run=False)
    assert any(c[:3] == ["docker", "network", "create"] for c in cmds_created)

    # Mạng đã tồn tại -> bỏ qua network create
    def fake_net_exists(
        cmd: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_net_exists)
    cmds_skip = ensure_docker_prerequisites(dry_run=False)
    assert not any(c[:3] == ["docker", "network", "create"] for c in cmds_skip)

    # Lỗi tạo mạng / volume
    def fake_net_fail(
        cmd: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=cmd, returncode=1, stdout="", stderr="docker daemon down"
        )

    monkeypatch.setattr(subprocess, "run", fake_net_fail)
    with pytest.raises(RuntimeError, match=r"Không thể tạo mạng Docker"):
        ensure_docker_prerequisites(dry_run=False)

    def fake_vol_fail(
        cmd: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        code = 1 if "volume" in cmd else 0
        return subprocess.CompletedProcess(
            args=cmd, returncode=code, stdout="", stderr="vol err"
        )

    monkeypatch.setattr(subprocess, "run", fake_vol_fail)
    with pytest.raises(RuntimeError, match=r"Không thể tạo volume Docker"):
        ensure_docker_prerequisites(dry_run=False)

    # Seed model: chưa có file -> tự gọi train_and_save
    model_path = tmp_path / "model.joblib"
    trained_flag = {"called": False}

    def fake_train(model_path: Path) -> None:
        trained_flag["called"] = True
        model_path.write_bytes(b"fake-model")

    monkeypatch.setattr(boot, "train_and_save", fake_train)
    monkeypatch.setattr(subprocess, "run", fake_net_exists)
    seed_baseline_model_volume(model_path=model_path, dry_run=False)
    assert trained_flag["called"] is True

    # Lỗi tạo container nạp model tạm
    def fake_create_fail(
        cmd: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        code = 1 if "create" in cmd else 0
        return subprocess.CompletedProcess(
            args=cmd, returncode=code, stdout="", stderr="create fail"
        )

    monkeypatch.setattr(subprocess, "run", fake_create_fail)
    with pytest.raises(RuntimeError, match=r"Không thể tạo container nạp model"):
        seed_baseline_model_volume(model_path=model_path, dry_run=False)

    # Lỗi docker cp
    def fake_cp_fail(
        cmd: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        code = 1 if "cp" in cmd else 0
        return subprocess.CompletedProcess(
            args=cmd, returncode=code, stdout="", stderr="cp fail"
        )

    monkeypatch.setattr(subprocess, "run", fake_cp_fail)
    with pytest.raises(RuntimeError, match=r"Không thể chép model"):
        seed_baseline_model_volume(model_path=model_path, dry_run=False)


# =====================================================================
# 2. KIỂM THỬ START / STOP / BOOTSTRAP / VERIFY & CLI
# =====================================================================
def test_stacks_lifecycle_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kiểm tra bootstrap_system, start_stacks, stop_stacks và CLI main."""
    env_file = tmp_path / ".env"
    example = tmp_path / ".env.example"
    example.write_text(
        "MINIO_ROOT_USER=change_me_minio_user\n"
        "MINIO_ROOT_PASSWORD=change_me_minio_password\n"
        "POSTGRES_PASSWORD=change_me_postgres_password\n"
        "GF_SECURITY_ADMIN_PASSWORD=change_me_grafana_password\n"
        "JENKINS_AGENT_SECRET=change_me_jenkins_agent_secret\n",
        encoding="utf-8",
    )

    # Chưa có .env mà gọi start_stacks -> FileNotFoundError
    with pytest.raises(FileNotFoundError, match=r"Chưa có file \.env"):
        start_stacks(env_path=env_file, dry_run=False)

    # Dry-run bootstrap_system
    boot_sum = bootstrap_system(
        env_path=env_file,
        example_path=example,
        model_path=tmp_path / "m.joblib",
        dry_run=True,
    )
    assert boot_sum["dry_run"] is True

    # Khởi tạo .env thật qua CLI dry-run & start_stacks
    env_file.write_text(
        "JENKINS_AGENT_SECRET=change_me_jenkins_agent_secret\n", encoding="utf-8"
    )
    monkeypatch.delenv("JENKINS_AGENT_SECRET", raising=False)

    def fake_ok(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout="ok", stderr=""
        )

    monkeypatch.setattr(subprocess, "run", fake_ok)
    monkeypatch.setattr(
        boot,
        "seed_mlflow_production_model",
        lambda **kwargs: {"seeded": False, "dry_run": False, "version": "1"},
    )
    assert start_stacks(with_gpu=False, env_path=env_file) == [
        "ci",
        "data",
        "app",
        "monitoring",
    ]
    # Placeholder secret -> bỏ qua stack GPU
    assert start_stacks(with_gpu=True, env_path=env_file) == [
        "ci",
        "data",
        "app",
        "monitoring",
    ]

    # Secret hợp lệ -> khởi động thêm GPU stack
    monkeypatch.setenv("JENKINS_AGENT_SECRET", "real_secret_token_123")
    assert "gpu" in start_stacks(with_gpu=True, env_path=env_file)

    # Lỗi khởi động stack thường và stack GPU
    def fake_ci_fail(
        cmd: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        code = 1 if "docker-compose.ci.yml" in cmd else 0
        return subprocess.CompletedProcess(
            args=cmd, returncode=code, stdout="", stderr="ci error"
        )

    monkeypatch.setattr(subprocess, "run", fake_ci_fail)
    with pytest.raises(RuntimeError, match=r"Không thể khởi động stack 'ci'"):
        start_stacks(env_path=env_file)

    def fake_gpu_fail(
        cmd: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        code = 1 if "docker-compose.gpu.yml" in cmd else 0
        return subprocess.CompletedProcess(
            args=cmd, returncode=code, stdout="", stderr="gpu error"
        )

    monkeypatch.setattr(subprocess, "run", fake_gpu_fail)
    with pytest.raises(RuntimeError, match=r"Không thể khởi động stack 'gpu'"):
        start_stacks(with_gpu=True, env_path=env_file)

    # Stop stacks (giữ volume vs xóa sạch volume)
    monkeypatch.setattr(subprocess, "run", fake_ok)
    assert "gpu" in stop_stacks(remove_volumes=False)
    assert "ci" in stop_stacks(remove_volumes=True)

    # Trường hợp gpu down trả lỗi (không cài GPU) -> vẫn dừng 4 stack còn lại
    def fake_gpu_down_fail(
        cmd: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        code = 1 if "docker-compose.gpu.yml" in cmd else 0
        return subprocess.CompletedProcess(
            args=cmd, returncode=code, stdout="", stderr=""
        )

    monkeypatch.setattr(subprocess, "run", fake_gpu_down_fail)
    stopped_no_gpu = stop_stacks(remove_volumes=False)
    assert "gpu" not in stopped_no_gpu and "ci" in stopped_no_gpu

    # CLI commands
    assert (
        bootstrap_main(
            [
                "bootstrap",
                "--env-file",
                str(env_file),
                "--example-file",
                str(example),
                "--model-path",
                str(tmp_path / "m.joblib"),
                "--dry-run",
            ]
        )
        == 0
    )
    assert bootstrap_main(["up", "--env-file", str(env_file), "--dry-run"]) == 0
    assert bootstrap_main(["down", "--dry-run"]) == 0
    assert bootstrap_main(["clean"]) == 2
    assert bootstrap_main(["clean", "--yes", "--dry-run"]) == 0


def test_verify_stack_and_endpoint_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Kiểm tra check_endpoint, verify_stack (happy path, retry, HTTPError, URLError, /predict lỗi)."""

    # 1) Happy path
    def fake_urlopen_ok(req: object, timeout: float = 5.0) -> MagicMock:
        cm = MagicMock()
        cm.__enter__.return_value.status = 200
        cm.__enter__.return_value.read.return_value = json.dumps(
            {"label": "positive", "confidence": 0.96}
        ).encode("utf-8")
        return cm

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen_ok)
    ok, results = verify_stack(
        endpoints=(("api", "http://localhost:8000/health"),),
        predict_url="http://localhost:8000/predict",
        retries=1,
        retry_delay_sec=0.0,
    )
    assert ok is True
    assert len(results) == 2
    assert bootstrap_main(["verify", "--retries", "1", "--retry-delay", "0"]) == 0

    # 2) HTTPError 503 & URLError
    def fake_http_err(req: object, timeout: float = 5.0) -> MagicMock:
        raise urllib.error.HTTPError(
            "http://x", 503, "Unavailable", http.client.HTTPMessage(), io.BytesIO(b"")
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_http_err)
    st_http = check_endpoint("ready", "http://localhost:8000/ready")
    assert st_http.healthy is False and st_http.status_code == 503

    def fake_url_err(req: object, timeout: float = 5.0) -> MagicMock:
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr("urllib.request.urlopen", fake_url_err)
    st_url = check_endpoint("web", "http://localhost:8080/")
    assert st_url.healthy is False and st_url.status_code == 0
    assert bootstrap_main(["verify", "--retries", "2", "--retry-delay", "0"]) == 1

    # 3) /predict trả JSON thiếu trường label/confidence
    def fake_predict_missing_fields(req: object, timeout: float = 5.0) -> MagicMock:
        cm = MagicMock()
        cm.__enter__.return_value.status = 200
        cm.__enter__.return_value.read.return_value = b'{"ok": true}'
        return cm

    monkeypatch.setattr("urllib.request.urlopen", fake_predict_missing_fields)
    ok_bad, res_bad = verify_stack(
        endpoints=(), predict_url="http://localhost:8000/predict", retries=1
    )
    assert ok_bad is False
    assert "Thiếu trường" in res_bad[0].detail


def test_seed_mlflow_production_model_branches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kiểm tra tự động seed mô hình @production khi MLflow mới trống (dry-run, đã có, seed mới, lỗi)."""
    from types import SimpleNamespace

    # 1) dry-run
    dry = seed_mlflow_production_model(dry_run=True)
    assert dry["dry_run"] is True and dry["seeded"] is False

    # 2) Đã tồn tại @production -> giữ nguyên (idempotent)
    class _ExistingTracker:
        def __init__(self, uri: str) -> None:
            self.uri = uri

        def get_model_version_by_alias(
            self, name: str, alias: str
        ) -> SimpleNamespace | None:
            return SimpleNamespace(version="5")

    monkeypatch.setattr(boot, "MlflowTracker", _ExistingTracker)
    monkeypatch.setattr(
        boot,
        "check_endpoint",
        lambda name, url, timeout=2.0: SimpleNamespace(healthy=True),
    )
    already = seed_mlflow_production_model(wait_retries=1, wait_delay_sec=0.0)
    assert already["seeded"] is False and already["version"] == "5"

    # 3) Registry trống -> train + register + alias + reload 200 thành công
    calls: dict[str, object] = {"alias": None}

    class _EmptyTracker:
        def __init__(self, uri: str) -> None:
            self.uri = uri

        def get_model_version_by_alias(
            self, name: str, alias: str
        ) -> SimpleNamespace | None:
            return None

        def register_model_version(self, **kwargs: object) -> SimpleNamespace:
            return SimpleNamespace(version="1")

        def set_model_alias(self, name: str, alias: str, version: str) -> None:
            calls["alias"] = f"{name}@{alias}:v{version}"

    monkeypatch.setattr(boot, "MlflowTracker", _EmptyTracker)
    monkeypatch.setattr(
        boot,
        "train_and_save",
        lambda **kwargs: SimpleNamespace(
            run_id="run-1", artifact_uri="mlflow-artifacts:/1/run-1/artifacts"
        ),
    )

    def fake_reload_ok(req: object, timeout: float = 5.0) -> MagicMock:
        cm = MagicMock()
        cm.__enter__.return_value.status = 200
        return cm

    monkeypatch.setattr("urllib.request.urlopen", fake_reload_ok)
    seeded = seed_mlflow_production_model(wait_retries=1, wait_delay_sec=0.0)
    assert seeded["seeded"] is True and seeded["reloaded"] is True
    assert calls["alias"] == "visent-sentiment@production:v1"

    # 4) Endpoint reload lỗi -> vẫn hoàn tất với reloaded=False
    def fake_reload_fail(req: object, timeout: float = 5.0) -> MagicMock:
        raise urllib.error.URLError("api booting")

    monkeypatch.setattr("urllib.request.urlopen", fake_reload_fail)
    seeded_no_reload = seed_mlflow_production_model(wait_retries=1, wait_delay_sec=0.0)
    assert seeded_no_reload["seeded"] is True and seeded_no_reload["reloaded"] is False

    # 5) Thiếu run_id sau train -> ném RuntimeError
    monkeypatch.setattr(
        boot,
        "train_and_save",
        lambda **kwargs: SimpleNamespace(run_id=None, artifact_uri=None),
    )
    with pytest.raises(RuntimeError, match=r"thiếu run_id hoặc artifact_uri"):
        seed_mlflow_production_model(wait_retries=1, wait_delay_sec=0.0)

    # 6) MLflow health check chưa sẵn sàng ngay lần đầu -> retry loop chạy xong vẫn gọi tracker
    monkeypatch.setattr(
        boot,
        "check_endpoint",
        lambda name, url, timeout=2.0: SimpleNamespace(healthy=False),
    )
    monkeypatch.setattr(boot, "MlflowTracker", _ExistingTracker)
    assert (
        seed_mlflow_production_model(wait_retries=2, wait_delay_sec=0.0)["version"]
        == "5"
    )


# =====================================================================
# 3. KIỂM THỬ TÀI LIỆU CAPSTONE (MAKEFILE, ARCHITECTURE & README)
# =====================================================================
def test_module12_capstone_docs_and_makefile() -> None:
    """Đảm bảo Makefile, docs/architecture.md và README.md đầy đủ, sơ đồ Mermaid an toàn."""
    makefile = (PROJECT_ROOT / "Makefile").read_text(encoding="utf-8")
    for target in ("bootstrap:", "up:", "down:", "verify:", "clean:"):
        assert target in makefile

    arch_path = PROJECT_ROOT / "docs" / "architecture.md"
    assert arch_path.exists()
    arch_text = arch_path.read_text(encoding="utf-8")
    assert "ADR-01" in arch_text and "ADR-02" in arch_text
    assert "10 phút" in arch_text
    assert "visent-net" in arch_text

    # Đảm bảo nhãn trong các khối Mermaid không chứa /, :, \n hay <-->
    for doc_name in ("architecture.md",):
        text = (PROJECT_ROOT / "docs" / doc_name).read_text(encoding="utf-8")
        blocks = re.findall(r"```mermaid\s+(.*?)```", text, flags=re.DOTALL)
        assert blocks
        for block in blocks:
            labels = re.findall(r'"([^"]+)"', block)
            for label in labels:
                assert "/" not in label
                assert ":" not in label
                assert "<-->" not in label

    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert "make bootstrap" in readme
    assert "make up" in readme
    assert "docs/architecture.md" in readme
    assert "docs/runbook.md" in readme
    assert "scripts.bootstrap" in readme
    assert "bootstrap.py" in readme

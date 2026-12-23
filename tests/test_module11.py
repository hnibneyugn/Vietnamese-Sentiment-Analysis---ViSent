"""Bộ kiểm thử toàn diện cho Module 11: Hardening (DevSecOps, Secret, Backup/Restore & Runbook)."""

import json
import re
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml

from scripts.backup_restore import (
    BackupConfig,
    backup_minio,
    backup_postgres,
    compute_sha256,
    create_backup,
    load_env_file,
    resolve_backup_config,
    restore_backup,
    verify_backup,
)
from scripts.backup_restore import main as backup_main
from scripts.security_scan import (
    build_gitleaks_command,
    build_hadolint_command,
    build_trivy_fs_command,
    build_trivy_image_command,
    run_gitleaks,
    run_hadolint,
    run_trivy_fs,
    run_trivy_image,
)
from scripts.security_scan import main as security_main

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _make_backup_config() -> BackupConfig:
    """Tạo đối tượng BackupConfig giả lập dùng chung cho unit test."""
    return BackupConfig(
        pg_container="visent-postgres",
        pg_user="mlflow",
        pg_db="mlflow_db",
        minio_endpoint="http://minio:9000",
        minio_user="test_user",
        minio_password="test_password",
        minio_buckets=("visent-dvc", "visent-mlflow"),
        docker_network="visent-net",
    )


# =====================================================================
# 1. KIỂM THỬ SCRIPTS/SECURITY_SCAN.PY
# =====================================================================
def test_security_scan_builders_and_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kiểm tra builder command, dry-run, pass/fail và nhánh thiếu Dockerfile."""
    hadolint_cmd = build_hadolint_command("warning")
    assert "hadolint" in hadolint_cmd and "warning" in hadolint_cmd

    gl_no_git = build_gitleaks_command(tmp_path, use_git=False)
    gl_git = build_gitleaks_command(tmp_path, use_git=True)
    assert "--no-git" in gl_no_git
    assert "--no-git" not in gl_git

    tfs_cmd = build_trivy_fs_command(tmp_path, severity="HIGH")
    assert "vuln" in tfs_cmd and "HIGH" in tfs_cmd
    assert "--skip-dirs" in tfs_cmd
    assert "/src/.venv" in tfs_cmd
    assert "/src/models" in tfs_cmd

    timg_cmd = build_trivy_image_command("localhost:5000/visent-api:abc", "CRITICAL")
    assert "image" in timg_cmd and "localhost:5000/visent-api:abc" in timg_cmd

    df = tmp_path / "Dockerfile.test"
    df.write_text("FROM python:3.12-slim\n", encoding="utf-8")

    # Nhánh thiếu Dockerfile
    with pytest.raises(FileNotFoundError, match=r"Không tìm thấy Dockerfile"):
        run_hadolint([tmp_path / "missing.Dockerfile"])

    # Nhánh dry-run
    assert run_hadolint([df], dry_run=True)[0].passed is True
    assert run_gitleaks(tmp_path, dry_run=True).passed is True
    assert run_trivy_fs(tmp_path, dry_run=True).passed is True
    assert run_trivy_image("img:tag", dry_run=True).passed is True

    # Nhánh chạy subprocess thành công và thất bại
    def fake_run_ok(
        cmd: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout="OK\n", stderr=""
        )

    monkeypatch.setattr(subprocess, "run", fake_run_ok)
    assert run_hadolint([df])[0].passed is True
    assert (
        security_main(
            [
                "--mode",
                "all",
                "--source",
                str(tmp_path),
                "--dockerfiles",
                str(df),
                "--image",
                "localhost:5000/visent-api:test",
            ]
        )
        == 0
    )

    def fake_run_fail(
        cmd: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=cmd, returncode=1, stdout="LEAK DETECTED\n", stderr=""
        )

    monkeypatch.setattr(subprocess, "run", fake_run_fail)
    assert run_gitleaks(tmp_path).passed is False
    assert security_main(["--mode", "gitleaks", "--source", str(tmp_path)]) == 1

    def fake_run_empty_out(
        cmd: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run_empty_out)
    assert security_main(["--mode", "trivy-fs", "--source", str(tmp_path)]) == 0
    assert security_main(["--mode", "trivy-image", "--image", "img:1"]) == 0
    assert security_main(["--mode", "hadolint", "--dockerfiles", str(df)]) == 0


# =====================================================================
# 2. KIỂM THỬ SCRIPTS/BACKUP_RESTORE.PY
# =====================================================================
def test_backup_env_and_config_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kiểm tra đọc file .env (comment, dấu ngoặc, thiếu file) và ưu tiên biến môi trường."""
    assert load_env_file(tmp_path / "missing.env") == {}

    env_file = tmp_path / ".env"
    env_file.write_text(
        "# Comment\n"
        "\n"
        "MINIO_ROOT_USER='file_user'\n"
        'MINIO_ROOT_PASSWORD="file_pass"\n'
        "POSTGRES_USER=pg_from_file\n"
        "POSTGRES_DB=db_from_file\n"
        "=ignored_invalid_line\n"
        "NO_EQUALS_LINE\n",
        encoding="utf-8",
    )
    parsed = load_env_file(env_file)
    assert parsed["MINIO_ROOT_USER"] == "file_user"
    assert parsed["MINIO_ROOT_PASSWORD"] == "file_pass"
    assert "" not in parsed

    monkeypatch.delenv("MINIO_ROOT_USER", raising=False)
    monkeypatch.delenv("MINIO_ROOT_PASSWORD", raising=False)
    cfg = resolve_backup_config(env_path=env_file)
    assert cfg.minio_user == "file_user"
    assert cfg.pg_user == "pg_from_file"

    monkeypatch.setenv("MINIO_ROOT_USER", "env_override_user")
    cfg_override = resolve_backup_config(env_path=env_file)
    assert cfg_override.minio_user == "env_override_user"

    # Hỗ trợ file .env có UTF-8 BOM (do PowerShell 5.1 Set-Content -Encoding UTF8 sinh ra)
    bom_env = tmp_path / ".env.bom"
    bom_env.write_bytes(
        b"\xef\xbb\xbfMINIO_ROOT_USER=bom_u\nMINIO_ROOT_PASSWORD=bom_p\n"
    )
    bom_parsed = load_env_file(bom_env)
    assert bom_parsed["MINIO_ROOT_USER"] == "bom_u"
    assert bom_parsed["MINIO_ROOT_PASSWORD"] == "bom_p"

    # Thiếu credential MinIO phải ném ValueError
    monkeypatch.delenv("MINIO_ROOT_USER", raising=False)
    monkeypatch.delenv("MINIO_ROOT_PASSWORD", raising=False)
    with pytest.raises(ValueError, match=r"Thiếu MINIO_ROOT_USER"):
        resolve_backup_config(env_path=tmp_path / "empty.env")


def test_backup_verify_and_restore_branches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kiểm tra đầy đủ luồng backup, verify checksum, lỗi hỏng dữ liệu và diễn tập restore."""
    cfg = _make_backup_config()
    out_dir = tmp_path / "bak1"

    # 1) Dry-run create + verify + restore
    manifest_dry = create_backup(cfg, out_dir, dry_run=True)
    assert manifest_dry.postgres_bytes > 0
    verified = verify_backup(out_dir)
    assert verified.postgres_sha256 == manifest_dry.postgres_sha256

    restore_dry = restore_backup(
        cfg,
        out_dir,
        target_db="mlflow_restore_drill",
        bucket_prefix="drill-",
        create_db=True,
        dry_run=True,
    )
    assert restore_dry["dry_run"] is True
    assert restore_dry["restored_buckets"] == [
        "drill-visent-dvc",
        "drill-visent-mlflow",
    ]

    # Từ chối tên database không hợp lệ (chống SQL injection)
    with pytest.raises(ValueError, match=r"Tên database không hợp lệ"):
        restore_backup(cfg, out_dir, target_db="bad; DROP TABLE x;", dry_run=True)

    # 2) Các lỗi kiểm định verify_backup
    with pytest.raises(FileNotFoundError, match=r"manifest\.json"):
        verify_backup(tmp_path / "no_manifest")

    sql_path = out_dir / "postgres_mlflow.sql"
    orig_sql = sql_path.read_text(encoding="utf-8")
    sql_path.write_text("-- tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"Checksum SHA-256 không khớp"):
        verify_backup(out_dir)
    sql_path.write_text(orig_sql, encoding="utf-8")

    # Thiếu file SQL dump
    sql_path.unlink()
    with pytest.raises(FileNotFoundError, match=r"Thiếu file dump PostgreSQL"):
        verify_backup(out_dir)
    sql_path.write_text(orig_sql, encoding="utf-8")

    # Thiếu thư mục bucket MinIO
    (out_dir / "minio" / "visent-dvc").rmdir()
    with pytest.raises(FileNotFoundError, match=r"Thiếu thư mục sao lưu bucket"):
        verify_backup(out_dir)
    (out_dir / "minio" / "visent-dvc").mkdir()

    # Sai số lượng file MinIO
    (out_dir / "minio" / "visent-dvc" / "extra.bin").write_bytes(b"123")
    with pytest.raises(ValueError, match=r"Số lượng file MinIO không khớp"):
        verify_backup(out_dir)
    (out_dir / "minio" / "visent-dvc" / "extra.bin").unlink()

    # 3) Nhánh subprocess thật cho backup_postgres, backup_minio và restore_backup
    def fake_pg_empty(
        cmd: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout=b"   ", stderr=b""
        )

    monkeypatch.setattr(subprocess, "run", fake_pg_empty)
    with pytest.raises(RuntimeError, match=r"trả về rỗng"):
        backup_postgres(cfg, tmp_path / "empty.sql")

    def fake_pg_fail(
        cmd: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(
            args=cmd, returncode=1, stdout=b"", stderr=b"pg down"
        )

    monkeypatch.setattr(subprocess, "run", fake_pg_fail)
    with pytest.raises(RuntimeError, match=r"Lỗi pg_dump PostgreSQL"):
        backup_postgres(cfg, tmp_path / "fail.sql")

    def fake_minio_fail(
        cmd: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=cmd, returncode=1, stdout="", stderr="minio down"
        )

    monkeypatch.setattr(subprocess, "run", fake_minio_fail)
    with pytest.raises(RuntimeError, match=r"Lỗi sao lưu MinIO"):
        backup_minio(cfg, tmp_path / "minio_fail")

    # Luồng backup + restore hoàn chỉnh thành công (có file trong bucket MinIO)
    real_dir = tmp_path / "bak_real"
    (real_dir / "minio" / "visent-dvc").mkdir(parents=True, exist_ok=True)
    (real_dir / "minio" / "visent-dvc" / "sample.csv").write_text(
        "a,b\n", encoding="utf-8"
    )

    def fake_backup_ok(cmd: list[str], **kwargs: object) -> MagicMock:
        mock_res = MagicMock()
        mock_res.returncode = 0
        if "pg_dump" in cmd:
            mock_res.stdout = b"CREATE TABLE runs (id INT);\n"
            mock_res.stderr = b""
        else:
            mock_res.stdout = "ok"
            mock_res.stderr = ""
        return mock_res

    monkeypatch.setattr(subprocess, "run", fake_backup_ok)
    manifest_real = create_backup(cfg, real_dir)
    assert manifest_real.minio_file_count == 1
    assert (
        compute_sha256(real_dir / "postgres_mlflow.sql")
        == manifest_real.postgres_sha256
    )

    captured_recreate_cmd: list[str] = []

    def fake_restore_ok(cmd: list[str], **kwargs: object) -> MagicMock:
        if "DROP DATABASE" in " ".join(cmd):
            captured_recreate_cmd.extend(cmd)
        mock_res = MagicMock()
        mock_res.returncode = 0
        if "SELECT COUNT(*)" in " ".join(cmd):
            mock_res.stdout = "12\n"
            mock_res.stderr = ""
        elif "input" in kwargs:
            mock_res.stdout = b""
            mock_res.stderr = b""
        else:
            mock_res.stdout = "ok"
            mock_res.stderr = ""
        return mock_res

    monkeypatch.setattr(subprocess, "run", fake_restore_ok)
    summary = restore_backup(
        cfg,
        real_dir,
        target_db="mlflow_restore_drill",
        bucket_prefix="drill-",
        create_db=True,
    )
    assert summary["table_count"] == 12
    assert summary["restored_db"] == "mlflow_restore_drill"
    assert captured_recreate_cmd.count("-c") == 2
    assert 'DROP DATABASE IF EXISTS "mlflow_restore_drill";' in captured_recreate_cmd
    assert 'CREATE DATABASE "mlflow_restore_drill";' in captured_recreate_cmd

    # Nhánh restore không create_db và table_count không phải số
    def fake_restore_non_digit(cmd: list[str], **kwargs: object) -> MagicMock:
        mock_res = MagicMock()
        mock_res.returncode = 0
        if "SELECT COUNT(*)" in " ".join(cmd):
            mock_res.stdout = "N/A"
            mock_res.stderr = ""
        elif "input" in kwargs:
            mock_res.stdout = b""
            mock_res.stderr = b""
        else:
            mock_res.stdout = "ok"
            mock_res.stderr = ""
        return mock_res

    monkeypatch.setattr(subprocess, "run", fake_restore_non_digit)
    summary_no_create = restore_backup(cfg, real_dir, create_db=False)
    assert summary_no_create["table_count"] == 0

    # Các nhánh lỗi khi restore (create_db lỗi, psql lỗi, minio lỗi)
    def fake_create_db_fail(cmd: list[str], **kwargs: object) -> MagicMock:
        mock_res = MagicMock()
        mock_res.returncode = 1 if "CREATE DATABASE" in " ".join(cmd) else 0
        mock_res.stderr = "cannot create db"
        mock_res.stdout = ""
        return mock_res

    monkeypatch.setattr(subprocess, "run", fake_create_db_fail)
    with pytest.raises(RuntimeError, match=r"Không thể tạo mới database"):
        restore_backup(cfg, real_dir, create_db=True)

    def fake_psql_fail(cmd: list[str], **kwargs: object) -> MagicMock:
        mock_res = MagicMock()
        mock_res.returncode = 1 if "input" in kwargs else 0
        mock_res.stderr = b"syntax error" if "input" in kwargs else ""
        mock_res.stdout = b"" if "input" in kwargs else ""
        return mock_res

    monkeypatch.setattr(subprocess, "run", fake_psql_fail)
    with pytest.raises(RuntimeError, match=r"Lỗi khôi phục PostgreSQL"):
        restore_backup(cfg, real_dir)

    def fake_restore_minio_fail(cmd: list[str], **kwargs: object) -> MagicMock:
        mock_res = MagicMock()
        is_mc = "pgsty/mc:latest" in cmd
        mock_res.returncode = 1 if is_mc else 0
        mock_res.stderr = "bucket denied" if is_mc else b""
        mock_res.stdout = "0\n" if "SELECT COUNT(*)" in " ".join(cmd) else b""
        return mock_res

    monkeypatch.setattr(subprocess, "run", fake_restore_minio_fail)
    with pytest.raises(RuntimeError, match=r"Lỗi khôi phục MinIO"):
        restore_backup(cfg, real_dir)

    # CLI main: backup, verify, restore (dry-run)
    env_file = tmp_path / ".env"
    env_file.write_text("MINIO_ROOT_USER=u\nMINIO_ROOT_PASSWORD=p\n", encoding="utf-8")
    cli_out = tmp_path / "cli_bak"
    assert (
        backup_main(
            [
                "backup",
                "--out-dir",
                str(cli_out),
                "--env-file",
                str(env_file),
                "--dry-run",
            ]
        )
        == 0
    )
    assert backup_main(["verify", "--backup-dir", str(cli_out)]) == 0
    assert (
        backup_main(
            [
                "restore",
                "--backup-dir",
                str(cli_out),
                "--env-file",
                str(env_file),
                "--dry-run",
            ]
        )
        == 0
    )
    assert (
        json.loads((cli_out / "manifest.json").read_text(encoding="utf-8"))[
            "postgres_file"
        ]
        == "postgres_mlflow.sql"
    )


# =====================================================================
# 3. KIỂM THỬ CẤU HÌNH HARDENING, SECRETS, PIPELINES & RUNBOOK
# =====================================================================
def test_module11_hardening_configs_and_runbook() -> None:
    """Đảm bảo không còn mật khẩu hardcode và đủ stage bảo mật, config scanner, runbook."""
    assert (PROJECT_ROOT / ".env.example").exists()
    assert (PROJECT_ROOT / ".hadolint.yaml").exists()
    assert (PROJECT_ROOT / ".gitleaks.toml").exists()

    gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert ".env" in gitignore
    assert "backups/" in gitignore

    data_compose_raw = (PROJECT_ROOT / "docker-compose.data.yml").read_text(
        encoding="utf-8"
    )
    assert "minioadmin123" not in data_compose_raw
    assert "mlflow_pass" not in data_compose_raw
    data_compose = yaml.safe_load(data_compose_raw)
    assert "minio" in data_compose["services"]
    assert "mlflow" in data_compose["services"]

    mon_compose_raw = (PROJECT_ROOT / "docker-compose.monitoring.yml").read_text(
        encoding="utf-8"
    )
    assert "admin123" not in mon_compose_raw
    assert "GF_SECURITY_ADMIN_PASSWORD" in mon_compose_raw

    jenkinsfile = (PROJECT_ROOT / "pipelines" / "Jenkinsfile").read_text(
        encoding="utf-8"
    )
    assert re.search(r"stage\('Security Scan \(Static\)'\)", jenkinsfile)
    assert re.search(r"stage\('Trivy Image Scan'\)", jenkinsfile)
    assert "gitleaks" in jenkinsfile
    assert "hadolint" in jenkinsfile
    assert "trivy" in jenkinsfile

    for jf_name in ("Jenkinsfile.train", "Jenkinsfile.retrain"):
        jf_text = (PROJECT_ROOT / "pipelines" / jf_name).read_text(encoding="utf-8")
        assert "minio-creds" in jf_text
        assert "minioadmin123" not in jf_text

    makefile = (PROJECT_ROOT / "Makefile").read_text(encoding="utf-8")
    for target in ("security-scan:", "backup:", "restore-drill:"):
        assert target in makefile

    runbook = (PROJECT_ROOT / "docs" / "runbook.md").read_text(encoding="utf-8")
    assert "backup_restore" in runbook
    assert "security_scan" in runbook
    assert "VisentHighErrorRate" in runbook
    assert "VisentModelNotLoaded" in runbook

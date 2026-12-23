"""CLI sao lưu, kiểm định checksum và diễn tập khôi phục PostgreSQL + MinIO (Module 11)."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

DEFAULT_BACKUP_ROOT = Path("backups")
DEFAULT_ENV_FILE = Path(".env")
DEFAULT_MINIO_BUCKETS: tuple[str, ...] = ("visent-dvc", "visent-mlflow")
MC_IMAGE = "pgsty/mc:latest"
_SAFE_DB_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True)
class BackupConfig:
    """Thông số kết nối container PostgreSQL và MinIO S3 phục vụ backup/restore."""

    pg_container: str
    pg_user: str
    pg_db: str
    minio_endpoint: str
    minio_user: str
    minio_password: str
    minio_buckets: tuple[str, ...]
    docker_network: str


@dataclass(frozen=True)
class BackupManifest:
    """Thông tin kiểm định toàn vẹn của một bản sao lưu Postgres + MinIO."""

    timestamp_utc: str
    postgres_file: str
    postgres_sha256: str
    postgres_bytes: int
    minio_buckets: list[str]
    minio_file_count: int
    minio_total_bytes: int


def load_env_file(env_path: Path) -> dict[str, str]:
    """Đọc các cặp KEY=VALUE từ file .env cục bộ, bỏ qua dòng trống và comment."""
    if not env_path.exists():
        return {}
    values: dict[str, str] = {}
    for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, raw_val = line.split("=", 1)
        clean_key = key.strip()
        clean_val = raw_val.strip()
        if (
            len(clean_val) >= 2
            and clean_val[0] == clean_val[-1]
            and clean_val[0] in {'"', "'"}
        ):
            clean_val = clean_val[1:-1]
        if clean_key:
            values[clean_key] = clean_val
    return values


def resolve_backup_config(
    env_path: Path = DEFAULT_ENV_FILE,
    pg_container: str = "visent-postgres",
    minio_endpoint: str = "http://minio:9000",
    docker_network: str = "visent-net",
    minio_buckets: tuple[str, ...] = DEFAULT_MINIO_BUCKETS,
) -> BackupConfig:
    """Tổng hợp cấu hình từ biến môi trường (ưu tiên) và file .env."""
    file_env = load_env_file(env_path)

    def _get(name: str, default: str = "") -> str:
        return os.environ.get(name) or file_env.get(name) or default

    minio_user = _get("MINIO_ROOT_USER")
    minio_password = _get("MINIO_ROOT_PASSWORD")
    if not minio_user or not minio_password:
        raise ValueError(
            "Thiếu MINIO_ROOT_USER hoặc MINIO_ROOT_PASSWORD trong biến môi trường hoặc file .env."
        )

    return BackupConfig(
        pg_container=pg_container,
        pg_user=_get("POSTGRES_USER", "mlflow"),
        pg_db=_get("POSTGRES_DB", "mlflow_db"),
        minio_endpoint=minio_endpoint,
        minio_user=minio_user,
        minio_password=minio_password,
        minio_buckets=minio_buckets,
        docker_network=docker_network,
    )


def compute_sha256(file_path: Path) -> str:
    """Tính mã băm SHA-256 cho file backup để phát hiện hư hỏng dữ liệu."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while chunk := fh.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def _count_files_and_bytes(root_dir: Path) -> tuple[int, int]:
    """Đếm tổng số file và dung lượng byte bên trong một thư mục backup MinIO."""
    file_count = 0
    total_bytes = 0
    if not root_dir.exists():
        return 0, 0
    for item in root_dir.rglob("*"):
        if item.is_file():
            file_count += 1
            total_bytes += item.stat().st_size
    return file_count, total_bytes


def backup_postgres(
    config: BackupConfig,
    output_sql: Path,
    dry_run: bool = False,
) -> tuple[str, int]:
    """Xuất toàn bộ cơ sở dữ liệu PostgreSQL (MLflow metadata) qua pg_dump."""
    output_sql.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "docker",
        "exec",
        config.pg_container,
        "pg_dump",
        "-U",
        config.pg_user,
        "-d",
        config.pg_db,
        "--clean",
        "--if-exists",
        "--no-owner",
    ]
    if dry_run:
        output_sql.write_text("-- DRY RUN POSTGRES DUMP\n", encoding="utf-8")
        return compute_sha256(output_sql), output_sql.stat().st_size

    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        err_text = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Lỗi pg_dump PostgreSQL ({proc.returncode}): {err_text}")
    if not proc.stdout.strip():
        raise RuntimeError("File pg_dump PostgreSQL trả về rỗng.")

    output_sql.write_bytes(proc.stdout)
    return compute_sha256(output_sql), len(proc.stdout)


def backup_minio(
    config: BackupConfig,
    minio_dir: Path,
    dry_run: bool = False,
) -> tuple[int, int]:
    """Sao lưu các bucket MinIO S3 ra thư mục cục bộ bằng công cụ mc mirror."""
    minio_dir.mkdir(parents=True, exist_ok=True)
    for bucket in config.minio_buckets:
        (minio_dir / bucket).mkdir(parents=True, exist_ok=True)

    mirror_steps = " && ".join(
        f'mc mirror --overwrite "local/{bucket}" "/backup/{bucket}"'
        for bucket in config.minio_buckets
    )
    shell_cmd = (
        f'mc alias set local "{config.minio_endpoint}" '
        '"$MINIO_ROOT_USER" "$MINIO_ROOT_PASSWORD" && ' + mirror_steps
    )
    cmd = [
        "docker",
        "run",
        "--rm",
        "--network",
        config.docker_network,
        "-e",
        f"MINIO_ROOT_USER={config.minio_user}",
        "-e",
        f"MINIO_ROOT_PASSWORD={config.minio_password}",
        "-v",
        f"{minio_dir.resolve()}:/backup",
        "--entrypoint",
        "/bin/sh",
        MC_IMAGE,
        "-c",
        shell_cmd,
    ]
    if dry_run:
        return _count_files_and_bytes(minio_dir)

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip()
        raise RuntimeError(f"Lỗi sao lưu MinIO ({proc.returncode}): {detail}")
    return _count_files_and_bytes(minio_dir)


def create_backup(
    config: BackupConfig,
    out_dir: Path,
    dry_run: bool = False,
) -> BackupManifest:
    """Thực hiện sao lưu đồng bộ PostgreSQL + MinIO và ghi manifest.json kèm SHA-256."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sql_filename = "postgres_mlflow.sql"
    pg_sha256, pg_bytes = backup_postgres(config, out_dir / sql_filename, dry_run)
    minio_count, minio_bytes = backup_minio(config, out_dir / "minio", dry_run)

    manifest = BackupManifest(
        timestamp_utc=datetime.now(UTC).isoformat(),
        postgres_file=sql_filename,
        postgres_sha256=pg_sha256,
        postgres_bytes=pg_bytes,
        minio_buckets=list(config.minio_buckets),
        minio_file_count=minio_count,
        minio_total_bytes=minio_bytes,
    )
    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "timestamp_utc": manifest.timestamp_utc,
                "postgres_file": manifest.postgres_file,
                "postgres_sha256": manifest.postgres_sha256,
                "postgres_bytes": manifest.postgres_bytes,
                "minio_buckets": manifest.minio_buckets,
                "minio_file_count": manifest.minio_file_count,
                "minio_total_bytes": manifest.minio_total_bytes,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return manifest


def verify_backup(backup_dir: Path) -> BackupManifest:
    """Kiểm định tính toàn vẹn của bản sao lưu qua manifest.json, SHA-256 và số file."""
    manifest_path = backup_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy manifest.json trong thư mục backup: {backup_dir}"
        )

    raw = cast(dict[str, object], json.loads(manifest_path.read_text(encoding="utf-8")))
    pg_file = str(raw["postgres_file"])
    expected_sha = str(raw["postgres_sha256"])
    pg_path = backup_dir / pg_file
    if not pg_path.exists():
        raise FileNotFoundError(f"Thiếu file dump PostgreSQL: {pg_path}")

    actual_sha = compute_sha256(pg_path)
    if actual_sha != expected_sha:
        raise ValueError(
            f"Checksum SHA-256 không khớp cho {pg_file}: mong đợi {expected_sha}, thực tế {actual_sha}"
        )

    raw_buckets = raw.get("minio_buckets", [])
    buckets = (
        [str(item) for item in raw_buckets] if isinstance(raw_buckets, list) else []
    )
    minio_dir = backup_dir / "minio"
    for bucket in buckets:
        bucket_dir = minio_dir / bucket
        if not bucket_dir.is_dir():
            raise FileNotFoundError(f"Thiếu thư mục sao lưu bucket MinIO: {bucket_dir}")

    expected_count = int(str(raw["minio_file_count"]))
    actual_count, actual_bytes = _count_files_and_bytes(minio_dir)
    if actual_count != expected_count:
        raise ValueError(
            f"Số lượng file MinIO không khớp: mong đợi {expected_count}, thực tế {actual_count}"
        )

    return BackupManifest(
        timestamp_utc=str(raw["timestamp_utc"]),
        postgres_file=pg_file,
        postgres_sha256=actual_sha,
        postgres_bytes=int(str(raw["postgres_bytes"])),
        minio_buckets=buckets,
        minio_file_count=actual_count,
        minio_total_bytes=actual_bytes,
    )


def _validate_db_identifier(db_name: str) -> str:
    """Xác thực tên database PostgreSQL an toàn để ngăn chặn SQL injection."""
    clean = db_name.strip()
    if not _SAFE_DB_NAME_RE.match(clean):
        raise ValueError(
            f"Tên database không hợp lệ (chỉ cho phép chữ, số và dấu gạch dưới): {db_name}"
        )
    return clean


def restore_backup(
    config: BackupConfig,
    backup_dir: Path,
    target_db: str | None = None,
    bucket_prefix: str = "",
    create_db: bool = False,
    dry_run: bool = False,
) -> dict[str, object]:
    """Khôi phục PostgreSQL và MinIO từ bản sao lưu đã qua bước kiểm định checksum."""
    manifest = verify_backup(backup_dir)
    resolved_db = _validate_db_identifier(target_db or config.pg_db)
    sql_path = backup_dir / manifest.postgres_file
    minio_dir = backup_dir / "minio"
    restored_buckets = [f"{bucket_prefix}{bucket}" for bucket in manifest.minio_buckets]

    if dry_run:
        return {
            "dry_run": True,
            "restored_db": resolved_db,
            "table_count": 0,
            "restored_buckets": restored_buckets,
            "verified_sha256": manifest.postgres_sha256,
        }

    if create_db:
        # Tách DROP DATABASE và CREATE DATABASE thành 2 cờ -c riêng để psql không bọc vào transaction block
        recreate_proc = subprocess.run(
            [
                "docker",
                "exec",
                config.pg_container,
                "psql",
                "-v",
                "ON_ERROR_STOP=1",
                "-U",
                config.pg_user,
                "-d",
                "postgres",
                "-c",
                f'DROP DATABASE IF EXISTS "{resolved_db}";',
                "-c",
                f'CREATE DATABASE "{resolved_db}";',
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if recreate_proc.returncode != 0:
            raise RuntimeError(
                f"Không thể tạo mới database '{resolved_db}': {recreate_proc.stderr.strip()}"
            )

    restore_proc = subprocess.run(
        [
            "docker",
            "exec",
            "-i",
            config.pg_container,
            "psql",
            "-v",
            "ON_ERROR_STOP=1",
            "-U",
            config.pg_user,
            "-d",
            resolved_db,
        ],
        input=sql_path.read_bytes(),
        capture_output=True,
        check=False,
    )
    if restore_proc.returncode != 0:
        err_text = restore_proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Lỗi khôi phục PostgreSQL vào '{resolved_db}': {err_text}")

    count_proc = subprocess.run(
        [
            "docker",
            "exec",
            config.pg_container,
            "psql",
            "-t",
            "-A",
            "-U",
            config.pg_user,
            "-d",
            resolved_db,
            "-c",
            "SELECT COUNT(*) FROM information_schema.tables WHERE table_schema = 'public';",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    raw_count = count_proc.stdout.strip()
    table_count = int(raw_count) if raw_count.isdigit() else 0

    mirror_steps = " && ".join(
        f'mc mb --ignore-existing "local/{bucket_prefix}{bucket}" && '
        f'mc mirror --overwrite "/backup/{bucket}" "local/{bucket_prefix}{bucket}"'
        for bucket in manifest.minio_buckets
    )
    shell_cmd = (
        f'mc alias set local "{config.minio_endpoint}" '
        '"$MINIO_ROOT_USER" "$MINIO_ROOT_PASSWORD" && ' + mirror_steps
    )
    minio_proc = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--network",
            config.docker_network,
            "-e",
            f"MINIO_ROOT_USER={config.minio_user}",
            "-e",
            f"MINIO_ROOT_PASSWORD={config.minio_password}",
            "-v",
            f"{minio_dir.resolve()}:/backup:ro",
            "--entrypoint",
            "/bin/sh",
            MC_IMAGE,
            "-c",
            shell_cmd,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if minio_proc.returncode != 0:
        detail = minio_proc.stderr.strip() or minio_proc.stdout.strip()
        raise RuntimeError(f"Lỗi khôi phục MinIO ({minio_proc.returncode}): {detail}")

    return {
        "dry_run": False,
        "restored_db": resolved_db,
        "table_count": table_count,
        "restored_buckets": restored_buckets,
        "verified_sha256": manifest.postgres_sha256,
    }


def main(argv: list[str] | None = None) -> int:
    """Điểm khởi chạy CLI sao lưu, kiểm định và khôi phục PostgreSQL + MinIO."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Sao lưu, kiểm định SHA-256 và khôi phục PostgreSQL + MinIO (Module 11)."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    backup_cmd = subparsers.add_parser("backup", help="Tạo bản sao lưu mới.")
    backup_cmd.add_argument("--out-dir", type=Path, default=None)
    backup_cmd.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    backup_cmd.add_argument("--dry-run", action="store_true")

    verify_cmd = subparsers.add_parser("verify", help="Kiểm định checksum bản backup.")
    verify_cmd.add_argument("--backup-dir", type=Path, required=True)

    restore_cmd = subparsers.add_parser(
        "restore", help="Khôi phục (hoặc diễn tập restore drill) từ bản backup."
    )
    restore_cmd.add_argument("--backup-dir", type=Path, required=True)
    restore_cmd.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    restore_cmd.add_argument("--target-db", type=str, default=None)
    restore_cmd.add_argument("--bucket-prefix", type=str, default="")
    restore_cmd.add_argument("--create-db", action="store_true")
    restore_cmd.add_argument("--dry-run", action="store_true")

    args = parser.parse_args(argv if argv is not None else [])

    if args.command == "verify":
        manifest = verify_backup(args.backup_dir)
        print(
            f"[VERIFY OK] PostgreSQL={manifest.postgres_file} "
            f"({manifest.postgres_bytes} bytes, sha256={manifest.postgres_sha256[:12]}...) "
            f"| MinIO files={manifest.minio_file_count}"
        )
        return 0

    config = resolve_backup_config(env_path=args.env_file)
    if args.command == "backup":
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        out_dir = args.out_dir or (DEFAULT_BACKUP_ROOT / stamp)
        manifest = create_backup(config, out_dir, dry_run=args.dry_run)
        print(
            f"[BACKUP OK] Thư mục={out_dir} | PG={manifest.postgres_bytes} bytes "
            f"| MinIO={manifest.minio_file_count} files"
        )
        return 0

    summary = restore_backup(
        config=config,
        backup_dir=args.backup_dir,
        target_db=args.target_db,
        bucket_prefix=args.bucket_prefix,
        create_db=args.create_db,
        dry_run=args.dry_run,
    )
    print(f"[RESTORE OK] {summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

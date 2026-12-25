"""CLI dựng lại toàn hệ thống ViSent MLOps từ con số 0 (bootstrap, up, verify, down, clean — Module 12)."""

import argparse
import json
import os
import secrets
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from ml.src.models.train import train_and_save
from ml.src.tracking import MlflowTracker
from scripts.backup_restore import load_env_file

DOCKER_NETWORK = "visent-net"
EXTERNAL_VOLUMES: tuple[str, ...] = ("visent_models", "visent_logs")
CLEANUP_VOLUMES: tuple[str, ...] = (
    "visent_models",
    "visent_logs",
    "visent_minio_data",
    "visent_postgres_data",
    "visent_prometheus_data",
    "visent_loki_data",
    "visent_grafana_data",
    "visent_hf_cache",
    "visent_jenkins_gpu_work",
)
COMPOSE_STACKS: tuple[tuple[str, tuple[str, ...], bool], ...] = (
    ("ci", ("docker", "compose", "-f", "docker-compose.ci.yml"), True),
    ("data", ("docker", "compose", "-f", "docker-compose.data.yml"), True),
    (
        "app",
        ("docker", "compose", "-p", "visent-app", "-f", "docker-compose.app.yml"),
        True,
    ),
    (
        "monitoring",
        ("docker", "compose", "-f", "docker-compose.monitoring.yml"),
        False,
    ),
)
GPU_STACK: tuple[str, ...] = ("docker", "compose", "-f", "docker-compose.gpu.yml")
HEALTH_ENDPOINTS: tuple[tuple[str, str], ...] = (
    ("visent-api /health", "http://localhost:8000/health"),
    ("visent-api /ready", "http://localhost:8000/ready"),
    ("visent-web", "http://localhost:8080/"),
    ("visent-mlflow", "http://localhost:5001/health"),
    ("visent-minio", "http://localhost:9000/minio/health/live"),
    ("visent-prometheus", "http://localhost:9090/-/ready"),
    ("visent-loki", "http://localhost:3100/ready"),
    ("visent-grafana", "http://localhost:3001/api/health"),
    ("visent-gitea", "http://localhost:3000/api/v1/version"),
    ("visent-jenkins", "http://localhost:8081/login"),
)


@dataclass(frozen=True)
class EndpointStatus:
    """Trạng thái kiểm tra sức khỏe của một endpoint dịch vụ sau khi khởi động."""

    name: str
    url: str
    healthy: bool
    status_code: int
    detail: str


def _run_cmd(cmd: list[str], dry_run: bool = False) -> subprocess.CompletedProcess[str]:
    """Thực thi lệnh hệ thống (hoặc mô phỏng khi bật dry_run)."""
    if dry_run:
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout=f"[DRY-RUN] {' '.join(cmd)}",
            stderr="",
        )
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def ensure_env_file(
    env_path: Path = Path(".env"),
    example_path: Path = Path(".env.example"),
) -> bool:
    """Đảm bảo tồn tại file .env không BOM; tự sinh mật khẩu ngẫu nhiên nếu tạo mới."""
    if env_path.exists():
        raw_bytes = env_path.read_bytes()
        if raw_bytes.startswith(b"\xef\xbb\xbf"):
            clean_text = raw_bytes.decode("utf-8-sig")
            env_path.write_text(clean_text, encoding="utf-8")
        return False

    if not example_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file mẫu môi trường: {example_path}")

    template = example_path.read_text(encoding="utf-8-sig")
    replacements = {
        "change_me_minio_user": "minioadmin",
        "change_me_minio_password": secrets.token_hex(12),
        "change_me_postgres_password": secrets.token_hex(12),
        "change_me_grafana_password": secrets.token_hex(12),
    }
    rendered = template
    for placeholder, value in replacements.items():
        rendered = rendered.replace(placeholder, value)

    env_path.write_text(rendered, encoding="utf-8")
    return True


def ensure_docker_prerequisites(dry_run: bool = False) -> list[list[str]]:
    """Tạo mạng visent-net và các Docker volume dùng chung nếu chưa tồn tại."""
    executed: list[list[str]] = []
    inspect_cmd = ["docker", "network", "inspect", DOCKER_NETWORK]
    inspect_res = _run_cmd(inspect_cmd, dry_run=dry_run)
    if inspect_res.returncode != 0 or dry_run:
        create_net = ["docker", "network", "create", DOCKER_NETWORK]
        net_res = _run_cmd(create_net, dry_run=dry_run)
        if net_res.returncode != 0:
            detail = net_res.stderr.strip() or net_res.stdout.strip()
            raise RuntimeError(
                f"Không thể tạo mạng Docker '{DOCKER_NETWORK}': {detail}"
            )
        executed.append(create_net)

    for volume_name in EXTERNAL_VOLUMES:
        vol_cmd = ["docker", "volume", "create", volume_name]
        vol_res = _run_cmd(vol_cmd, dry_run=dry_run)
        if vol_res.returncode != 0:
            detail = vol_res.stderr.strip() or vol_res.stdout.strip()
            raise RuntimeError(f"Không thể tạo volume Docker '{volume_name}': {detail}")
        executed.append(vol_cmd)

    return executed


def seed_baseline_model_volume(
    model_path: Path = Path("models/model.joblib"),
    dry_run: bool = False,
) -> list[list[str]]:
    """Huấn luyện baseline (nếu thiếu) và nạp vào volume visent_models cho lần chạy đầu."""
    if not model_path.exists() and not dry_run:
        train_and_save(model_path=model_path)

    helper = "visent-bootstrap-seeder"
    rm_cmd = ["docker", "rm", "-f", helper]
    create_cmd = [
        "docker",
        "create",
        "--name",
        helper,
        "-v",
        "visent_models:/models",
        "python:3.12-slim",
    ]
    cp_cmd = [
        "docker",
        "cp",
        str(model_path),
        f"{helper}:/models/model.joblib",
    ]

    _run_cmd(rm_cmd, dry_run=dry_run)
    create_res = _run_cmd(create_cmd, dry_run=dry_run)
    if create_res.returncode != 0:
        detail = create_res.stderr.strip() or create_res.stdout.strip()
        raise RuntimeError(f"Không thể tạo container nạp model tạm: {detail}")

    try:
        cp_res = _run_cmd(cp_cmd, dry_run=dry_run)
        if cp_res.returncode != 0:
            detail = cp_res.stderr.strip() or cp_res.stdout.strip()
            raise RuntimeError(f"Không thể chép model vào visent_models: {detail}")
    finally:
        _run_cmd(rm_cmd, dry_run=dry_run)

    return [create_cmd, cp_cmd, rm_cmd]


def bootstrap_system(
    env_path: Path = Path(".env"),
    example_path: Path = Path(".env.example"),
    model_path: Path = Path("models/model.joblib"),
    dry_run: bool = False,
) -> dict[str, object]:
    """Khởi tạo trọn bộ điều kiện nền trước khi bật hệ thống (idempotent)."""
    created_env = (
        False
        if dry_run and not env_path.exists()
        else ensure_env_file(env_path, example_path)
    )
    docker_cmds = ensure_docker_prerequisites(dry_run=dry_run)
    seed_cmds = seed_baseline_model_volume(model_path=model_path, dry_run=dry_run)
    return {
        "dry_run": dry_run,
        "env_created": created_env,
        "docker_commands": len(docker_cmds),
        "seed_commands": len(seed_cmds),
    }


def seed_mlflow_production_model(
    tracking_uri: str = "http://localhost:5001",
    model_name: str = "visent-sentiment",
    alias: str = "production",
    reload_url: str = "http://localhost:8000/model/reload",
    wait_retries: int = 15,
    wait_delay_sec: float = 2.0,
    dry_run: bool = False,
) -> dict[str, object]:
    """Tự động đăng ký mô hình baseline lên MLflow @production nếu Registry trống và reload API."""
    if dry_run:
        return {"seeded": False, "dry_run": True, "version": None}

    base_uri = tracking_uri.rstrip("/")
    for attempt in range(1, max(1, wait_retries) + 1):
        if check_endpoint("mlflow", f"{base_uri}/health", timeout=2.0).healthy:
            break
        if attempt < wait_retries and wait_delay_sec > 0:
            time.sleep(wait_delay_sec)

    tracker = MlflowTracker(base_uri)
    existing = tracker.get_model_version_by_alias(model_name, alias)
    if existing is not None:
        return {
            "seeded": False,
            "dry_run": False,
            "version": existing.version,
            "reloaded": False,
        }

    train_res = train_and_save(tracking_uri=base_uri, run_name="bootstrap_baseline")
    if not train_res.run_id or not train_res.artifact_uri:
        raise RuntimeError(
            "Không thể đăng ký mô hình baseline lên MLflow vì thiếu run_id hoặc artifact_uri."
        )

    source = f"{train_res.artifact_uri.rstrip('/')}/model.joblib"
    mv = tracker.register_model_version(
        model_name=model_name,
        run_id=train_res.run_id,
        source=source,
        tags={"stage": "bootstrap", "source": "capstone"},
        description="Mô hình baseline khởi tạo tự động bởi scripts/bootstrap.py",
    )
    tracker.set_model_alias(model_name, alias, mv.version)

    reloaded = False
    for attempt in range(1, max(1, wait_retries) + 1):
        try:
            req = urllib.request.Request(url=reload_url, data=b"", method="POST")
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                if 200 <= int(resp.status) < 300:
                    reloaded = True
                    break
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError):
            pass
        if attempt < wait_retries and wait_delay_sec > 0:
            time.sleep(wait_delay_sec)

    return {
        "seeded": True,
        "dry_run": False,
        "version": mv.version,
        "reloaded": reloaded,
    }


def start_stacks(
    with_gpu: bool = False,
    env_path: Path = Path(".env"),
    seed_mlflow: bool = True,
    dry_run: bool = False,
) -> list[str]:
    """Khởi động lần lượt các Compose stack theo đúng thứ tự phụ thuộc."""
    if not dry_run and not env_path.exists():
        raise FileNotFoundError(
            "Chưa có file .env. Hãy chạy lệnh bootstrap trước khi khởi động hệ thống."
        )

    started: list[str] = []
    for name, base_cmd, should_build in COMPOSE_STACKS:
        cmd = [*base_cmd, "up", "-d"]
        if should_build:
            cmd.append("--build")
        res = _run_cmd(cmd, dry_run=dry_run)
        if res.returncode != 0:
            detail = res.stderr.strip() or res.stdout.strip()
            raise RuntimeError(f"Không thể khởi động stack '{name}': {detail}")
        started.append(name)

    if with_gpu:
        file_env = load_env_file(env_path)
        agent_secret = (
            os.environ.get("JENKINS_AGENT_SECRET")
            or file_env.get("JENKINS_AGENT_SECRET")
            or ""
        )
        if agent_secret and not agent_secret.startswith("change_me_"):
            gpu_cmd = [*GPU_STACK, "up", "-d", "--build"]
            res = _run_cmd(gpu_cmd, dry_run=dry_run)
            if res.returncode != 0:
                detail = res.stderr.strip() or res.stdout.strip()
                raise RuntimeError(f"Không thể khởi động stack 'gpu': {detail}")
            started.append("gpu")

    if seed_mlflow:
        seed_mlflow_production_model(dry_run=dry_run)

    return started


def stop_stacks(
    remove_volumes: bool = False,
    dry_run: bool = False,
) -> list[str]:
    """Dừng các Compose stack theo thứ tự ngược lại và tùy chọn xóa sạch volume/network."""
    stopped: list[str] = []
    down_args = ["down", "-v"] if remove_volumes else ["down"]

    gpu_res = _run_cmd([*GPU_STACK, *down_args], dry_run=dry_run)
    if gpu_res.returncode == 0:
        stopped.append("gpu")

    for name, base_cmd, _ in reversed(COMPOSE_STACKS):
        _run_cmd([*base_cmd, *down_args], dry_run=dry_run)
        stopped.append(name)

    if remove_volumes:
        for volume_name in CLEANUP_VOLUMES:
            _run_cmd(["docker", "volume", "rm", "-f", volume_name], dry_run=dry_run)
        _run_cmd(["docker", "network", "rm", DOCKER_NETWORK], dry_run=dry_run)

    return stopped


def check_endpoint(
    name: str,
    url: str,
    timeout: float = 3.0,
) -> EndpointStatus:
    """Kiểm tra HTTP GET một endpoint sức khỏe của dịch vụ."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            status = int(resp.status)
            ok = 200 <= status < 400
            return EndpointStatus(
                name=name,
                url=url,
                healthy=ok,
                status_code=status,
                detail="OK" if ok else f"HTTP {status}",
            )
    except urllib.error.HTTPError as exc:
        return EndpointStatus(
            name=name,
            url=url,
            healthy=False,
            status_code=exc.code,
            detail=f"HTTP {exc.code}",
        )
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return EndpointStatus(
            name=name,
            url=url,
            healthy=False,
            status_code=0,
            detail=str(exc),
        )


def _check_predict_endpoint(predict_url: str, timeout: float = 5.0) -> EndpointStatus:
    """Gửi một câu review mẫu lên /predict để xác nhận suy luận end-to-end."""
    payload = json.dumps(
        {"text": "Sản phẩm đóng gói cẩn thận, giao hàng siêu nhanh!"}
    ).encode("utf-8")
    req = urllib.request.Request(
        url=predict_url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = int(resp.status)
            body = cast(dict[str, object], json.loads(resp.read().decode("utf-8")))
            has_fields = "label" in body and "confidence" in body
            healthy = status == 200 and has_fields
            detail = (
                f"label={body.get('label')} conf={body.get('confidence')}"
                if healthy
                else "Thiếu trường label/confidence"
            )
            return EndpointStatus(
                name="visent-api /predict",
                url=predict_url,
                healthy=healthy,
                status_code=status,
                detail=detail,
            )
    except (
        urllib.error.HTTPError,
        urllib.error.URLError,
        TimeoutError,
        OSError,
        json.JSONDecodeError,
    ) as exc:
        return EndpointStatus(
            name="visent-api /predict",
            url=predict_url,
            healthy=False,
            status_code=0,
            detail=str(exc),
        )


def verify_stack(
    endpoints: tuple[tuple[str, str], ...] = HEALTH_ENDPOINTS,
    predict_url: str = "http://localhost:8000/predict",
    retries: int = 1,
    retry_delay_sec: float = 2.0,
) -> tuple[bool, list[EndpointStatus]]:
    """Kiểm tra toàn bộ dịch vụ sống và chạy 1 lượt suy luận mẫu /predict."""
    attempts = max(1, retries)
    latest_results: list[EndpointStatus] = []

    for attempt in range(1, attempts + 1):
        latest_results = [check_endpoint(name, url) for name, url in endpoints]
        latest_results.append(_check_predict_endpoint(predict_url))
        if all(item.healthy for item in latest_results):
            return True, latest_results
        if attempt < attempts and retry_delay_sec > 0:
            time.sleep(retry_delay_sec)

    return all(item.healthy for item in latest_results), latest_results


def main(argv: list[str] | None = None) -> int:
    """Điểm khởi chạy CLI bootstrap / up / down / verify / clean cho Module 12 Capstone."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Quản lý vòng đời dựng lại toàn hệ thống ViSent MLOps (Module 12)."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    boot_cmd = subparsers.add_parser(
        "bootstrap", help="Khởi tạo .env, mạng, volume và model baseline."
    )
    boot_cmd.add_argument("--env-file", type=Path, default=Path(".env"))
    boot_cmd.add_argument("--example-file", type=Path, default=Path(".env.example"))
    boot_cmd.add_argument(
        "--model-path", type=Path, default=Path("models/model.joblib")
    )
    boot_cmd.add_argument("--dry-run", action="store_true")

    up_cmd = subparsers.add_parser("up", help="Khởi động toàn bộ Compose stack.")
    up_cmd.add_argument("--with-gpu", action="store_true")
    up_cmd.add_argument("--env-file", type=Path, default=Path(".env"))
    up_cmd.add_argument("--dry-run", action="store_true")

    down_cmd = subparsers.add_parser(
        "down", help="Dừng toàn bộ dịch vụ (giữ nguyên dữ liệu)."
    )
    down_cmd.add_argument("--dry-run", action="store_true")

    verify_cmd = subparsers.add_parser(
        "verify", help="Kiểm tra sức khỏe toàn bộ dịch vụ và /predict."
    )
    verify_cmd.add_argument("--retries", type=int, default=3)
    verify_cmd.add_argument("--retry-delay", type=float, default=3.0)

    clean_cmd = subparsers.add_parser(
        "clean", help="Xóa sạch toàn bộ container, volume và mạng để dựng lại từ đầu."
    )
    clean_cmd.add_argument("--yes", action="store_true")
    clean_cmd.add_argument("--dry-run", action="store_true")

    args = parser.parse_args(argv if argv is not None else [])

    if args.command == "bootstrap":
        summary = bootstrap_system(
            env_path=args.env_file,
            example_path=args.example_file,
            model_path=args.model_path,
            dry_run=args.dry_run,
        )
        print(f"[BOOTSTRAP OK] {summary}")
        return 0

    if args.command == "up":
        started = start_stacks(
            with_gpu=args.with_gpu,
            env_path=args.env_file,
            dry_run=args.dry_run,
        )
        print(f"[UP OK] Đã khởi động stack: {', '.join(started)}")
        return 0

    if args.command == "down":
        stopped = stop_stacks(remove_volumes=False, dry_run=args.dry_run)
        print(f"[DOWN OK] Đã dừng stack: {', '.join(stopped)}")
        return 0

    if args.command == "clean":
        if not args.yes and not args.dry_run:
            print(
                "[CẢNH BÁO] Lệnh clean sẽ XÓA SẠCH toàn bộ container và volume dữ liệu. "
                "Hãy truyền thêm cờ --yes để xác nhận."
            )
            return 2
        stopped = stop_stacks(remove_volumes=True, dry_run=args.dry_run)
        print(f"[CLEAN OK] Đã dọn sạch stack & volume: {', '.join(stopped)}")
        return 0

    all_ok, results = verify_stack(
        retries=args.retries, retry_delay_sec=args.retry_delay
    )
    print("=" * 72)
    print("  VISENT MLOPS — KIỂM TRA TỔNG THỂ HỆ THỐNG (MODULE 12 CAPSTONE)")
    print("=" * 72)
    for item in results:
        tag = "OK  " if item.healthy else "FAIL"
        print(f"  [{tag}] {item.name:<22} | {item.url:<36} | {item.detail}")
    print("=" * 72)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

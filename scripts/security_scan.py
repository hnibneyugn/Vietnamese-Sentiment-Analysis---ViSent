"""CLI chạy kiểm tra bảo mật cục bộ & CI (Hadolint, Gitleaks, Trivy FS/Image) cho Module 11."""

import argparse
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

DEFAULT_DOCKERFILES: tuple[str, ...] = (
    "Dockerfile.api",
    "Dockerfile.web",
    "Dockerfile.mlflow",
    "Dockerfile.jenkins",
    "Dockerfile.gpu-agent",
)
HADOLINT_IMAGE = "hadolint/hadolint:v2.12.0-alpine"
GITLEAKS_IMAGE = "zricethezav/gitleaks:v8.21.2"
TRIVY_IMAGE = "aquasec/trivy:0.58.1"
TRIVY_SKIP_DIRS: tuple[str, ...] = (
    "/src/.venv",
    "/src/.venv-ci",
    "/src/.venv-train",
    "/src/frontend/node_modules",
    "/src/models",
    "/src/backups",
    "/src/.git",
    "/src/.mypy_cache",
    "/src/.pytest_cache",
    "/src/.ruff_cache",
    "/src/reports",
)


@dataclass(frozen=True)
class ScanResult:
    """Kết quả một lượt quét bảo mật bằng Hadolint, Gitleaks hoặc Trivy."""

    tool: str
    target: str
    return_code: int
    passed: bool
    command: list[str]
    output: str


def build_hadolint_command(failure_threshold: str = "error") -> list[str]:
    """Tạo lệnh Docker chạy Hadolint đọc nội dung Dockerfile qua stdin."""
    return [
        "docker",
        "run",
        "--rm",
        "-i",
        HADOLINT_IMAGE,
        "hadolint",
        "--failure-threshold",
        failure_threshold,
        "-",
    ]


def build_gitleaks_command(source_dir: Path, use_git: bool = False) -> list[str]:
    """Tạo lệnh Docker chạy Gitleaks quét secret trong mã nguồn hoặc lịch sử Git."""
    abs_src = str(source_dir.resolve())
    cmd = [
        "docker",
        "run",
        "--rm",
        "-v",
        f"{abs_src}:/src:ro",
        GITLEAKS_IMAGE,
        "detect",
        "--source",
        "/src",
        "--redact",
        "--exit-code",
        "1",
    ]
    if not use_git:
        cmd.append("--no-git")
    return cmd


def build_trivy_fs_command(source_dir: Path, severity: str = "CRITICAL") -> list[str]:
    """Tạo lệnh Docker chạy Trivy quét lỗ hổng dependency trên filesystem (bỏ qua thư mục nặng)."""
    abs_src = str(source_dir.resolve())
    cmd = [
        "docker",
        "run",
        "--rm",
        "-v",
        f"{abs_src}:/src:ro",
        "-v",
        "trivy_cache:/root/.cache/",
        TRIVY_IMAGE,
        "fs",
        "--scanners",
        "vuln",
        "--severity",
        severity,
        "--ignore-unfixed",
        "--exit-code",
        "1",
    ]
    for skip_dir in TRIVY_SKIP_DIRS:
        cmd.extend(["--skip-dirs", skip_dir])
    cmd.append("/src")
    return cmd


def build_trivy_image_command(image_ref: str, severity: str = "CRITICAL") -> list[str]:
    """Tạo lệnh Docker chạy Trivy quét lỗ hổng trên Docker image đã build."""
    return [
        "docker",
        "run",
        "--rm",
        "-v",
        "/var/run/docker.sock:/var/run/docker.sock",
        "-v",
        "trivy_cache:/root/.cache/",
        TRIVY_IMAGE,
        "image",
        "--severity",
        severity,
        "--ignore-unfixed",
        "--exit-code",
        "1",
        image_ref,
    ]


def _execute_scan(
    tool: str,
    target: str,
    command: list[str],
    dry_run: bool = False,
    stdin_text: str | None = None,
) -> ScanResult:
    """Thực thi lệnh quét hoặc chỉ mô phỏng khi bật dry_run."""
    if dry_run:
        return ScanResult(
            tool=tool,
            target=target,
            return_code=0,
            passed=True,
            command=command,
            output=f"[DRY-RUN] {' '.join(command)}",
        )

    proc = subprocess.run(
        command,
        input=stdin_text,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    combined = (proc.stdout + "\n" + proc.stderr).strip()
    return ScanResult(
        tool=tool,
        target=target,
        return_code=proc.returncode,
        passed=proc.returncode == 0,
        command=command,
        output=combined,
    )


def run_hadolint(
    dockerfiles: list[Path],
    failure_threshold: str = "error",
    dry_run: bool = False,
) -> list[ScanResult]:
    """Chạy Hadolint kiểm tra danh sách Dockerfile; ném lỗi nếu file không tồn tại."""
    command = build_hadolint_command(failure_threshold=failure_threshold)
    results: list[ScanResult] = []
    for df in dockerfiles:
        if not df.exists():
            raise FileNotFoundError(f"Không tìm thấy Dockerfile để quét: {df}")
        content = df.read_text(encoding="utf-8")
        results.append(
            _execute_scan(
                tool="hadolint",
                target=str(df),
                command=command,
                dry_run=dry_run,
                stdin_text=content,
            )
        )
    return results


def run_gitleaks(
    source_dir: Path,
    use_git: bool = False,
    dry_run: bool = False,
) -> ScanResult:
    """Chạy Gitleaks phát hiện secret trong thư mục mã nguồn."""
    command = build_gitleaks_command(source_dir=source_dir, use_git=use_git)
    return _execute_scan(
        tool="gitleaks",
        target=str(source_dir),
        command=command,
        dry_run=dry_run,
    )


def run_trivy_fs(
    source_dir: Path,
    severity: str = "CRITICAL",
    dry_run: bool = False,
) -> ScanResult:
    """Chạy Trivy quét lỗ hổng filesystem và secret."""
    command = build_trivy_fs_command(source_dir=source_dir, severity=severity)
    return _execute_scan(
        tool="trivy-fs",
        target=str(source_dir),
        command=command,
        dry_run=dry_run,
    )


def run_trivy_image(
    image_ref: str,
    severity: str = "CRITICAL",
    dry_run: bool = False,
) -> ScanResult:
    """Chạy Trivy quét lỗ hổng trên Docker image."""
    command = build_trivy_image_command(image_ref=image_ref, severity=severity)
    return _execute_scan(
        tool="trivy-image",
        target=image_ref,
        command=command,
        dry_run=dry_run,
    )


def main(argv: list[str] | None = None) -> int:
    """Điểm khởi chạy CLI quét bảo mật cục bộ hoặc trong pipeline CI."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Chạy quét bảo mật Hardening (Hadolint, Gitleaks, Trivy FS/Image)."
    )
    parser.add_argument(
        "--mode",
        choices=["hadolint", "gitleaks", "trivy-fs", "trivy-image", "all"],
        default="all",
        help="Chọn công cụ quét bảo mật cần chạy (mặc định: all).",
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("."),
        help="Thư mục mã nguồn cần quét (mặc định: .).",
    )
    parser.add_argument(
        "--dockerfiles",
        nargs="+",
        type=Path,
        default=[Path(name) for name in DEFAULT_DOCKERFILES],
        help="Danh sách Dockerfile cho Hadolint.",
    )
    parser.add_argument(
        "--image",
        action="append",
        dest="images",
        default=[],
        help="Tên Docker image cần quét bằng Trivy (có thể truyền nhiều lần).",
    )
    parser.add_argument(
        "--severity",
        type=str,
        default="CRITICAL",
        help="Ngưỡng nghiêm trọng Trivy (mặc định: CRITICAL).",
    )
    parser.add_argument(
        "--use-git",
        action="store_true",
        help="Cho phép Gitleaks quét cả lịch sử commit Git.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Chỉ in lệnh quét mà không gọi Docker thật.",
    )
    args = parser.parse_args(argv if argv is not None else [])

    results: list[ScanResult] = []
    if args.mode in {"hadolint", "all"}:
        results.extend(run_hadolint(args.dockerfiles, dry_run=args.dry_run))
    if args.mode in {"gitleaks", "all"}:
        results.append(
            run_gitleaks(args.source, use_git=args.use_git, dry_run=args.dry_run)
        )
    if args.mode in {"trivy-fs", "all"}:
        results.append(
            run_trivy_fs(args.source, severity=args.severity, dry_run=args.dry_run)
        )
    if args.mode in {"trivy-image", "all"}:
        for image_ref in args.images:
            results.append(
                run_trivy_image(
                    image_ref=image_ref, severity=args.severity, dry_run=args.dry_run
                )
            )

    print("=" * 68)
    print("  VISENT MLOPS — BÁO CÁO QUÉT BẢO MẬT (MODULE 11)")
    print("=" * 68)
    all_passed = True
    for res in results:
        status = "PASS" if res.passed else "FAIL"
        print(f"  [{status}] {res.tool:<12} | {res.target}")
        if res.output:
            lines = res.output.splitlines()
            if res.passed:
                print(f"         {lines[0]}")
            else:
                for line in lines[-25:]:
                    print(f"         {line}")
        if not res.passed:
            all_passed = False
    print("=" * 68)
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

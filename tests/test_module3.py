"""Bộ kiểm thử cấu hình CI đầu tiên với Jenkins cho Module 3."""

import re
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_dockerfile_jenkins_has_docker_cli_and_python() -> None:
    """Kiểm tra Dockerfile.jenkins có tích hợp Docker CLI, Compose v2 và Python 3."""
    content = (PROJECT_ROOT / "Dockerfile.jenkins").read_text(encoding="utf-8")
    assert re.search(r"FROM\s+jenkins/jenkins:lts-jdk17", content)
    assert re.search(r"COPY\s+--from=docker:cli\s+/usr/local/bin/docker", content)
    assert re.search(r"python3-venv", content)


def test_docker_compose_ci_mounts_jenkins_home_and_docker_sock() -> None:
    """Kiểm tra docker-compose.ci.yml lưu trữ bền vững jenkins_home và gắn docker.sock."""
    compose_path = PROJECT_ROOT / "docker-compose.ci.yml"
    data = yaml.safe_load(compose_path.read_text(encoding="utf-8"))

    jenkins_svc = data.get("services", {}).get("jenkins", {})
    volumes = jenkins_svc.get("volumes", [])

    assert "jenkins_home:/var/jenkins_home" in volumes
    assert "/var/run/docker.sock:/var/run/docker.sock" in volumes
    assert "./:/workspace/visent:ro" in volumes
    assert "jenkins_home" in data.get("volumes", {})


def test_jenkinsfile_stages_and_coverage_gate() -> None:
    """Kiểm tra pipelines/Jenkinsfile có đủ 4 stage, ngưỡng coverage >= 90% và xuất báo cáo JUnit."""
    content = (PROJECT_ROOT / "pipelines" / "Jenkinsfile").read_text(encoding="utf-8")

    assert re.search(r"stage\('Checkout'\)", content)
    assert re.search(r"stage\('Setup & Lint'\)", content)
    assert re.search(r"stage\('Test & Coverage'\)", content)
    assert re.search(r"stage\('Build Docker Images'\)", content)

    assert re.search(r"ruff\s+check\s+backend\s+ml\s+scripts\s+tests", content)
    assert re.search(r"--cov-fail-under=90", content)
    assert re.search(r"--junitxml=reports/junit\.xml", content)
    assert re.search(
        r"junit\s+allowEmptyResults:\s*true,\s*testResults:\s*'reports/junit\.xml'",
        content,
    )

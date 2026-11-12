"""Bộ kiểm thử cấu hình CD (Gitea, Registry, Webhook, Smoke Test & Rollback) cho Module 4."""

import re
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_docker_compose_ci_has_gitea_and_registry() -> None:
    """Kiểm tra docker-compose.ci.yml đã cấu hình Gitea, Docker Registry v2 và mạng visent-net."""
    compose_path = PROJECT_ROOT / "docker-compose.ci.yml"
    data = yaml.safe_load(compose_path.read_text(encoding="utf-8"))

    services = data.get("services", {})
    assert "jenkins" in services
    assert "gitea" in services
    assert "registry" in services

    gitea_svc = services["gitea"]
    reg_svc = services["registry"]

    assert re.search(r"^gitea/gitea:", str(gitea_svc.get("image", "")))
    assert any(
        "GITEA__webhook__ALLOWED_HOST_LIST=*" in str(env)
        for env in gitea_svc.get("environment", [])
    )
    assert str(reg_svc.get("image", "")).startswith("registry:2")
    assert "visent-net" in data.get("networks", {})


def test_jenkinsfile_has_cd_stages_and_credentials() -> None:
    """Kiểm tra Jenkinsfile có đủ các stage Push to Registry, Deploy Staging, Smoke Test và Credentials."""
    content = (PROJECT_ROOT / "pipelines" / "Jenkinsfile").read_text(encoding="utf-8")

    assert re.search(r"stage\('Push to Registry'\)", content)
    assert re.search(r"stage\('Deploy Staging'\)", content)
    assert re.search(r"stage\('Smoke Test'\)", content)
    assert re.search(r"credentialsId:\s*'registry-creds'", content)
    assert re.search(r"git rev-parse --short HEAD", content)
    assert re.search(
        r"docker push \$\{REGISTRY_URL\}/visent-api:\$\{IMAGE_TAG\}", content
    )


def test_rollback_script_exists_and_valid() -> None:
    """Kiểm tra script scripts/rollback.sh tồn tại và sử dụng IMAGE_TAG cùng docker compose."""
    rollback_path = PROJECT_ROOT / "scripts" / "rollback.sh"
    assert rollback_path.exists()

    content = rollback_path.read_text(encoding="utf-8")
    assert re.search(r"git rev-parse --short HEAD~1", content)
    assert re.search(
        r"docker compose -p visent-app -f docker-compose\.app\.yml up -d", content
    )

#!/usr/bin/env bash
# Script khôi phục (Rollback) môi trường Staging về một tag Git SHA trước đó (Module 4)
# Cách dùng:
#   ./scripts/rollback.sh <git_short_sha>
#   Nếu không truyền tham số, script tự động lấy mã SHA của commit liền trước (HEAD~1)

set -euo pipefail

REGISTRY_URL="${REGISTRY_URL:-localhost:5000}"
TARGET_TAG="${1:-$(git rev-parse --short HEAD~1)}"

echo "================================================================"
echo "  VISENT MLOPS — ROLLBACK STAGING VỀ TAG: ${TARGET_TAG}"
echo "================================================================"

docker rm -f visent-api visent-web 2>/dev/null || true
IMAGE_TAG="${TARGET_TAG}" REGISTRY_URL="${REGISTRY_URL}" \
    docker compose -p visent-app -f docker-compose.app.yml up -d --pull always

echo "Đang kiểm tra /health sau khi Rollback..."
for attempt in $(seq 1 10); do
    if curl -fsS "http://localhost:8000/health" | grep -q '"status":"ok"'; then
        echo "✅ Rollback thành công về phiên bản ${TARGET_TAG}!"
        exit 0
    fi
    sleep 2
done

echo "❌ Rollback thất bại: dịch vụ chưa trả về trạng thái ok."
exit 1


"""Bộ kiểm thử toàn diện cho Module 9: Prometheus Metrics, Structured JSON Logging, Chaos Testing & Monitoring Stack."""

import asyncio
import json
from collections.abc import Awaitable, Callable
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock

import pytest
import yaml
from fastapi import HTTPException, Request, Response

from backend.api.main import (
    metrics_endpoint,
    observability_middleware,
    predict_sentiment,
)
from backend.api.observability import (
    PROMETHEUS_CONTENT_TYPE,
    PrometheusMetricsStore,
    _format_labels,
    apply_chaos_if_configured,
    generate_request_id,
    get_chaos_config,
    log_request_event,
    metrics_store,
)
from backend.api.schemas import PredictRequest

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# =====================================================================
# 1. KIỂM THỬ PROMETHEUS METRICS STORE (backend/api/observability.py)
# =====================================================================
def test_prometheus_metrics_store_and_formatting() -> None:
    """Kiểm tra ghi nhận Counter, Gauge, Histogram, label escaping và định dạng Prometheus 0.0.4."""
    assert _format_labels({}) == ""
    assert _format_labels({"msg": 'a"b\\c\nd'}) == '{msg="a\\"b\\\\c\\nd"}'

    store = PrometheusMetricsStore()
    store.inc_in_progress()
    store.dec_in_progress()
    store.dec_in_progress()  # Kiểm tra không âm dưới 0
    store.set_model_loaded(True)

    store.record_http_request("post", "/predict", 200, 0.04)
    store.record_http_request("post", "/predict", 500, 0.8)
    store.record_prediction("positive", 0.92, model_version="8")
    store.record_prediction("negative", 0.78, model_version="")

    rendered = store.render_prometheus()
    assert "# TYPE visent_http_requests_total counter" in rendered
    assert (
        'visent_http_requests_total{method="POST",path="/predict",status="200"} 1'
        in rendered
    )
    assert (
        'visent_http_requests_total{method="POST",path="/predict",status="500"} 1'
        in rendered
    )
    assert "# TYPE visent_http_request_duration_seconds histogram" in rendered
    assert (
        'visent_http_request_duration_seconds_count{method="POST",path="/predict"} 2'
        in rendered
    )
    assert (
        'visent_http_request_duration_seconds_bucket{method="POST",path="/predict",le="+Inf"} 2'
        in rendered
    )
    assert 'visent_predictions_total{label="positive",model_version="8"} 1' in rendered
    assert (
        'visent_predictions_total{label="negative",model_version="local"} 1' in rendered
    )
    assert "visent_model_loaded 1" in rendered

    store.set_model_loaded(False)
    assert "visent_model_loaded 0" in store.render_prometheus()

    store.reset()
    empty_rendered = store.render_prometheus()
    assert "visent_http_requests_in_progress 0" in empty_rendered
    assert "visent_prediction_confidence_count 0" in empty_rendered


# =====================================================================
# 2. KIỂM THỬ STRUCTURED LOGGING & CHAOS TESTING
# =====================================================================
def test_structured_logging_and_request_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kiểm tra sinh X-Request-ID, ghi log JSON ra file và xử lý an toàn khi OSError."""
    assert generate_request_id("  req-custom-99  ") == "req-custom-99"
    assert len(generate_request_id("   ")) == 12
    assert len(generate_request_id(None)) == 12

    log_file = tmp_path / "logs" / "api.log"
    monkeypatch.setenv("LOG_FILE", str(log_file))

    ev_ok = log_request_event(
        request_id="req-1",
        method="post",
        path="/predict",
        status_code=200,
        latency_ms=12.345,
        label="positive",
        confidence=0.95,
        model_version="8",
    )
    assert ev_ok["level"] == "INFO"
    assert ev_ok["latency_ms"] == 12.35

    ev_warn = log_request_event(
        request_id="req-2",
        method="post",
        path="/predict",
        status_code=422,
        latency_ms=1.2,
    )
    assert ev_warn["level"] == "WARNING"

    ev_err = log_request_event(
        request_id="req-3",
        method="post",
        path="/predict",
        status_code=500,
        latency_ms=505.0,
        error="Chaos error",
        log_file_path=log_file,
    )
    assert ev_err["level"] == "ERROR"

    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3
    parsed_first = json.loads(lines[0])
    assert parsed_first["request_id"] == "req-1"
    assert parsed_first["label"] == "positive"

    # Nhánh không có LOG_FILE và nhánh gặp OSError khi path là thư mục
    monkeypatch.delenv("LOG_FILE", raising=False)
    log_request_event(
        request_id="req-4",
        method="get",
        path="/health",
        status_code=200,
        latency_ms=0.5,
    )
    bad_dir = tmp_path / "existing_dir"
    bad_dir.mkdir()
    log_request_event(
        request_id="req-5",
        method="get",
        path="/health",
        status_code=200,
        latency_ms=0.5,
        log_file_path=bad_dir,
    )


def test_chaos_fault_injection(monkeypatch: pytest.MonkeyPatch) -> None:
    """Kiểm tra cấu hình CHAOS_SLEEP_MS, CHAOS_ERROR_RATE hợp lệ / sai định dạng và kích hoạt lỗi 500."""
    monkeypatch.delenv("CHAOS_SLEEP_MS", raising=False)
    monkeypatch.delenv("CHAOS_ERROR_RATE", raising=False)
    assert get_chaos_config() == (0.0, 0.0)
    apply_chaos_if_configured()

    monkeypatch.setenv("CHAOS_SLEEP_MS", "invalid")
    monkeypatch.setenv("CHAOS_ERROR_RATE", "not_a_float")
    assert get_chaos_config() == (0.0, 0.0)

    sleep_calls: list[float] = []
    monkeypatch.setattr("backend.api.observability.time.sleep", sleep_calls.append)
    monkeypatch.setenv("CHAOS_SLEEP_MS", "250")
    monkeypatch.setenv("CHAOS_ERROR_RATE", "0.5")
    assert get_chaos_config() == (250.0, 0.5)

    # Không ném lỗi nếu ngẫu nhiên >= error_rate
    apply_chaos_if_configured(rng_value=0.8)
    assert sleep_calls == [0.25]

    # Ném HTTP 500 nếu ngẫu nhiên < error_rate
    with pytest.raises(HTTPException) as exc_info:
        apply_chaos_if_configured(rng_value=0.1)
    assert exc_info.value.status_code == 500


# =====================================================================
# 3. KIỂM THỬ MIDDLEWARE, /metrics VÀ /predict TRONG FASTAPI
# =====================================================================
def test_observability_middleware_and_metrics_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kiểm tra middleware thu thập metrics, bỏ qua /metrics, xử lý exception và predict_sentiment."""
    metrics_store.reset()
    log_file = tmp_path / "middleware.log"
    monkeypatch.setenv("LOG_FILE", str(log_file))
    monkeypatch.delenv("CHAOS_SLEEP_MS", raising=False)
    monkeypatch.delenv("CHAOS_ERROR_RATE", raising=False)

    # 1. Request thường qua middleware
    req_ok = SimpleNamespace(
        url=SimpleNamespace(path="/predict"),
        method="POST",
        headers={"x-request-id": "trace-m9-001"},
        state=SimpleNamespace(),
    )

    async def call_next_ok(_req: object) -> Response:
        req_ok.state.pred_label = "positive"
        req_ok.state.pred_confidence = 0.99
        req_ok.state.pred_model_version = "9"
        return Response(content="ok", status_code=200)

    res_ok = asyncio.run(
        observability_middleware(
            cast(Request, req_ok),
            cast(Callable[[Request], Awaitable[Response]], call_next_ok),
        )
    )
    assert res_ok.headers["X-Request-ID"] == "trace-m9-001"

    # 2. Request tới /metrics được bỏ qua không đếm vào metrics
    req_metrics = SimpleNamespace(
        url=SimpleNamespace(path="/metrics"),
        method="GET",
        headers={},
        state=SimpleNamespace(),
    )

    async def call_next_metrics(_req: object) -> Response:
        return Response(content="metrics", status_code=200)

    asyncio.run(
        observability_middleware(
            cast(Request, req_metrics),
            cast(Callable[[Request], Awaitable[Response]], call_next_metrics),
        )
    )

    # 3. Request bị exception trong call_next phải ghi nhận status 500
    req_err = SimpleNamespace(
        url=SimpleNamespace(path="/predict"),
        method="POST",
        headers={},
        state=SimpleNamespace(),
    )

    async def call_next_err(_req: object) -> Response:
        raise RuntimeError("Lỗi nội bộ")

    with pytest.raises(RuntimeError, match=r"Lỗi nội bộ"):
        asyncio.run(
            observability_middleware(
                cast(Request, req_err),
                cast(Callable[[Request], Awaitable[Response]], call_next_err),
            )
        )

    # 4. Gọi predict_sentiment trực tiếp để kiểm tra record_prediction
    fake_model = MagicMock()
    fake_model.classes_ = ["negative", "neutral", "positive"]
    fake_model.predict_proba.return_value = [[0.05, 0.05, 0.9]]
    req_pred = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(model=fake_model, model_version="9")),
        state=SimpleNamespace(),
    )
    pred_res = predict_sentiment(
        PredictRequest(text="Sản phẩm đóng gói cẩn thận rất hài lòng"),
        cast(Request, req_pred),
    )
    assert pred_res.label == "positive"

    # 5. Gọi endpoint /metrics
    metrics_resp = metrics_endpoint()
    assert metrics_resp.media_type == PROMETHEUS_CONTENT_TYPE
    body_text = bytes(metrics_resp.body).decode("utf-8")
    assert (
        'visent_http_requests_total{method="POST",path="/predict",status="200"} 1'
        in body_text
    )
    assert (
        'visent_http_requests_total{method="POST",path="/predict",status="500"} 1'
        in body_text
    )
    assert 'visent_predictions_total{label="positive",model_version="9"} 1' in body_text
    assert "/metrics" not in body_text


# =====================================================================
# 4. KIỂM THỬ CẤU HÌNH PROMETHEUS, LOKI, PROMTAIL, GRAFANA & K6
# =====================================================================
def test_monitoring_stack_configs_and_dashboards() -> None:
    """Kiểm tra docker-compose.monitoring.yml, Prometheus rules, Loki/Promtail, Grafana và k6."""
    mon_compose = yaml.safe_load(
        (PROJECT_ROOT / "docker-compose.monitoring.yml").read_text(encoding="utf-8")
    )
    services = mon_compose["services"]
    for svc in ("prometheus", "loki", "promtail", "grafana"):
        assert svc in services
    assert "3001:3000" in services["grafana"]["ports"]

    prom_cfg = yaml.safe_load(
        (PROJECT_ROOT / "monitoring" / "prometheus" / "prometheus.yml").read_text(
            encoding="utf-8"
        )
    )
    scrape_jobs = [job["job_name"] for job in prom_cfg["scrape_configs"]]
    assert "visent-api" in scrape_jobs

    alerts_cfg = yaml.safe_load(
        (PROJECT_ROOT / "monitoring" / "prometheus" / "alert_rules.yml").read_text(
            encoding="utf-8"
        )
    )
    alert_names = [rule["alert"] for rule in alerts_cfg["groups"][0]["rules"]]
    assert "VisentHighErrorRate" in alert_names
    assert "VisentHighLatencyP95" in alert_names
    assert "VisentModelNotLoaded" in alert_names

    loki_cfg = yaml.safe_load(
        (PROJECT_ROOT / "monitoring" / "loki" / "loki-config.yml").read_text(
            encoding="utf-8"
        )
    )
    assert loki_cfg["server"]["http_listen_port"] == 3100

    promtail_cfg = yaml.safe_load(
        (PROJECT_ROOT / "monitoring" / "promtail" / "promtail-config.yml").read_text(
            encoding="utf-8"
        )
    )
    assert promtail_cfg["clients"][0]["url"] == "http://loki:3100/loki/api/v1/push"

    ds_cfg = yaml.safe_load(
        (
            PROJECT_ROOT
            / "monitoring"
            / "grafana"
            / "provisioning"
            / "datasources"
            / "datasources.yml"
        ).read_text(encoding="utf-8")
    )
    ds_types = {item["type"] for item in ds_cfg["datasources"]}
    assert {"prometheus", "loki"} == ds_types

    dash_json = json.loads(
        (
            PROJECT_ROOT
            / "monitoring"
            / "grafana"
            / "dashboards"
            / "visent-overview.json"
        ).read_text(encoding="utf-8")
    )
    assert len(dash_json["panels"]) == 6

    k6_script = (PROJECT_ROOT / "monitoring" / "k6" / "load_test.js").read_text(
        encoding="utf-8"
    )
    assert "X-Request-ID" in k6_script
    assert "/predict" in k6_script

    app_compose = yaml.safe_load(
        (PROJECT_ROOT / "docker-compose.app.yml").read_text(encoding="utf-8")
    )
    assert "visent_logs" in app_compose["volumes"]
    assert any(
        "LOG_FILE" in str(e) for e in app_compose["services"]["api"]["environment"]
    )

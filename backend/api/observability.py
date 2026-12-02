"""Mô-đun thu thập chỉ số Prometheus, ghi log JSON có cấu trúc và Chaos Testing cho FastAPI (Module 9)."""

import json
import os
import random
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from fastapi import HTTPException, status

PROMETHEUS_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"
LATENCY_BUCKETS: tuple[float, ...] = (
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
)
CONFIDENCE_BUCKETS: tuple[float, ...] = (
    0.1,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9,
    1.0,
)


def _escape_label(value: str) -> str:
    """Thoát ký tự đặc biệt trong giá trị nhãn theo chuẩn Prometheus 0.0.4."""
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _format_labels(labels: dict[str, str]) -> str:
    """Định dạng từ điển nhãn thành chuỗi `{k=\"v\"}` chuẩn Prometheus."""
    if not labels:
        return ""
    pairs = [f'{key}="{_escape_label(val)}"' for key, val in labels.items()]
    return "{" + ",".join(pairs) + "}"


class PrometheusMetricsStore:
    """Bộ lưu trữ chỉ số giám sát an toàn đa luồng (thread-safe) xuất chuẩn Prometheus."""

    def __init__(self) -> None:
        """Khởi tạo các bộ đếm Counter, Gauge và Histogram mặc định."""
        self._lock = threading.Lock()
        self._http_requests: dict[tuple[str, str, str], int] = {}
        self._latency_buckets: dict[tuple[str, str], list[int]] = {}
        self._latency_sum: dict[tuple[str, str], float] = {}
        self._latency_count: dict[tuple[str, str], int] = {}
        self._in_progress: int = 0
        self._predictions: dict[tuple[str, str], int] = {}
        self._confidence_buckets: list[int] = [0] * len(CONFIDENCE_BUCKETS)
        self._confidence_sum: float = 0.0
        self._confidence_count: int = 0
        self._model_loaded: int = 0
        self._feedbacks: dict[str, int] = {}

    def reset(self) -> None:
        """Đặt lại toàn bộ bộ đếm về trạng thái ban đầu (hữu ích khi kiểm thử)."""
        with self._lock:
            self._http_requests.clear()
            self._latency_buckets.clear()
            self._latency_sum.clear()
            self._latency_count.clear()
            self._in_progress = 0
            self._predictions.clear()
            self._confidence_buckets = [0] * len(CONFIDENCE_BUCKETS)
            self._confidence_sum = 0.0
            self._confidence_count = 0
            self._model_loaded = 0
            self._feedbacks.clear()

    def inc_in_progress(self) -> None:
        """Tăng số request đang được xử lý đồng thời lên 1."""
        with self._lock:
            self._in_progress += 1

    def dec_in_progress(self) -> None:
        """Giảm số request đang xử lý đồng thời (không nhỏ hơn 0)."""
        with self._lock:
            self._in_progress = max(0, self._in_progress - 1)

    def set_model_loaded(self, loaded: bool) -> None:
        """Cập nhật trạng thái đã nạp mô hình vào RAM (1 hoặc 0)."""
        with self._lock:
            self._model_loaded = 1 if loaded else 0

    def record_http_request(
        self,
        method: str,
        path: str,
        status_code: int,
        duration_seconds: float,
    ) -> None:
        """Ghi nhận một HTTP request vào bộ đếm lưu lượng và histogram độ trễ."""
        safe_duration = max(0.0, float(duration_seconds))
        norm_method = method.upper()
        req_key = (norm_method, path, str(status_code))
        lat_key = (norm_method, path)

        with self._lock:
            self._http_requests[req_key] = self._http_requests.get(req_key, 0) + 1
            if lat_key not in self._latency_buckets:
                self._latency_buckets[lat_key] = [0] * len(LATENCY_BUCKETS)
                self._latency_sum[lat_key] = 0.0
                self._latency_count[lat_key] = 0

            buckets = self._latency_buckets[lat_key]
            for idx, bound in enumerate(LATENCY_BUCKETS):
                if safe_duration <= bound:
                    buckets[idx] += 1
            self._latency_sum[lat_key] += safe_duration
            self._latency_count[lat_key] += 1

    def record_prediction(
        self,
        label: str,
        confidence: float,
        model_version: str = "local",
    ) -> None:
        """Ghi nhận phân bố nhãn dự đoán và độ tin cậy của mô hình ML."""
        clamped_conf = min(1.0, max(0.0, float(confidence)))
        pred_key = (label, model_version or "local")

        with self._lock:
            self._predictions[pred_key] = self._predictions.get(pred_key, 0) + 1
            for idx, bound in enumerate(CONFIDENCE_BUCKETS):
                if clamped_conf <= bound:
                    self._confidence_buckets[idx] += 1
            self._confidence_sum += clamped_conf
            self._confidence_count += 1

    def record_feedback_metric(self, is_correct: bool) -> None:
        """Ghi nhận số lượt phản hồi Đúng/Sai của người dùng vào bộ đếm Prometheus."""
        key = "true" if is_correct else "false"
        with self._lock:
            self._feedbacks[key] = self._feedbacks.get(key, 0) + 1

    def render_prometheus(self) -> str:
        """Xuất toàn bộ chỉ số dưới định dạng văn bản Prometheus 0.0.4."""
        lines: list[str] = []
        with self._lock:
            lines.append(
                "# HELP visent_http_requests_total Tổng số HTTP request nhận được theo method, path và status."
            )
            lines.append("# TYPE visent_http_requests_total counter")
            for (method, path, code), count in sorted(self._http_requests.items()):
                lbl = _format_labels({"method": method, "path": path, "status": code})
                lines.append(f"visent_http_requests_total{lbl} {count}")

            lines.append(
                "# HELP visent_http_request_duration_seconds Phân bố thời gian xử lý HTTP request (giây)."
            )
            lines.append("# TYPE visent_http_request_duration_seconds histogram")
            for (method, path), buckets in sorted(self._latency_buckets.items()):
                for bound, bucket_count in zip(LATENCY_BUCKETS, buckets, strict=True):
                    lbl = _format_labels(
                        {"method": method, "path": path, "le": str(bound)}
                    )
                    lines.append(
                        f"visent_http_request_duration_seconds_bucket{lbl} {bucket_count}"
                    )
                inf_lbl = _format_labels({"method": method, "path": path, "le": "+Inf"})
                total_cnt = self._latency_count[(method, path)]
                total_sum = self._latency_sum[(method, path)]
                pair_lbl = _format_labels({"method": method, "path": path})
                lines.append(
                    f"visent_http_request_duration_seconds_bucket{inf_lbl} {total_cnt}"
                )
                lines.append(
                    f"visent_http_request_duration_seconds_sum{pair_lbl} {total_sum:.6f}"
                )
                lines.append(
                    f"visent_http_request_duration_seconds_count{pair_lbl} {total_cnt}"
                )

            lines.append(
                "# HELP visent_http_requests_in_progress Số HTTP request đang xử lý đồng thời (Saturation)."
            )
            lines.append("# TYPE visent_http_requests_in_progress gauge")
            lines.append(f"visent_http_requests_in_progress {self._in_progress}")

            lines.append(
                "# HELP visent_predictions_total Tổng số lượt dự đoán theo nhãn cảm xúc và phiên bản model."
            )
            lines.append("# TYPE visent_predictions_total counter")
            for (label, ver), count in sorted(self._predictions.items()):
                lbl = _format_labels({"label": label, "model_version": ver})
                lines.append(f"visent_predictions_total{lbl} {count}")

            lines.append(
                "# HELP visent_prediction_confidence Phân bố độ tin cậy dự đoán của mô hình."
            )
            lines.append("# TYPE visent_prediction_confidence histogram")
            for bound, bucket_count in zip(
                CONFIDENCE_BUCKETS, self._confidence_buckets, strict=True
            ):
                lbl = _format_labels({"le": str(bound)})
                lines.append(f"visent_prediction_confidence_bucket{lbl} {bucket_count}")
            lines.append(
                f'visent_prediction_confidence_bucket{{le="+Inf"}} {self._confidence_count}'
            )
            lines.append(f"visent_prediction_confidence_sum {self._confidence_sum:.6f}")
            lines.append(f"visent_prediction_confidence_count {self._confidence_count}")

            lines.append(
                "# HELP visent_model_loaded Trạng thái sẵn sàng của mô hình trong RAM (1=đã nạp, 0=chưa nạp)."
            )
            lines.append("# TYPE visent_model_loaded gauge")
            lines.append(f"visent_model_loaded {self._model_loaded}")

            lines.append(
                "# HELP visent_feedback_total Tổng số lượt phản hồi Đúng/Sai từ người dùng."
            )
            lines.append("# TYPE visent_feedback_total counter")
            for is_corr, count in sorted(self._feedbacks.items()):
                lbl = _format_labels({"is_correct": is_corr})
                lines.append(f"visent_feedback_total{lbl} {count}")

        return "\n".join(lines) + "\n"


metrics_store = PrometheusMetricsStore()


def generate_request_id(header_value: str | None = None) -> str:
    """Tạo mã định danh request duy nhất hoặc giữ nguyên từ header X-Request-ID."""
    if header_value is not None:
        cleaned = header_value.strip()
        if cleaned:
            return cleaned
    return uuid.uuid4().hex[:12]


def log_request_event(
    request_id: str,
    method: str,
    path: str,
    status_code: int,
    latency_ms: float,
    label: str | None = None,
    confidence: float | None = None,
    model_version: str | None = None,
    error: str | None = None,
    log_file_path: Path | None = None,
) -> dict[str, object]:
    """Ghi một dòng log JSON có cấu trúc ra stdout và tùy chọn ra file cho Promtail/Loki."""
    level = (
        "ERROR" if status_code >= 500 else ("WARNING" if status_code >= 400 else "INFO")
    )
    payload: dict[str, object] = {
        "timestamp": datetime.now(UTC).isoformat(),
        "level": level,
        "request_id": request_id,
        "method": method.upper(),
        "path": path,
        "status_code": status_code,
        "latency_ms": round(latency_ms, 2),
    }
    if label is not None:
        payload["label"] = label
    if confidence is not None:
        payload["confidence"] = confidence
    if model_version is not None:
        payload["model_version"] = model_version
    if error is not None:
        payload["error"] = error

    json_line = json.dumps(payload, ensure_ascii=False)
    print(json_line, flush=True)

    target_file = log_file_path
    if target_file is None:
        env_log = os.getenv("LOG_FILE", "").strip()
        if env_log:
            target_file = Path(env_log)

    if target_file is not None:
        try:
            target_file.parent.mkdir(parents=True, exist_ok=True)
            with target_file.open(mode="a", encoding="utf-8") as fh:
                fh.write(json_line + "\n")
        except OSError:
            pass

    return payload


def get_chaos_config() -> tuple[float, float]:
    """Đọc cấu hình Chaos Testing (CHAOS_SLEEP_MS và CHAOS_ERROR_RATE) từ biến môi trường."""
    raw_sleep = os.getenv("CHAOS_SLEEP_MS", "0").strip()
    raw_err = os.getenv("CHAOS_ERROR_RATE", "0.0").strip()
    try:
        sleep_ms = max(0.0, float(raw_sleep or "0"))
    except ValueError:
        sleep_ms = 0.0

    try:
        error_rate = min(1.0, max(0.0, float(raw_err or "0.0")))
    except ValueError:
        error_rate = 0.0

    return sleep_ms, error_rate


def apply_chaos_if_configured(rng_value: float | None = None) -> None:
    """Chèn độ trễ hoặc lỗi 500 giả lập nếu biến môi trường Chaos Testing được bật."""
    sleep_ms, error_rate = get_chaos_config()
    if sleep_ms > 0.0:
        time.sleep(sleep_ms / 1000.0)

    if error_rate > 0.0:
        sample = random.random() if rng_value is None else rng_value
        if sample < error_rate:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Lỗi giả lập (Chaos Testing) được kích hoạt để kiểm thử cảnh báo Prometheus.",
            )

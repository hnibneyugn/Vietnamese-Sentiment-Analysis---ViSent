"""Ứng dụng FastAPI phục vụ dự đoán cảm xúc tiếng Việt, hỗ trợ nạp model động từ MLflow Registry (Module 1, 2 & 7)."""

import os
import time
import urllib.error
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

import joblib
from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.responses import PlainTextResponse

from backend.api.feedback import (
    compute_feedback_stats,
    record_feedback,
    record_inference_sample,
)
from backend.api.observability import (
    PROMETHEUS_CONTENT_TYPE,
    apply_chaos_if_configured,
    generate_request_id,
    log_request_event,
    metrics_store,
)
from backend.api.schemas import (
    FeedbackRequest,
    FeedbackResponse,
    FeedbackStatsResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
    ReadyResponse,
    ReloadResponse,
    SentimentLabel,
)
from ml.src.models.onnx_runtime import load_classifier_from_bytes
from ml.src.models.train import DEFAULT_MODEL_PATH
from ml.src.preprocess import preprocess_text
from ml.src.tracking import DEFAULT_MODEL_NAME, MlflowTracker


class ProbabilisticClassifier(Protocol):
    """Giao diện kiểu cho mô hình phân loại có hỗ trợ predict_proba."""

    @property
    def classes_(self) -> list[str]:
        """Danh sách tên các lớp phân loại."""
        ...

    def predict_proba(self, raw_documents: list[str]) -> list[list[float]]:
        """Trả về ma trận xác suất của từng lớp cho mỗi văn bản."""
        ...


@dataclass(frozen=True)
class ModelLoadResult:
    """Kết quả quá trình nạp mô hình từ MLflow Registry hoặc file cục bộ."""

    model: ProbabilisticClassifier | None
    source: str
    model_path: str
    version: str | None = None
    alias: str | None = None
    error: str | None = None


def _read_str_state(state: object, attr: str, default: str) -> str:
    """Đọc thuộc tính chuỗi bắt buộc từ app.state một cách an toàn."""
    val = getattr(state, attr, default)
    return val if isinstance(val, str) else default


def _read_optional_str_state(state: object, attr: str) -> str | None:
    """Đọc thuộc tính chuỗi tùy chọn từ app.state một cách an toàn."""
    val = getattr(state, attr, None)
    return val if isinstance(val, str) else None


def get_model_path() -> Path:
    """Lấy đường dẫn file mô hình cục bộ từ biến môi trường MODEL_PATH hoặc mặc định."""
    env_path = os.getenv("MODEL_PATH", "").strip()
    return Path(env_path) if env_path else DEFAULT_MODEL_PATH


def get_mlflow_config() -> tuple[str, str, str]:
    """Đọc cấu hình MLflow Registry (tracking_uri, model_name, alias) từ biến môi trường."""
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()
    model_name = os.getenv("MLFLOW_MODEL_NAME", "").strip() or DEFAULT_MODEL_NAME
    raw_alias = (
        os.getenv("MLFLOW_MODEL_ALIAS", "").strip()
        or os.getenv("MLFLOW_MODEL_STAGE", "").strip()
        or "production"
    )
    return tracking_uri, model_name, raw_alias.lower()


def load_model_if_exists(model_path: Path) -> ProbabilisticClassifier | None:
    """Nạp mô hình từ đĩa cục bộ (hỗ trợ joblib và gói ONNX ZIP), trả về None nếu chưa có file."""
    if not model_path.exists():
        return None
    if model_path.suffix.lower() == ".zip":
        return load_classifier_from_bytes(
            model_path.read_bytes(), source_hint=model_path.name
        )
    loaded = joblib.load(model_path)
    return cast(ProbabilisticClassifier, loaded)


def load_model_from_mlflow(
    tracking_uri: str,
    model_name: str,
    alias: str,
) -> ModelLoadResult:
    """Nạp mô hình trực tiếp từ MLflow Model Registry theo alias mà không qua đĩa cục bộ."""
    descriptor = f"models:/{model_name}@{alias}"
    try:
        tracker = MlflowTracker(tracking_uri)
        mv = tracker.get_model_version_by_alias(model_name, alias)
        if mv is None:
            return ModelLoadResult(
                model=None,
                source="mlflow",
                model_path=descriptor,
                version=None,
                alias=alias,
                error=f"Không tìm thấy mô hình '{model_name}' với alias '@{alias}' trên MLflow Registry.",
            )

        raw_bytes = tracker.download_artifact_bytes(
            mv.source, fallback_artifact_path="model.joblib"
        )
        loaded = load_classifier_from_bytes(raw_bytes, source_hint=mv.source)
        return ModelLoadResult(
            model=loaded,
            source="mlflow",
            model_path=descriptor,
            version=mv.version,
            alias=alias,
            error=None,
        )
    except (RuntimeError, ValueError, OSError, urllib.error.URLError) as exc:
        return ModelLoadResult(
            model=None,
            source="mlflow",
            model_path=descriptor,
            version=None,
            alias=alias,
            error=f"Lỗi khi nạp mô hình từ MLflow Registry ({descriptor}): {exc}",
        )


def initialize_app_state(application: FastAPI) -> ModelLoadResult:
    """Khởi tạo trạng thái ứng dụng: ưu tiên MLflow Registry nếu có MLFLOW_TRACKING_URI."""
    tracking_uri, model_name, alias = get_mlflow_config()
    if tracking_uri:
        result = load_model_from_mlflow(tracking_uri, model_name, alias)
        application.state.model = result.model
        application.state.model_path = Path(result.model_path)
        application.state.model_source = result.source
        application.state.model_version = result.version
        application.state.model_alias = result.alias
        application.state.model_error = result.error
        metrics_store.set_model_loaded(result.model is not None)
        return result

    local_path = get_model_path()
    local_model = load_model_if_exists(local_path)
    error_msg = (
        None
        if local_model is not None
        else f"Không tìm thấy file mô hình cục bộ tại: {local_path}"
    )
    result = ModelLoadResult(
        model=local_model,
        source="local",
        model_path=str(local_path),
        version=None,
        alias=None,
        error=error_msg,
    )
    application.state.model = result.model
    application.state.model_path = local_path
    application.state.model_source = result.source
    application.state.model_version = result.version
    application.state.model_alias = result.alias
    application.state.model_error = result.error
    metrics_store.set_model_loaded(result.model is not None)
    return result


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Quản lý vòng đời ứng dụng: nạp mô hình vào bộ nhớ khi khởi động server."""
    initialize_app_state(application)
    yield
    application.state.model = None
    metrics_store.set_model_loaded(False)


app = FastAPI(
    title="ViSent MLOps API",
    description="API phân tích cảm xúc bình luận tiếng Việt (TF-IDF / PhoBERT ONNX, MLflow Registry, Prometheus & Drift Loop).",
    version="0.10.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def observability_middleware(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    """Middleware thu thập metrics Prometheus, ghi log JSON có cấu trúc và gắn X-Request-ID."""
    path = request.url.path
    if path == "/metrics":
        return await call_next(request)

    request_id = generate_request_id(request.headers.get("x-request-id"))
    request.state.request_id = request_id
    metrics_store.inc_in_progress()
    start_time = time.perf_counter()
    status_code = 500
    error_msg: str | None = None
    try:
        response = await call_next(request)
        status_code = response.status_code
        response.headers["X-Request-ID"] = request_id
        return response
    except Exception as exc:
        error_msg = str(exc)
        raise
    finally:
        duration_s = time.perf_counter() - start_time
        metrics_store.dec_in_progress()
        metrics_store.record_http_request(
            method=request.method,
            path=path,
            status_code=status_code,
            duration_seconds=duration_s,
        )
        raw_conf = getattr(request.state, "pred_confidence", None)
        pred_conf = raw_conf if isinstance(raw_conf, float) else None
        log_request_event(
            request_id=request_id,
            method=request.method,
            path=path,
            status_code=status_code,
            latency_ms=duration_s * 1000.0,
            label=_read_optional_str_state(request.state, "pred_label"),
            confidence=pred_conf,
            model_version=_read_optional_str_state(request.state, "pred_model_version"),
            error=error_msg,
        )


@app.get("/metrics", tags=["Observability"])
def metrics_endpoint() -> PlainTextResponse:
    """Xuất toàn bộ chỉ số giám sát theo chuẩn văn bản Prometheus 0.0.4."""
    return PlainTextResponse(
        content=metrics_store.render_prometheus(),
        media_type=PROMETHEUS_CONTENT_TYPE,
    )


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(request: Request) -> HealthResponse:
    """Kiểm tra tình trạng sống (liveness) của API và siêu dữ liệu mô hình đang nạp."""
    state = request.app.state
    model: ProbabilisticClassifier | None = getattr(state, "model", None)
    model_path_obj: object = getattr(state, "model_path", get_model_path())
    model_source = _read_str_state(state, "model_source", "local")
    model_version = _read_optional_str_state(state, "model_version")
    model_alias = _read_optional_str_state(state, "model_alias")
    model_error = _read_optional_str_state(state, "model_error")
    is_loaded = model is not None
    return HealthResponse(
        status="ok" if is_loaded else "degraded",
        model_loaded=is_loaded,
        model_path=str(model_path_obj),
        model_source=model_source,
        model_version=model_version,
        model_alias=model_alias,
        model_error=model_error,
    )


@app.get("/ready", response_model=ReadyResponse, tags=["System"])
def readiness_check(request: Request) -> ReadyResponse:
    """Kiểm tra mức độ sẵn sàng phục vụ (readiness): trả HTTP 503 nếu chưa nạp được mô hình."""
    state = request.app.state
    model: ProbabilisticClassifier | None = getattr(state, "model", None)
    model_source = _read_str_state(state, "model_source", "local")
    model_version = _read_optional_str_state(state, "model_version")
    model_alias = _read_optional_str_state(state, "model_alias")
    model_error = _read_optional_str_state(state, "model_error")

    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=model_error or "Mô hình chưa sẵn sàng để phục vụ.",
        )

    return ReadyResponse(
        ready=True,
        model_source=model_source,
        model_version=model_version,
        model_alias=model_alias,
        detail="Mô hình đã nạp xong và sẵn sàng xử lý yêu cầu.",
    )


@app.post("/model/reload", response_model=ReloadResponse, tags=["System"])
def reload_model(request: Request) -> ReloadResponse:
    """Nạp nóng lại mô hình từ MLflow Model Registry (hoặc file cục bộ) không cần khởi động lại container."""
    res = initialize_app_state(request.app)
    if res.model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=res.error or "Không thể nạp lại mô hình mới.",
        )

    return ReloadResponse(
        reloaded=True,
        model_source=res.source,
        model_version=res.version,
        model_alias=res.alias,
        detail=f"Đã nạp lại mô hình thành công từ nguồn '{res.source}'.",
    )


@app.post("/predict", response_model=PredictResponse, tags=["Inference"])
def predict_sentiment(payload: PredictRequest, request: Request) -> PredictResponse:
    """Nhận văn bản tiếng Việt, tiền xử lý và trả về nhãn cảm xúc kèm độ tin cậy."""
    state = request.app.state
    model: ProbabilisticClassifier | None = getattr(state, "model", None)
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Mô hình chưa được nạp. Vui lòng huấn luyện hoặc đăng ký mô hình trên MLflow Registry.",
        )

    apply_chaos_if_configured()

    cleaned_text = preprocess_text(payload.text)
    probabilities = model.predict_proba([cleaned_text])[0]
    classes = list(model.classes_)

    best_idx = max(range(len(probabilities)), key=lambda idx: float(probabilities[idx]))
    best_label = cast(SentimentLabel, str(classes[best_idx]))
    best_confidence = round(float(probabilities[best_idx]), 4)
    model_version = _read_optional_str_state(state, "model_version")

    metrics_store.record_prediction(
        label=best_label,
        confidence=best_confidence,
        model_version=model_version or "local",
    )
    state_obj = getattr(request, "state", None)
    if state_obj is not None:
        state_obj.pred_label = best_label
        state_obj.pred_confidence = best_confidence
        state_obj.pred_model_version = model_version or "local"

    if os.getenv("PREDICTIONS_FILE", "").strip():
        record_inference_sample(
            text=payload.text,
            predicted_label=best_label,
            confidence=best_confidence,
            model_version=model_version or "local",
        )

    return PredictResponse(
        label=best_label,
        confidence=best_confidence,
        model_version=model_version,
    )


@app.post("/feedback", response_model=FeedbackResponse, tags=["Feedback"])
def submit_feedback(payload: FeedbackRequest) -> FeedbackResponse:
    """Lưu phản hồi Đúng/Sai của người dùng (đã ẩn danh PII) cho vòng lặp Retrain."""
    record, saved = record_feedback(
        text=payload.text,
        predicted_label=payload.predicted_label,
        confidence=payload.confidence,
        is_correct=payload.is_correct,
        corrected_label=payload.corrected_label,
        model_version=payload.model_version,
    )
    metrics_store.record_feedback_metric(payload.is_correct)
    eff_label = cast(SentimentLabel, str(record["effective_label"]))
    return FeedbackResponse(
        feedback_id=str(record["feedback_id"]),
        saved=saved,
        anonymized_text=str(record["anonymized_text"]),
        effective_label=eff_label,
        detail=(
            "Đã ghi nhận phản hồi ẩn danh để phục vụ theo dõi Drift & Retrain."
            if saved
            else "Đã ghi nhận phản hồi trong bộ nhớ nhưng không ghi được ra đĩa."
        ),
    )


@app.get("/feedback/stats", response_model=FeedbackStatsResponse, tags=["Feedback"])
def get_feedback_stats() -> FeedbackStatsResponse:
    """Trả về thống kê số lượt phản hồi Đúng/Sai từ người dùng."""
    stats = compute_feedback_stats()
    return FeedbackStatsResponse(
        total_feedback=int(stats["total_feedback"]),
        correct_count=int(stats["correct_count"]),
        incorrect_count=int(stats["incorrect_count"]),
        feedback_accuracy=float(stats["feedback_accuracy"]),
        feedback_error_rate=float(stats["feedback_error_rate"]),
    )

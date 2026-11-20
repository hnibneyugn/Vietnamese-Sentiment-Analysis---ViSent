"""Bộ kiểm thử toàn diện cho Module 7: Continuous Training, Quality Gate, Model Registry & Dynamic API."""

import io
import json
import re
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock

import joblib
import pytest
import yaml
from fastapi import HTTPException

from backend.api.main import (
    app,
    get_mlflow_config,
    initialize_app_state,
    load_model_from_mlflow,
    predict_sentiment,
    readiness_check,
    reload_model,
)
from backend.api.schemas import PredictRequest
from ml.src.data.validate import main as validate_main
from ml.src.data.validate import validate_dataset
from ml.src.models.train import build_pipeline, train_and_save
from ml.src.models.train import main as train_main
from ml.src.tracking import MlflowTracker
from scripts.promote_model import (
    evaluate_quality_gate,
    print_registry_status,
    register_and_promote,
    smoke_test_model_bytes,
    trigger_api_reload,
)
from scripts.promote_model import main as promote_main

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _serialize_real_pipeline() -> bytes:
    """Huấn luyện nhanh một pipeline hợp lệ trên dữ liệu mẫu và xuất ra bytes."""
    pipeline = build_pipeline(max_features=500, c_value=2.0, ngram_max=2)
    texts = [
        "sản phẩm đóng gói cẩn thận giao hàng siêu nhanh rất hài lòng",
        "hàng đẹp chất lượng tuyệt vời đáng tiền mua",
        "hàng lỗi không dùng được chất lượng quá kém và thất vọng",
        "sản phẩm hỏng hoàn tiền ngay quá tệ",
        "giao hàng bình thường tạm ổn",
        "sản phẩm đúng mô tả dùng được",
    ]
    labels = ["positive", "positive", "negative", "negative", "neutral", "neutral"]
    pipeline.fit(texts, labels)
    buf = io.BytesIO()
    joblib.dump(pipeline, buf)
    return buf.getvalue()


class _FakeModel:
    """Mô hình giả lập dùng để kiểm thử các ca smoke test thất bại (không cần pickle phức tạp)."""

    def __init__(self, classes: list[str], probs: list[float]) -> None:
        self.classes_ = classes
        self._probs = probs

    def predict_proba(self, raw_documents: list[str]) -> list[list[float]]:
        return [self._probs for _ in raw_documents]


# =====================================================================
# 1. KIỂM THỬ MLFLOW REGISTRY CLIENT (ml/src/tracking.py)
# =====================================================================
def test_tracking_registry_methods_and_artifact_download(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kiểm tra get_or_create_registered_model, register, alias, get_run_metrics và download_artifact_bytes."""
    tracker = MlflowTracker("http://localhost:5001")
    called_urls: list[str] = []

    def fake_urlopen(req: object, timeout: int = 15) -> MagicMock:
        url = str(getattr(req, "full_url", ""))
        called_urls.append(url)
        body = b"{}"
        if "registered-models/get" in url and len(called_urls) == 1:
            raise urllib.error.HTTPError(
                url=url,
                code=404,
                msg="Not Found",
                hdrs=None,  # type: ignore[arg-type]
                fp=io.BytesIO(b'{"error_code": "RESOURCE_DOES_NOT_EXIST"}'),
            )
        if "registered-models/create" in url or "registered-models/get" in url:
            body = b'{"registered_model": {"name": "visent-sentiment"}}'
        elif "model-versions/create" in url:
            body = b'{"model_version": {"name": "visent-sentiment", "version": "2", "run_id": "r2", "source": "mlflow-artifacts:/1/r2/artifacts/model.joblib", "status": "READY", "aliases": ["staging"]}}'
        elif "registered-models/alias" in url and getattr(req, "method", "") == "GET":
            body = b'{"model_version": {"name": "visent-sentiment", "version": "2", "run_id": "r2", "source": "mlflow-artifacts:/1/r2/artifacts/model.joblib", "aliases": ["production"]}}'
        elif "runs/get" in url:
            body = json.dumps(
                {
                    "run": {
                        "data": {
                            "metrics": [
                                {"key": "test_macro_f1", "value": 0.9123},
                                {"key": "bad_item"},
                            ]
                        }
                    }
                }
            ).encode("utf-8")
        elif "/api/2.0/mlflow-artifacts/artifacts/" in url:
            body = b"joblib-binary-content"

        cm = MagicMock()
        cm.__enter__.return_value.read.return_value = body
        return cm

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    # Tạo mới registered model khi GET gặp 404, rồi gọi lại thấy ngay
    assert (
        tracker.get_or_create_registered_model("visent-sentiment") == "visent-sentiment"
    )
    assert (
        tracker.get_or_create_registered_model("visent-sentiment") == "visent-sentiment"
    )

    mv = tracker.register_model_version(
        model_name="visent-sentiment",
        run_id="r2",
        source="mlflow-artifacts:/1/r2/artifacts/model.joblib",
        tags={"gate_status": "PASSED"},
        description="Mô hình đạt chuẩn",
    )
    assert mv.version == "2"
    assert mv.aliases == ("staging",)

    tracker.set_model_alias("visent-sentiment", "Production", "2")
    fetched = tracker.get_model_version_by_alias("visent-sentiment", "Production")
    assert fetched is not None
    assert fetched.version == "2"

    metrics = tracker.get_run_metrics("r2")
    assert metrics == {"test_macro_f1": 0.9123}

    # Kiểm tra tất cả định dạng đường dẫn khi tải artifact bytes
    assert (
        tracker.download_artifact_bytes("mlflow-artifacts:/1/r2/artifacts/model.joblib")
        == b"joblib-binary-content"
    )
    assert (
        tracker.download_artifact_bytes("mlflow-artifacts:/1/r2/artifacts")
        == b"joblib-binary-content"
    )
    assert (
        tracker.download_artifact_bytes(
            "s3://visent-mlflow/artifacts/1/r2/artifacts/model.joblib"
        )
        == b"joblib-binary-content"
    )
    assert (
        tracker.download_artifact_bytes("1/r2/artifacts/model.joblib")
        == b"joblib-binary-content"
    )


def test_tracking_registry_error_and_empty_branches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kiểm tra các nhánh lỗi, alias rỗng, 404 và dữ liệu runs/get bị thiếu."""
    tracker = MlflowTracker("http://localhost:5001")

    with pytest.raises(ValueError, match=r"alias không được rỗng"):
        tracker.set_model_alias("visent-sentiment", "   ", "1")
    with pytest.raises(ValueError, match=r"alias không được rỗng"):
        tracker.get_model_version_by_alias("visent-sentiment", "")
    with pytest.raises(ValueError, match=r"Đường dẫn artifact nguồn không được rỗng"):
        tracker.download_artifact_bytes("mlflow-artifacts:///")

    # Giả lập phản hồi thiếu key hoặc 404
    def fake_urlopen_sparse(req: object, timeout: int = 15) -> MagicMock:
        url = str(getattr(req, "full_url", ""))
        if "registered-models/alias" in url:
            raise urllib.error.HTTPError(
                url=url,
                code=404,
                msg="Not Found",
                hdrs=None,  # type: ignore[arg-type]
                fp=io.BytesIO(b'{"error_code": "RESOURCE_DOES_NOT_EXIST"}'),
            )
        if "/api/2.0/mlflow-artifacts/artifacts/" in url:
            raise urllib.error.HTTPError(
                url=url,
                code=404,
                msg="Missing Artifact",
                hdrs=None,  # type: ignore[arg-type]
                fp=io.BytesIO(b"Not found"),
            )
        body = b"{}"
        cm = MagicMock()
        cm.__enter__.return_value.read.return_value = body
        return cm

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen_sparse)
    assert tracker.get_model_version_by_alias("visent-sentiment", "production") is None
    assert tracker.get_or_create_registered_model("fallback-name") == "fallback-name"
    assert tracker.get_run_metrics("r-missing") == {}

    with pytest.raises(RuntimeError, match=r"Lỗi tải xuống artifact \(404\)"):
        tracker.download_artifact_bytes("mlflow-artifacts:/1/r1/artifacts/model.joblib")

    # MLflow 3.18 trả HTTP 400 INVALID_PARAMETER_VALUE khi model đã tồn tại nhưng chưa gán alias
    def fake_urlopen_400_alias_not_found(req: object, timeout: int = 15) -> MagicMock:
        raise urllib.error.HTTPError(
            url=str(getattr(req, "full_url", "")),
            code=400,
            msg="Bad Request",
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(
                b'{"error_code": "INVALID_PARAMETER_VALUE", "message": "Registered model alias staging not found."}'
            ),
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen_400_alias_not_found)
    assert tracker.get_model_version_by_alias("visent-sentiment", "staging") is None

    # Kiểm tra nhánh dữ liệu runs/get có run nhưng thiếu data/metrics hoặc trả lỗi 500
    responses = [
        b'{"run": {"info": {}}}',
        b'{"run": {"data": {}}}',
        b'{"model_version": null}',
    ]

    def fake_urlopen_partial(req: object, timeout: int = 15) -> MagicMock:
        cm = MagicMock()
        cm.__enter__.return_value.read.return_value = responses.pop(0)
        return cm

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen_partial)
    assert tracker.get_run_metrics("r1") == {}
    assert tracker.get_run_metrics("r1") == {}
    assert tracker.get_model_version_by_alias("m", "prod") is None

    def fake_urlopen_500(req: object, timeout: int = 15) -> MagicMock:
        raise urllib.error.HTTPError(
            url="http://localhost:5001",
            code=500,
            msg="Server Error",
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(b"Boom"),
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen_500)
    with pytest.raises(RuntimeError, match=r"Lỗi MLflow API \(500\)"):
        tracker.get_or_create_registered_model("err-model")
    with pytest.raises(RuntimeError, match=r"Lỗi MLflow API \(500\)"):
        tracker.get_model_version_by_alias("err-model", "production")


# =====================================================================
# 2. KIỂM THỬ VALIDATE DATA & TRAIN METADATA (ml/src/data/validate.py)
# =====================================================================
def test_validate_dataset_happy_and_error_paths(tmp_path: Path) -> None:
    """Kiểm tra kiểm định dữ liệu: file chuẩn, thiếu file, sai cột, rỗng, nhãn lạ, nhiễu và mất cân bằng."""
    real_report = validate_dataset(PROJECT_ROOT / "data" / "raw" / "reviews_sample.csv")
    assert real_report.passed is True
    assert real_report.valid_rows >= 25
    assert (
        validate_main(
            ["--data-path", str(PROJECT_ROOT / "data" / "raw" / "reviews_sample.csv")]
        )
        == 0
    )

    missing_report = validate_dataset(tmp_path / "missing.csv")
    assert missing_report.passed is False
    assert "Không tìm thấy" in missing_report.errors[0]

    bad_schema = tmp_path / "bad_schema.csv"
    bad_schema.write_text("comment,score\nTốt,5\n", encoding="utf-8")
    assert validate_dataset(bad_schema).passed is False

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("text,label\n", encoding="utf-8")
    empty_report = validate_dataset(empty_csv)
    assert empty_report.passed is False
    assert any("trống" in e for e in empty_report.errors)

    noisy_csv = tmp_path / "noisy.csv"
    noisy_csv.write_text(
        (
            "text,label\n"
            ",positive\n"
            "!!!@@@,positive\n"
            "Sản phẩm tệ,spam_label\n"
            "Rất tốt,positive\n"
            "Hài lòng,positive\n"
            "Tuyệt vời,positive\n"
            "Quá đỉnh,positive\n"
            "Xuất sắc,positive\n"
            "Ổn áp,positive\n"
            "Hàng tạm,positive\n"
            "Đẹp lắm,positive\n"
            "Xịn xò,positive\n"
            "Kém quá,negative\n"
        ),
        encoding="utf-8",
    )
    noisy_report = validate_dataset(noisy_csv, min_samples=12, min_classes=3)
    assert noisy_report.passed is False
    assert len(noisy_report.errors) >= 4
    assert validate_main(["--data-path", str(noisy_csv)]) == 1


def test_train_outputs_run_metadata_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kiểm tra train_and_save và CLI xuất chính xác file run_metadata_out kèm artifact_uri."""

    def fake_urlopen(req: object, timeout: int = 15) -> MagicMock:
        url = str(getattr(req, "full_url", ""))
        body = b"{}"
        if "experiments/get-by-name" in url:
            body = b'{"experiment": {"experiment_id": "1"}}'
        elif "runs/create" in url:
            body = b'{"run": {"info": {"run_id": "run-m7-001", "artifact_uri": "mlflow-artifacts:/1/run-m7-001/artifacts"}}}'
        cm = MagicMock()
        cm.__enter__.return_value.read.return_value = body
        return cm

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    meta_file = tmp_path / "metrics" / "train_run.json"
    model_file = tmp_path / "model.joblib"
    cm_file = tmp_path / "cm.json"

    res = train_and_save(
        model_path=model_file,
        confusion_matrix_path=cm_file,
        tracking_uri="http://localhost:5001",
        run_metadata_out=meta_file,
    )
    assert res.run_id == "run-m7-001"
    assert res.artifact_uri == "mlflow-artifacts:/1/run-m7-001/artifacts"
    assert meta_file.exists()

    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    assert meta["run_id"] == "run-m7-001"
    assert meta["artifact_uri"] == "mlflow-artifacts:/1/run-m7-001/artifacts"

    monkeypatch.setattr("ml.src.models.train.DEFAULT_MODEL_PATH", model_file)
    monkeypatch.setattr("ml.src.models.train.DEFAULT_CONFUSION_MATRIX_PATH", cm_file)
    assert (
        train_main(
            [
                "--tracking-uri",
                "http://localhost:5001",
                "--run-metadata-out",
                str(meta_file),
            ]
        )
        == 0
    )


# =====================================================================
# 3. KIỂM THỬ QUALITY GATE, SMOKE TEST & PROMOTE (scripts/promote_model.py)
# =====================================================================
def test_quality_gate_and_smoke_test_and_reload_helpers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kiểm tra evaluate_quality_gate, smoke_test_model_bytes và trigger_api_reload."""
    # 1. Quality Gate: dưới ngưỡng sàn -> FAIL
    below_floor = evaluate_quality_gate(0.50, 0.80, production_f1=None, min_f1=0.65)
    assert below_floor.passed is False

    # 2. Quality Gate: mô hình đầu tiên đạt ngưỡng -> PASS
    first_ok = evaluate_quality_gate(0.85, 0.85, production_f1=None, min_f1=0.65)
    assert first_ok.passed is True

    # 3. Quality Gate: ứng viên vượt @production -> PASS
    challenger_ok = evaluate_quality_gate(
        0.92, 0.92, production_f1=0.88, min_delta=0.02
    )
    assert challenger_ok.passed is True

    # 4. Quality Gate: ứng viên kém hơn @production -> FAIL
    challenger_fail = evaluate_quality_gate(0.80, 0.85, production_f1=0.90)
    assert challenger_fail.passed is False

    # 5. Smoke Test bytes thật
    real_bytes = _serialize_real_pipeline()
    latency = smoke_test_model_bytes(real_bytes)
    assert latency >= 0.0

    with pytest.raises(RuntimeError, match=r"Không thể giải mã artifact"):
        smoke_test_model_bytes(b"not-a-joblib-file")

    with pytest.raises(RuntimeError, match=r"Độ trễ suy luận vượt ngưỡng"):
        smoke_test_model_bytes(real_bytes, max_latency_ms=-1.0)

    # Giả lập model trả sai xác suất hoặc sai nhãn bằng monkeypatch joblib.load
    monkeypatch.setattr(
        "scripts.promote_model.joblib.load",
        lambda _: _FakeModel(["positive", "negative"], [0.2, 0.2]),
    )
    with pytest.raises(RuntimeError, match=r"Tổng xác suất dự đoán bất thường"):
        smoke_test_model_bytes(b"ignored")

    monkeypatch.setattr(
        "scripts.promote_model.joblib.load",
        lambda _: _FakeModel(["positive", "negative"], [0.1, 0.9]),
    )
    with pytest.raises(RuntimeError, match=r"Smoke test mô hình thất bại"):
        smoke_test_model_bytes(b"ignored")

    # 6. trigger_api_reload: thành công & thất bại
    cm = MagicMock()
    cm.__enter__.return_value.read.return_value = (
        b'{"reloaded": true, "model_version": "2"}'
    )
    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=10: cm)
    assert trigger_api_reload("http://localhost:8000/model/reload")["reloaded"] is True

    def fail_reload(req: object, timeout: int = 10) -> MagicMock:
        raise urllib.error.URLError("Connection refused")

    monkeypatch.setattr("urllib.request.urlopen", fail_reload)
    with pytest.raises(RuntimeError, match=r"Không thể gọi reload API"):
        trigger_api_reload("http://localhost:8000/model/reload")


def test_register_and_promote_and_cli_flows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kiểm tra toàn bộ luồng register_and_promote (passed, rejected, staging-only) và các chế độ CLI."""
    real_bytes = _serialize_real_pipeline()
    alias_calls: list[tuple[str, str]] = []
    state: dict[str, object] = {"has_prod": False, "prod_f1": 0.90}

    def fake_urlopen(req: object, timeout: int = 30) -> MagicMock:
        url = str(getattr(req, "full_url", ""))
        method = str(getattr(req, "method", "GET"))
        body = b"{}"

        if "/model/reload" in url:
            if state.get("fail_reload"):
                raise urllib.error.URLError("API down")
            body = b'{"reloaded": true, "model_version": "1"}'
        elif "registered-models/alias" in url and method == "GET":
            if not state["has_prod"] and "alias=production" in url:
                raise urllib.error.HTTPError(
                    url=url,
                    code=404,
                    msg="Not Found",
                    hdrs=None,  # type: ignore[arg-type]
                    fp=io.BytesIO(b'{"error_code": "RESOURCE_DOES_NOT_EXIST"}'),
                )
            body = b'{"model_version": {"name": "visent-sentiment", "version": "1", "run_id": "prod-run", "source": "mlflow-artifacts:/1/r1/artifacts/model.joblib", "aliases": ["production"]}}'
        elif "registered-models/alias" in url and method == "POST":
            payload = json.loads(getattr(req, "data", b"{}").decode("utf-8"))
            alias_calls.append((str(payload["alias"]), str(payload["version"])))
            body = b"{}"
        elif "runs/get" in url:
            f1_val = float(str(state["prod_f1"]))
            body = json.dumps(
                {
                    "run": {
                        "data": {"metrics": [{"key": "test_macro_f1", "value": f1_val}]}
                    }
                }
            ).encode("utf-8")
        elif "registered-models/get" in url:
            body = b'{"registered_model": {"name": "visent-sentiment"}}'
        elif "model-versions/create" in url:
            body = b'{"model_version": {"name": "visent-sentiment", "version": "1", "run_id": "new-run", "source": "mlflow-artifacts:/1/new-run/artifacts/model.joblib"}}'
        elif "/api/2.0/mlflow-artifacts/artifacts/" in url:
            body = real_bytes

        cm = MagicMock()
        cm.__enter__.return_value.read.return_value = body
        return cm

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    # Case 1: Chưa có production -> Pass gate -> @staging -> smoke test -> @production + reload
    mv1, gate1, promoted1 = register_and_promote(
        tracking_uri="http://localhost:5001",
        model_name="visent-sentiment",
        run_id="r1",
        artifact_uri="mlflow-artifacts:/1/r1/artifacts",
        candidate_f1=0.91,
        candidate_accuracy=0.92,
        api_reload_url="http://localhost:8000/model/reload",
    )
    assert gate1.passed is True
    assert promoted1 is True
    assert mv1.version == "1"
    assert ("staging", "1") in alias_calls
    assert ("production", "1") in alias_calls

    # Case 2: Có @production (0.90), ứng viên kém hơn (0.70) -> REJECTED
    state["has_prod"] = True
    state["prod_f1"] = 0.90
    alias_calls.clear()
    _, gate2, promoted2 = register_and_promote(
        tracking_uri="http://localhost:5001",
        model_name="visent-sentiment",
        run_id="r2",
        artifact_uri="mlflow-artifacts:/1/r2/artifacts",
        candidate_f1=0.70,
        candidate_accuracy=0.75,
    )
    assert gate2.passed is False
    assert promoted2 is False
    assert alias_calls == []

    # Case 3: Staging-only (--no-promote)
    _, gate3, promoted3 = register_and_promote(
        tracking_uri="http://localhost:5001",
        model_name="visent-sentiment",
        run_id="r3",
        artifact_uri="mlflow-artifacts:/1/r3/artifacts",
        candidate_f1=0.95,
        candidate_accuracy=0.95,
        auto_promote_production=False,
    )
    assert gate3.passed is True
    assert promoted3 is False
    assert alias_calls == [("staging", "1")]

    # Case 4: Reload API lỗi -> cảnh báo khi strict_reload=False, raise khi strict_reload=True
    state["fail_reload"] = True
    _, _, promoted4 = register_and_promote(
        tracking_uri="http://localhost:5001",
        model_name="visent-sentiment",
        run_id="r4",
        artifact_uri="mlflow-artifacts:/1/r4/artifacts",
        candidate_f1=0.95,
        candidate_accuracy=0.95,
        api_reload_url="http://localhost:8000/model/reload",
        strict_reload=False,
    )
    assert promoted4 is True

    with pytest.raises(RuntimeError, match=r"Không thể gọi reload API"):
        register_and_promote(
            tracking_uri="http://localhost:5001",
            model_name="visent-sentiment",
            run_id="r4",
            artifact_uri="mlflow-artifacts:/1/r4/artifacts",
            candidate_f1=0.95,
            candidate_accuracy=0.95,
            api_reload_url="http://localhost:8000/model/reload",
            strict_reload=True,
        )

    # Case 5: CLI modes (--status, --version, --run-metadata, missing inputs)
    state["fail_reload"] = False
    state["has_prod"] = False
    print_registry_status("http://localhost:5001", "visent-sentiment")
    assert promote_main(["--tracking-uri", "http://localhost:5001", "--status"]) == 0
    assert (
        promote_main(
            [
                "--tracking-uri",
                "http://localhost:5001",
                "--version",
                "1",
                "--alias",
                "production",
                "--reload-url",
                "http://localhost:8000/model/reload",
            ]
        )
        == 0
    )
    assert promote_main(["--run-metadata", str(tmp_path / "missing.json")]) == 1
    assert promote_main(["--tracking-uri", "http://localhost:5001"]) == 1

    meta_file = tmp_path / "meta.json"
    meta_file.write_text(
        json.dumps(
            {
                "run_id": "r-cli",
                "artifact_uri": "mlflow-artifacts:/1/r-cli/artifacts",
                "test_macro_f1": 0.93,
                "test_accuracy": 0.94,
                "dvc_data_md5": "hash123",
            }
        ),
        encoding="utf-8",
    )
    assert (
        promote_main(
            [
                "--tracking-uri",
                "http://localhost:5001",
                "--run-metadata",
                str(meta_file),
            ]
        )
        == 0
    )
    assert (
        promote_main(
            [
                "--tracking-uri",
                "http://localhost:5001",
                "--run-metadata",
                str(meta_file),
                "--min-f1",
                "0.99",
            ]
        )
        == 2
    )


# =====================================================================
# 4. KIỂM THỬ FASTAPI NẠP MODEL TỪ MLFLOW, /ready VÀ /model/reload
# =====================================================================
def test_api_mlflow_loading_ready_and_reload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kiểm tra nạp model từ MLflow Registry, /ready (200 vs 503) và /model/reload."""
    real_bytes = _serialize_real_pipeline()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:5001")
    monkeypatch.setenv("MLFLOW_MODEL_NAME", "visent-sentiment")
    monkeypatch.setenv("MLFLOW_MODEL_ALIAS", "production")

    uri, name, alias = get_mlflow_config()
    assert (uri, name, alias) == (
        "http://localhost:5001",
        "visent-sentiment",
        "production",
    )

    # 1. Alias chưa tồn tại trên MLflow -> /ready trả 503 ("Phá thử" model không tồn tại)
    def fake_urlopen_missing(req: object, timeout: int = 15) -> MagicMock:
        raise urllib.error.HTTPError(
            url=str(getattr(req, "full_url", "")),
            code=404,
            msg="Not Found",
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(b'{"error_code": "RESOURCE_DOES_NOT_EXIST"}'),
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen_missing)
    fail_res = load_model_from_mlflow(uri, name, "nonexistent")
    assert fail_res.model is None
    assert "Không tìm thấy mô hình" in str(fail_res.error)

    initialize_app_state(app)
    req = MagicMock()
    req.app = app

    with pytest.raises(HTTPException) as exc_ready:
        readiness_check(req)
    assert exc_ready.value.status_code == 503

    with pytest.raises(HTTPException) as exc_reload:
        reload_model(req)
    assert exc_reload.value.status_code == 503

    # 2. Lỗi kết nối MLflow Registry -> bắt ngoại lệ an toàn
    def fake_urlopen_conn_error(req: object, timeout: int = 15) -> MagicMock:
        raise urllib.error.URLError("MLflow offline")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen_conn_error)
    net_res = load_model_from_mlflow(uri, name, alias)
    assert net_res.model is None
    assert "Lỗi khi nạp mô hình" in str(net_res.error)

    # 3. Nạp thành công mô hình Version 3 từ MLflow Registry qua /model/reload
    def fake_urlopen_ok(req: object, timeout: int = 30) -> MagicMock:
        url = str(getattr(req, "full_url", ""))
        body = (
            b'{"model_version": {"name": "visent-sentiment", "version": "3", "run_id": "r3", "source": "mlflow-artifacts:/1/r3/artifacts/model.joblib"}}'
            if "registered-models/alias" in url
            else real_bytes
        )
        cm = MagicMock()
        cm.__enter__.return_value.read.return_value = body
        return cm

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen_ok)
    reload_res = reload_model(req)
    assert reload_res.reloaded is True
    assert reload_res.model_source == "mlflow"
    assert reload_res.model_version == "3"

    ready_res = readiness_check(req)
    assert ready_res.ready is True
    assert ready_res.model_version == "3"

    pred_res = predict_sentiment(
        PredictRequest(text="Sản phẩm chất lượng tuyệt vời đáng tiền mua"),
        req,
    )
    assert pred_res.label == "positive"
    assert pred_res.model_version == "3"


# =====================================================================
# 5. KIỂM THỬ CẤU HÌNH CONTINUOUS TRAINING & INFRASTRUCTURE (MODULE 7)
# =====================================================================
def test_module7_jenkinsfile_train_and_compose_config() -> None:
    """Kiểm tra pipelines/Jenkinsfile.train, docker-compose.app.yml và requirements.prod.txt."""
    ct_content = (PROJECT_ROOT / "pipelines" / "Jenkinsfile.train").read_text(
        encoding="utf-8"
    )
    assert re.search(r"stage\('DVC Pull'\)", ct_content)
    assert re.search(r"stage\('Validate Data'\)", ct_content)
    assert re.search(r"stage\('DVC Repro & MLflow Log'\)", ct_content)
    assert re.search(r"stage\('Quality Gate & Promote'\)", ct_content)
    assert re.search(r"stage\('Verify Live API'\)", ct_content)
    assert "--run-metadata-out metrics/train_run.json" in ct_content

    compose_data = yaml.safe_load(
        (PROJECT_ROOT / "docker-compose.app.yml").read_text(encoding="utf-8")
    )
    api_envs = compose_data["services"]["api"]["environment"]
    assert any("MLFLOW_TRACKING_URI" in str(e) for e in api_envs)
    assert any("MLFLOW_MODEL_NAME" in str(e) for e in api_envs)
    assert any("MLFLOW_MODEL_ALIAS" in str(e) for e in api_envs)

    prod_reqs = (PROJECT_ROOT / "requirements.prod.txt").read_text(encoding="utf-8")
    assert "pyyaml" in prod_reqs

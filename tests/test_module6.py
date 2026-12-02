"""Bộ kiểm thử toàn diện cho Module 6: MLflow Tracking, Confusion Matrix và Grid Search thực nghiệm."""

import http.client
import io
import json
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml

from ml.src.models.train import (
    TrainParams,
    save_confusion_matrix,
    train_and_save,
)
from ml.src.models.train import main as train_main
from ml.src.tracking import (
    MlflowRunInfo,
    MlflowTracker,
    extract_dvc_data_hash,
)
from scripts.run_experiments import main as exp_main
from scripts.run_experiments import run_grid_search

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_extract_dvc_data_hash_branches(tmp_path: Path) -> None:
    """Kiểm tra trích xuất mã băm MD5 dữ liệu từ dvc.lock, file .dvc và nhánh fallback unknown."""
    # 1. Lấy từ dvc.lock thật của dự án
    real_hash = extract_dvc_data_hash(
        PROJECT_ROOT / "dvc.lock",
        PROJECT_ROOT / "data" / "raw" / "reviews_sample.csv.dvc",
    )
    assert len(real_hash) == 32

    # 2. Fallback sang file .dvc khi dvc.lock không tồn tại
    missing_lock = tmp_path / "no_dvc.lock"
    raw_dvc = tmp_path / "sample.csv.dvc"
    raw_dvc.write_text(
        "outs:\n- md5: abcdef1234567890abcdef1234567890\n", encoding="utf-8"
    )
    assert (
        extract_dvc_data_hash(missing_lock, raw_dvc)
        == "abcdef1234567890abcdef1234567890"
    )

    # 3. Fallback về unknown khi cả hai file không hợp lệ hoặc không tồn tại
    bad_lock = tmp_path / "bad.lock"
    bad_lock.write_text("stages:\n  train:\n    deps: []\n", encoding="utf-8")
    bad_dvc = tmp_path / "bad.dvc"
    bad_dvc.write_text("outs: []\n", encoding="utf-8")
    assert extract_dvc_data_hash(bad_lock, bad_dvc) == "unknown"
    assert extract_dvc_data_hash(missing_lock, tmp_path / "missing.dvc") == "unknown"


def test_mlflow_tracker_validation_and_http_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kiểm tra khởi tạo MlflowTracker, get_or_create_experiment, start_run, log_batch, log_artifact và end_run."""
    with pytest.raises(ValueError, match=r"phải bắt đầu bằng http"):
        MlflowTracker("invalid-uri")

    tracker = MlflowTracker("http://localhost:5001/")
    assert tracker.tracking_uri == "http://localhost:5001"

    responses: list[bytes] = [
        # 1. get_or_create_experiment (tìm thấy ngay)
        b'{"experiment": {"experiment_id": "7"}}',
        # 2. start_run
        b'{"run": {"info": {"run_id": "run-123", "artifact_uri": "mlflow-artifacts:/7/run-123/artifacts"}}}',
        # 3. log_batch (trả rỗng)
        b"",
        # 4. log_artifact (trả JSON rỗng)
        b"{}",
        # 5. end_run
        b'{"run": {"info": {"status": "FINISHED"}}}',
    ]

    def fake_urlopen(req: object, timeout: int = 15) -> MagicMock:
        body = responses.pop(0) if responses else b"{}"
        cm = MagicMock()
        cm.__enter__.return_value.read.return_value = body
        return cm

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    exp_id = tracker.get_or_create_experiment("visent-exp")
    assert exp_id == "7"

    run_info = tracker.start_run(exp_id, "test_run", tags={"env": "ci"})
    assert run_info.run_id == "run-123"

    tracker.log_batch(
        run_id=run_info.run_id,
        params={"c_value": 1.0},
        metrics={"f1": 0.95},
        tags={"stage": "dev"},
    )

    artifact_file = tmp_path / "confusion_matrix.json"
    artifact_file.write_text('{"labels": []}', encoding="utf-8")
    tracker.log_artifact(run_info, artifact_file)

    with pytest.raises(FileNotFoundError, match=r"Không tìm thấy file artifact"):
        tracker.log_artifact(run_info, tmp_path / "missing.json")

    tracker.end_run(run_info.run_id)


def test_mlflow_tracker_404_create_and_http_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kiểm tra nhánh tạo mới Experiment khi GET trả 404 và nhánh lỗi HTTPError."""
    tracker = MlflowTracker("http://localhost:5001")
    call_count = 0

    def fake_urlopen_404_then_create(req: object, timeout: int = 15) -> MagicMock:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise urllib.error.HTTPError(
                url="http://localhost:5001",
                code=404,
                msg="Not Found",
                hdrs=None,  # type: ignore[arg-type]
                fp=io.BytesIO(b'{"error_code": "RESOURCE_DOES_NOT_EXIST"}'),
            )
        cm = MagicMock()
        cm.__enter__.return_value.read.return_value = b'{"experiment_id": "99"}'
        return cm

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen_404_then_create)
    assert tracker.get_or_create_experiment("new-exp") == "99"

    # Kiểm tra lỗi 500 khi gọi API và khi upload artifact
    def fake_urlopen_500(req: object, timeout: int = 15) -> MagicMock:
        raise urllib.error.HTTPError(
            url="http://localhost:5001",
            code=500,
            msg="Internal Error",
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(b"Database error"),
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen_500)
    with pytest.raises(RuntimeError, match=r"Lỗi MLflow API \(500\)"):
        tracker.get_or_create_experiment("fail-exp")

    dummy_file = tmp_path / "dummy.txt"
    dummy_file.write_text("ok", encoding="utf-8")
    run_info = MlflowRunInfo("1", "r1", "name", "s3://visent-mlflow/1/r1/artifacts")
    with pytest.raises(RuntimeError, match=r"Lỗi tải artifact \(500\)"):
        tracker.log_artifact(run_info, dummy_file, "sub/dummy.txt")

    # Kiểm tra retry khi đứt kết nối (RemoteDisconnected): lần 1 lỗi, lần 2 gửi Content-Length thành công
    retry_attempts = 0
    captured_headers: dict[str, str] = {}

    def fake_urlopen_retry(req: object, timeout: int = 300) -> MagicMock:
        nonlocal retry_attempts
        retry_attempts += 1
        if retry_attempts == 1:
            raise http.client.RemoteDisconnected("Remote end closed connection")
        raw_headers = getattr(req, "headers", {})
        if isinstance(raw_headers, dict):
            for k, v in raw_headers.items():
                captured_headers[str(k)] = str(v)
        cm = MagicMock()
        cm.__enter__.return_value.read.return_value = b"{}"
        return cm

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen_retry)
    tracker.log_artifact(
        run_info, dummy_file, "sub/dummy.txt", max_retries=3, retry_delay_sec=0.0
    )
    assert retry_attempts == 2
    assert captured_headers.get("Content-length") == str(len(b"ok")) or (
        captured_headers.get("Content-Length") == str(len(b"ok"))
    )

    # Kiểm tra thất bại hoàn toàn sau khi hết số lần retry
    def fake_urlopen_disconnect(req: object, timeout: int = 300) -> MagicMock:
        raise http.client.RemoteDisconnected("Remote end closed connection")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen_disconnect)
    with pytest.raises(RuntimeError, match=r"Lỗi kết nối khi tải artifact"):
        tracker.log_artifact(
            run_info, dummy_file, "sub/dummy.txt", max_retries=2, retry_delay_sec=0.0
        )


def test_train_with_mlflow_and_grid_search_reproducibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kiểm tra train_and_save có tracking_uri, kịch bản 'Phá thử' (cố định seed tái lập 100%) và run_grid_search."""

    def fake_urlopen(req: object, timeout: int = 15) -> MagicMock:
        url = getattr(req, "full_url", "")
        body = b"{}"
        if "experiments/get-by-name" in url:
            body = b'{"experiment": {"experiment_id": "1"}}'
        elif "runs/create" in url:
            body = b'{"run": {"info": {"run_id": "run-abc12345", "artifact_uri": "mlflow-artifacts:/1/run-abc12345/artifacts"}}}'
        cm = MagicMock()
        cm.__enter__.return_value.read.return_value = body
        return cm

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    model_1 = tmp_path / "m1.joblib"
    model_2 = tmp_path / "m2.joblib"
    cm_path = tmp_path / "cm.json"
    fixed_params = TrainParams(
        max_features=1000, c_value=1.0, ngram_max=2, random_state=42
    )

    # Kịch bản "Phá thử": chạy 2 lần cùng cấu hình và seed -> kết quả phải giống hệt nhau 100%
    res1 = train_and_save(
        model_path=model_1,
        params_override=fixed_params,
        confusion_matrix_path=cm_path,
        tracking_uri="http://localhost:5001",
    )
    res2 = train_and_save(
        model_path=model_2,
        params_override=fixed_params,
        confusion_matrix_path=cm_path,
        tracking_uri="http://localhost:5001",
    )
    assert res1.accuracy == res2.accuracy
    assert res1.macro_f1 == res2.macro_f1
    assert res1.test_macro_f1 == res2.test_macro_f1
    assert res1.run_id == "run-abc12345"
    assert cm_path.exists()

    cm_data = json.loads(cm_path.read_text(encoding="utf-8"))
    assert cm_data["labels"] == ["negative", "neutral", "positive"]
    assert len(cm_data["matrix"]) == 3

    # Kiểm tra train_main với --tracking-uri và nhánh fallback khi không có test.csv
    monkeypatch.setattr("ml.src.models.train.DEFAULT_MODEL_PATH", model_1)
    monkeypatch.setattr("ml.src.models.train.DEFAULT_CONFUSION_MATRIX_PATH", cm_path)
    monkeypatch.setattr(
        "ml.src.models.train.DEFAULT_PROCESSED_TEST_PATH", tmp_path / "no_test.csv"
    )
    assert (
        train_main(["--tracking-uri", "http://localhost:5001", "--run-name", "cli_run"])
        == 0
    )

    # Kiểm tra run_grid_search và CLI main của run_experiments
    mini_grid = [
        TrainParams(max_features=300, c_value=0.5, ngram_max=1, random_state=42),
        TrainParams(max_features=1500, c_value=1.0, ngram_max=2, random_state=42),
    ]
    grid_results = run_grid_search(
        tracking_uri="http://localhost:5001",
        model_path=model_1,
        grid=mini_grid,
    )
    assert len(grid_results) == 2

    monkeypatch.setattr("scripts.run_experiments.EXPERIMENT_GRID", mini_grid)
    monkeypatch.setattr("scripts.run_experiments.DEFAULT_MODEL_PATH", model_1)
    assert exp_main(["--tracking-uri", "http://localhost:5001"]) == 0


def test_module6_infrastructure_files() -> None:
    """Kiểm tra Dockerfile.mlflow và cấu hình postgres + mlflow trong docker-compose.data.yml."""
    dockerfile = (PROJECT_ROOT / "Dockerfile.mlflow").read_text(encoding="utf-8")
    assert "mlflow" in dockerfile
    assert "psycopg" in dockerfile
    assert "boto3" in dockerfile

    compose_data = yaml.safe_load(
        (PROJECT_ROOT / "docker-compose.data.yml").read_text(encoding="utf-8")
    )
    services = compose_data.get("services", {})
    assert "postgres" in services
    assert "mlflow" in services
    mlflow_svc = services["mlflow"]
    assert "5001:5000" in mlflow_svc.get("ports", [])
    assert "--workers 1" in str(mlflow_svc.get("command", ""))
    assert any(
        "GUNICORN_CMD_ARGS" in str(env_item)
        for env_item in mlflow_svc.get("environment", [])
    )
    assert "save_confusion_matrix" in dir(save_confusion_matrix) or callable(
        save_confusion_matrix
    )

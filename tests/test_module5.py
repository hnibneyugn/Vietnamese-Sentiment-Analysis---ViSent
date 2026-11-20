"""Bộ kiểm thử cho Module 5: DVC Pipeline (prepare, train params, evaluate) và cấu hình MinIO."""

from pathlib import Path

import pytest
import yaml

from ml.src.data.prepare import load_prepare_params, prepare_data
from ml.src.data.prepare import main as prepare_main
from ml.src.models.evaluate import evaluate_model
from ml.src.models.evaluate import main as evaluate_main
from ml.src.models.train import load_train_params, train_and_save

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_prepare_and_evaluate_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kiểm tra trọn vẹn luồng prepare -> train -> evaluate trên thư mục tạm."""
    params_file = tmp_path / "params.yaml"
    params_file.write_text(
        "prepare:\n  test_size: 0.2\n  random_state: 42\ntrain:\n  max_features: 1000\n  c_value: 1.5\n  ngram_max: 2\n  random_state: 42\n",
        encoding="utf-8",
    )

    train_out = tmp_path / "processed" / "train.csv"
    test_out = tmp_path / "processed" / "test.csv"
    model_out = tmp_path / "models" / "model.joblib"
    metrics_out = tmp_path / "metrics" / "eval_metrics.json"

    n_train, n_test = prepare_data(
        train_out_path=train_out,
        test_out_path=test_out,
        params_path=params_file,
    )
    assert n_train >= 24
    assert n_test >= 6
    assert n_test / (n_train + n_test) == pytest.approx(0.2, abs=0.05)
    assert train_out.exists()
    assert test_out.exists()

    train_res = train_and_save(
        data_path=train_out,
        model_path=model_out,
        params_path=params_file,
    )
    assert train_res.num_samples == n_train
    assert model_out.exists()

    metrics = evaluate_model(
        model_path=model_out,
        test_csv_path=test_out,
        metrics_out_path=metrics_out,
    )
    assert metrics["test_samples"] == n_test
    assert 0.0 <= float(metrics["test_accuracy"]) <= 1.0
    assert metrics_out.exists()

    # Kiểm tra CLI main của prepare và evaluate
    monkeypatch.setattr("ml.src.data.prepare.DEFAULT_TRAIN_OUT", train_out)
    monkeypatch.setattr("ml.src.data.prepare.DEFAULT_TEST_OUT", test_out)
    monkeypatch.setattr("ml.src.data.prepare.DEFAULT_PARAMS_PATH", params_file)
    assert prepare_main() == 0

    monkeypatch.setattr("ml.src.models.evaluate.DEFAULT_MODEL_PATH", model_out)
    monkeypatch.setattr("ml.src.models.evaluate.DEFAULT_TEST_OUT", test_out)
    monkeypatch.setattr("ml.src.models.evaluate.DEFAULT_METRICS_PATH", metrics_out)
    assert evaluate_main() == 0


def test_params_fallbacks_and_evaluate_missing_model(tmp_path: Path) -> None:
    """Kiểm tra nhánh fallback khi file params.yaml không tồn tại hoặc không phải dict, và lỗi thiếu model."""
    missing_params = tmp_path / "no_params.yaml"
    assert load_prepare_params(missing_params) == (0.2, 42)
    assert load_train_params(missing_params).c_value == 1.0

    invalid_params = tmp_path / "invalid.yaml"
    invalid_params.write_text("- item1\n- item2\n", encoding="utf-8")
    assert load_prepare_params(invalid_params) == (0.2, 42)
    assert load_train_params(invalid_params).max_features == 5000

    with pytest.raises(FileNotFoundError, match=r"Không tìm thấy mô hình"):
        evaluate_model(model_path=tmp_path / "missing.joblib")


def test_dvc_yaml_and_minio_compose_config() -> None:
    """Kiểm tra dvc.yaml có đủ 3 stage (prepare, train, evaluate) và docker-compose.data.yml hợp lệ."""
    dvc_data = yaml.safe_load((PROJECT_ROOT / "dvc.yaml").read_text(encoding="utf-8"))
    stages = dvc_data.get("stages", {})
    assert "prepare" in stages
    assert "train" in stages
    assert "evaluate" in stages

    compose_data = yaml.safe_load(
        (PROJECT_ROOT / "docker-compose.data.yml").read_text(encoding="utf-8")
    )
    services = compose_data.get("services", {})
    assert "minio" in services
    assert "minio-init" in services

"""Mô-đun huấn luyện mô hình baseline TF-IDF + Logistic Regression & MLflow Tracking (Module 1, 5 & 6)."""

import argparse
import csv
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import joblib
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline

from ml.src.preprocess import preprocess_text
from ml.src.tracking import (
    DEFAULT_EXPERIMENT_NAME,
    MlflowTracker,
    extract_dvc_data_hash,
)

DEFAULT_DATA_PATH = Path("data/raw/reviews_sample.csv")
DEFAULT_PROCESSED_TRAIN_PATH = Path("data/processed/train.csv")
DEFAULT_PROCESSED_TEST_PATH = Path("data/processed/test.csv")
DEFAULT_MODEL_PATH = Path("models/model.joblib")
DEFAULT_PARAMS_PATH = Path("params.yaml")
DEFAULT_CONFUSION_MATRIX_PATH = Path("metrics/confusion_matrix.json")
VALID_LABELS = {"positive", "negative", "neutral"}
SORTED_LABELS = ["negative", "neutral", "positive"]


@dataclass(frozen=True)
class TrainResult:
    """Kết quả huấn luyện mô hình baseline kèm thông tin MLflow Run (nếu có)."""

    model_path: Path
    num_samples: int
    accuracy: float
    macro_f1: float
    test_accuracy: float = 0.0
    test_macro_f1: float = 0.0
    run_id: str | None = None
    artifact_uri: str | None = None


@dataclass(frozen=True)
class TrainParams:
    """Các siêu tham số huấn luyện đọc từ params.yaml."""

    max_features: int = 5000
    c_value: float = 1.0
    ngram_max: int = 2
    random_state: int = 42


def load_train_params(params_path: Path = DEFAULT_PARAMS_PATH) -> TrainParams:
    """Đọc siêu tham số huấn luyện từ file params.yaml nếu tồn tại."""
    if not params_path.exists():
        return TrainParams()

    raw = yaml.safe_load(params_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return TrainParams()

    train_cfg = cast(dict[str, object], raw.get("train", {}))
    return TrainParams(
        max_features=int(cast(int | str, train_cfg.get("max_features", 5000))),
        c_value=float(cast(float | int | str, train_cfg.get("c_value", 1.0))),
        ngram_max=int(cast(int | str, train_cfg.get("ngram_max", 2))),
        random_state=int(cast(int | str, train_cfg.get("random_state", 42))),
    )


def load_dataset(csv_path: Path) -> tuple[list[str], list[str]]:
    """Đọc và kiểm tra tính hợp lệ của tập dữ liệu CSV."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file dữ liệu tại: {csv_path}")

    texts: list[str] = []
    labels: list[str] = []

    with csv_path.open(mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if (
            reader.fieldnames is None
            or "text" not in reader.fieldnames
            or "label" not in reader.fieldnames
        ):
            raise ValueError("File CSV bắt buộc phải có hai cột 'text' và 'label'.")

        for row in reader:
            raw_text = row.get("text")
            raw_label = row.get("label")
            if not raw_text or not raw_label:
                continue

            cleaned_text = preprocess_text(raw_text)
            cleaned_label = raw_label.strip().lower()

            if not cleaned_text:
                continue
            if cleaned_label not in VALID_LABELS:
                raise ValueError(
                    f"Nhãn không hợp lệ '{cleaned_label}'. Chỉ chấp nhận: {sorted(VALID_LABELS)}"
                )

            texts.append(cleaned_text)
            labels.append(cleaned_label)

    if len(texts) < 3 or len(set(labels)) < 2:
        raise ValueError(
            "Tập dữ liệu quá ít hoặc thiếu số lượng nhãn tối thiểu (cần ít nhất 2 lớp khác nhau)."
        )

    return texts, labels


def build_pipeline(
    max_features: int = 5000,
    c_value: float = 1.0,
    ngram_max: int = 2,
    random_state: int = 42,
) -> Pipeline:
    """Khởi tạo pipeline gồm TfidfVectorizer và LogisticRegression."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, ngram_max),
                    max_features=max_features,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=c_value,
                    max_iter=500,
                    random_state=random_state,
                ),
            ),
        ]
    )


def save_confusion_matrix(
    y_true: list[str],
    y_pred: list[str],
    out_path: Path = DEFAULT_CONFUSION_MATRIX_PATH,
) -> Path:
    """Tính toán ma trận nhầm lẫn (Confusion Matrix) và lưu ra file JSON."""
    cm = confusion_matrix(y_true, y_pred, labels=SORTED_LABELS)
    payload: dict[str, object] = {
        "labels": SORTED_LABELS,
        "matrix": cm.tolist(),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return out_path


def train_and_save(
    data_path: Path = DEFAULT_DATA_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    params_path: Path = DEFAULT_PARAMS_PATH,
    params_override: TrainParams | None = None,
    test_data_path: Path | None = None,
    confusion_matrix_path: Path = DEFAULT_CONFUSION_MATRIX_PATH,
    tracking_uri: str | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    run_name: str | None = None,
    run_metadata_out: Path | None = None,
) -> TrainResult:
    """Huấn luyện mô hình, lưu joblib và ghi log thực nghiệm lên MLflow nếu có tracking_uri."""
    texts, labels = load_dataset(data_path)
    params = (
        params_override
        if params_override is not None
        else load_train_params(params_path)
    )
    pipeline = build_pipeline(
        max_features=params.max_features,
        c_value=params.c_value,
        ngram_max=params.ngram_max,
        random_state=params.random_state,
    )
    pipeline.fit(texts, labels)

    raw_preds = pipeline.predict(texts)
    preds = [str(p) for p in raw_preds]
    acc = float(accuracy_score(labels, preds))
    f1 = float(f1_score(labels, preds, average="macro"))

    resolved_test_path = test_data_path
    if resolved_test_path is None and DEFAULT_PROCESSED_TEST_PATH.exists():
        resolved_test_path = DEFAULT_PROCESSED_TEST_PATH

    if resolved_test_path is not None and resolved_test_path.exists():
        test_texts, test_labels = load_dataset(resolved_test_path)
        test_preds = [str(p) for p in pipeline.predict(test_texts)]
        test_acc = float(accuracy_score(test_labels, test_preds))
        test_f1 = float(f1_score(test_labels, test_preds, average="macro"))
        cm_true, cm_pred = test_labels, test_preds
    else:
        test_acc, test_f1 = acc, f1
        cm_true, cm_pred = labels, preds

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    cm_file = save_confusion_matrix(cm_true, cm_pred, confusion_matrix_path)

    dvc_hash = extract_dvc_data_hash()
    logged_run_id: str | None = None
    logged_artifact_uri: str | None = None
    if tracking_uri:
        tracker = MlflowTracker(tracking_uri)
        exp_id = tracker.get_or_create_experiment(experiment_name)
        effective_run_name = (
            run_name
            if run_name
            else f"tfidf_ng{params.ngram_max}_C{params.c_value}_mf{params.max_features}"
        )
        run_info = tracker.start_run(
            experiment_id=exp_id,
            run_name=effective_run_name,
            tags={"dvc.data_md5": dvc_hash, "model.type": "tfidf-logreg"},
        )
        tracker.log_batch(
            run_id=run_info.run_id,
            params={
                "max_features": params.max_features,
                "c_value": params.c_value,
                "ngram_max": params.ngram_max,
                "random_state": params.random_state,
                "dvc_data_md5": dvc_hash,
            },
            metrics={
                "train_accuracy": round(acc, 4),
                "train_macro_f1": round(f1, 4),
                "test_accuracy": round(test_acc, 4),
                "test_macro_f1": round(test_f1, 4),
                "num_samples": len(texts),
            },
        )
        tracker.log_artifact(run_info, cm_file, "confusion_matrix.json")
        tracker.log_artifact(run_info, model_path, "model.joblib")
        tracker.end_run(run_info.run_id, status="FINISHED")
        logged_run_id = run_info.run_id
        logged_artifact_uri = run_info.artifact_uri

    if run_metadata_out is not None:
        metadata_payload: dict[str, object] = {
            "run_id": logged_run_id,
            "artifact_uri": logged_artifact_uri,
            "dvc_data_md5": dvc_hash,
            "train_accuracy": round(acc, 4),
            "train_macro_f1": round(f1, 4),
            "test_accuracy": round(test_acc, 4),
            "test_macro_f1": round(test_f1, 4),
            "num_samples": len(texts),
            "params": {
                "max_features": params.max_features,
                "c_value": params.c_value,
                "ngram_max": params.ngram_max,
                "random_state": params.random_state,
            },
        }
        run_metadata_out.parent.mkdir(parents=True, exist_ok=True)
        run_metadata_out.write_text(
            json.dumps(metadata_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    return TrainResult(
        model_path=model_path,
        num_samples=len(texts),
        accuracy=acc,
        macro_f1=f1,
        test_accuracy=test_acc,
        test_macro_f1=test_f1,
        run_id=logged_run_id,
        artifact_uri=logged_artifact_uri,
    )


def main(argv: list[str] | None = None) -> int:
    """Điểm khởi chạy CLI để huấn luyện mô hình baseline và tùy chọn log MLflow."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Huấn luyện mô hình cảm xúc tiếng Việt."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Đường dẫn file CSV huấn luyện (mặc định tự chọn data/processed/train.csv hoặc data/raw/reviews_sample.csv).",
    )
    parser.add_argument(
        "--tracking-uri",
        type=str,
        default=os.getenv("MLFLOW_TRACKING_URI"),
        help="Địa chỉ MLflow Tracking Server (ví dụ: http://localhost:5001).",
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default=DEFAULT_EXPERIMENT_NAME,
        help="Tên Experiment trên MLflow.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Tên Run trên MLflow.",
    )
    parser.add_argument(
        "--run-metadata-out",
        type=Path,
        default=None,
        help="Đường dẫn file JSON lưu metadata Run sau khi huấn luyện (dùng cho bước promote).",
    )
    args = parser.parse_args(argv if argv is not None else [])

    resolved_data = args.data_path
    if resolved_data is None:
        resolved_data = (
            DEFAULT_PROCESSED_TRAIN_PATH
            if DEFAULT_PROCESSED_TRAIN_PATH.exists()
            else DEFAULT_DATA_PATH
        )

    result = train_and_save(
        data_path=resolved_data,
        model_path=DEFAULT_MODEL_PATH,
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment_name,
        run_name=args.run_name,
        run_metadata_out=args.run_metadata_out,
    )
    print("=" * 64)
    print("  VISENT MLOPS — HUẤN LUYỆN MODEL BASELINE")
    print("=" * 64)
    print(f"  Tập dữ liệu huấn luyện  : {resolved_data}")
    print(f"  Số lượng mẫu huấn luyện : {result.num_samples}")
    print(f"  Train Accuracy / F1     : {result.accuracy:.4f} / {result.macro_f1:.4f}")
    print(
        f"  Test Accuracy / F1      : {result.test_accuracy:.4f} / {result.test_macro_f1:.4f}"
    )
    print(f"  Đã lưu model tại        : {result.model_path}")
    if result.run_id:
        print(f"  MLflow Run ID           : {result.run_id}")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

"""Stage 3 của DVC Pipeline (evaluate): Đánh giá mô hình trên tập test và xuất metrics JSON."""

import json
import sys
from pathlib import Path

import joblib
from sklearn.metrics import accuracy_score, f1_score

from ml.src.data.prepare import DEFAULT_TEST_OUT
from ml.src.models.train import DEFAULT_MODEL_PATH, load_dataset

DEFAULT_METRICS_PATH = Path("metrics/eval_metrics.json")


def evaluate_model(
    model_path: Path = DEFAULT_MODEL_PATH,
    test_csv_path: Path = DEFAULT_TEST_OUT,
    metrics_out_path: Path = DEFAULT_METRICS_PATH,
) -> dict[str, float | int]:
    """Đánh giá mô hình trên tập test.csv và lưu kết quả ra file JSON cho DVC."""
    if not model_path.exists():
        raise FileNotFoundError(f"Không tìm thấy mô hình để đánh giá tại: {model_path}")

    texts, labels = load_dataset(test_csv_path)
    pipeline = joblib.load(model_path)
    preds = pipeline.predict(texts)

    metrics: dict[str, float | int] = {
        "test_samples": len(texts),
        "test_accuracy": round(float(accuracy_score(labels, preds)), 4),
        "test_macro_f1": round(float(f1_score(labels, preds, average="macro")), 4),
    }

    metrics_out_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_out_path.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return metrics


def main() -> int:
    """Điểm khởi chạy CLI cho stage evaluate của DVC."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    metrics = evaluate_model()
    print(f"[DVC Evaluate] Kết quả trên tập test: {metrics}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

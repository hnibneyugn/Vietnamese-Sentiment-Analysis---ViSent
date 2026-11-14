"""Kịch bản chạy hàng loạt 9 thực nghiệm với các bộ siêu tham số khác nhau và log lên MLflow (Module 6)."""

import argparse
import os
import sys
from pathlib import Path

from ml.src.models.train import (
    DEFAULT_DATA_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_PROCESSED_TRAIN_PATH,
    TrainParams,
    TrainResult,
    train_and_save,
)
from ml.src.tracking import DEFAULT_EXPERIMENT_NAME

# Danh sách 9 tổ hợp siêu tham số (ngram_max, c_value, max_features) để so sánh trên MLflow
EXPERIMENT_GRID: list[TrainParams] = [
    TrainParams(max_features=300, c_value=0.2, ngram_max=1, random_state=42),
    TrainParams(max_features=1000, c_value=0.5, ngram_max=1, random_state=42),
    TrainParams(max_features=3000, c_value=1.0, ngram_max=1, random_state=42),
    TrainParams(max_features=500, c_value=0.3, ngram_max=2, random_state=42),
    TrainParams(max_features=1500, c_value=1.0, ngram_max=2, random_state=42),
    TrainParams(max_features=5000, c_value=1.0, ngram_max=2, random_state=42),
    TrainParams(max_features=2000, c_value=2.5, ngram_max=2, random_state=42),
    TrainParams(max_features=5000, c_value=5.0, ngram_max=2, random_state=42),
    TrainParams(max_features=5000, c_value=3.0, ngram_max=3, random_state=42),
]


def run_grid_search(
    tracking_uri: str = "http://localhost:5001",
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    data_path: Path | None = None,
    model_path: Path = DEFAULT_MODEL_PATH,
    grid: list[TrainParams] | None = None,
) -> list[tuple[TrainParams, TrainResult]]:
    """Chạy lần lượt các cấu hình trong EXPERIMENT_GRID, log MLflow và khôi phục model tốt nhất."""
    resolved_data = data_path
    if resolved_data is None:
        resolved_data = (
            DEFAULT_PROCESSED_TRAIN_PATH
            if DEFAULT_PROCESSED_TRAIN_PATH.exists()
            else DEFAULT_DATA_PATH
        )

    active_grid = grid if grid is not None else EXPERIMENT_GRID
    results: list[tuple[TrainParams, TrainResult]] = []

    print("=" * 84)
    print(f"  CHẠY {len(active_grid)} THỰC NGHIỆM TRÊN MLFLOW ({tracking_uri})")
    print("=" * 84)
    print(
        f"  {'#':<3} {'Run Name':<26} {'Train F1':<10} {'Test F1':<10} {'Test Acc':<10} {'Run ID':<12}"
    )
    print("-" * 84)

    for idx, params in enumerate(active_grid, start=1):
        run_name = f"exp{idx:02d}_ng{params.ngram_max}_C{params.c_value}_mf{params.max_features}"
        res = train_and_save(
            data_path=resolved_data,
            model_path=model_path,
            params_override=params,
            tracking_uri=tracking_uri,
            experiment_name=experiment_name,
            run_name=run_name,
        )
        results.append((params, res))
        short_run_id = (res.run_id or "local")[:10]
        print(
            f"  {idx:<3} {run_name:<26} {res.macro_f1:<10.4f} {res.test_macro_f1:<10.4f} {res.test_accuracy:<10.4f} {short_run_id:<12}"
        )

    # Chọn cấu hình tốt nhất ưu tiên Test Macro F1, sau đó Train Macro F1
    best_params, best_res = max(
        results,
        key=lambda item: (item[1].test_macro_f1, item[1].macro_f1),
    )
    # Huấn luyện lại bản tốt nhất lưu cố định vào model_path (không tạo thêm run thừa)
    train_and_save(
        data_path=resolved_data,
        model_path=model_path,
        params_override=best_params,
        tracking_uri=None,
    )

    print("=" * 84)
    print(
        f"  [BEST RUN] ngram_max={best_params.ngram_max}, C={best_params.c_value}, "
        f"max_features={best_params.max_features} | "
        f"Test F1={best_res.test_macro_f1:.4f} | Run ID={best_res.run_id}"
    )
    print("=" * 84)
    return results


def main(argv: list[str] | None = None) -> int:
    """Điểm khởi chạy CLI cho kịch bản chạy thực nghiệm hàng loạt."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Chạy hàng loạt thực nghiệm ViSent và log lên MLflow."
    )
    parser.add_argument(
        "--tracking-uri",
        type=str,
        default=os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5001"),
        help="Địa chỉ MLflow Tracking Server (mặc định: http://localhost:5001).",
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default=DEFAULT_EXPERIMENT_NAME,
        help="Tên Experiment trên MLflow.",
    )
    args = parser.parse_args(argv if argv is not None else [])

    run_grid_search(
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment_name,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

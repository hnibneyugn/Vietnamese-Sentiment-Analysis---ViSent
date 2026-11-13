"""Stage 1 của DVC Pipeline (prepare): Tiền xử lý và chia tập dữ liệu train/test."""

import csv
import sys
from pathlib import Path
from typing import cast

import yaml
from sklearn.model_selection import train_test_split

from ml.src.models.train import DEFAULT_DATA_PATH, load_dataset

DEFAULT_PARAMS_PATH = Path("params.yaml")
DEFAULT_TRAIN_OUT = Path("data/processed/train.csv")
DEFAULT_TEST_OUT = Path("data/processed/test.csv")


def load_prepare_params(params_path: Path = DEFAULT_PARAMS_PATH) -> tuple[float, int]:
    """Đọc tham số test_size và random_state từ params.yaml."""
    if not params_path.exists():
        return 0.2, 42

    raw = yaml.safe_load(params_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return 0.2, 42

    prep = cast(dict[str, object], raw.get("prepare", {}))
    test_size = float(cast(float | int | str, prep.get("test_size", 0.2)))
    random_state = int(cast(int | str, prep.get("random_state", 42)))
    return test_size, random_state


def write_csv(output_path: Path, texts: list[str], labels: list[str]) -> None:
    """Ghi danh sách văn bản và nhãn ra file CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open(mode="w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "label"])
        for text, label in zip(texts, labels, strict=True):
            writer.writerow([text, label])


def prepare_data(
    raw_csv_path: Path = DEFAULT_DATA_PATH,
    train_out_path: Path = DEFAULT_TRAIN_OUT,
    test_out_path: Path = DEFAULT_TEST_OUT,
    params_path: Path = DEFAULT_PARAMS_PATH,
) -> tuple[int, int]:
    """Chia tập dữ liệu gốc thành train.csv và test.csv có phân tầng (stratified)."""
    texts, labels = load_dataset(raw_csv_path)
    test_size, random_state = load_prepare_params(params_path)

    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )

    write_csv(train_out_path, list(train_texts), list(train_labels))
    write_csv(test_out_path, list(test_texts), list(test_labels))
    return len(train_texts), len(test_texts)


def main() -> int:
    """Điểm khởi chạy CLI cho stage prepare của DVC."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    n_train, n_test = prepare_data()
    print(f"[DVC Prepare] Đã tạo tập train ({n_train} mẫu) và test ({n_test} mẫu).")
    return 0


if __name__ == "__main__":
    sys.exit(main())

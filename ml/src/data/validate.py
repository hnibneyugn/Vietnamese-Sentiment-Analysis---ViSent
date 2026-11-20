"""Mô-đun kiểm định chất lượng dữ liệu (Data Quality Gate) trước khi huấn luyện tự động (Module 7)."""

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

from ml.src.models.train import DEFAULT_DATA_PATH, VALID_LABELS
from ml.src.preprocess import preprocess_text


@dataclass(frozen=True)
class DataValidationReport:
    """Báo cáo kết quả kiểm định tính hợp lệ và phân bố nhãn của tập dữ liệu."""

    passed: bool
    total_rows: int
    valid_rows: int
    empty_or_invalid_rows: int
    label_counts: dict[str, int]
    errors: tuple[str, ...]


def validate_dataset(
    csv_path: Path = DEFAULT_DATA_PATH,
    min_samples: int = 10,
    min_classes: int = 2,
    max_empty_ratio: float = 0.1,
    min_class_ratio: float = 0.1,
) -> DataValidationReport:
    """Kiểm tra schema, tỉ lệ dữ liệu nhiễu/rỗng, nhãn hợp lệ và cân bằng lớp của file CSV."""
    if not csv_path.exists():
        return DataValidationReport(
            passed=False,
            total_rows=0,
            valid_rows=0,
            empty_or_invalid_rows=0,
            label_counts={},
            errors=(f"Không tìm thấy file dữ liệu để kiểm định: {csv_path}",),
        )

    total_rows = 0
    valid_rows = 0
    empty_or_invalid_rows = 0
    label_counts: dict[str, int] = {}
    unknown_labels: set[str] = set()

    with csv_path.open(mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if (
            reader.fieldnames is None
            or "text" not in reader.fieldnames
            or "label" not in reader.fieldnames
        ):
            return DataValidationReport(
                passed=False,
                total_rows=0,
                valid_rows=0,
                empty_or_invalid_rows=0,
                label_counts={},
                errors=("File CSV bắt buộc phải có đầy đủ hai cột 'text' và 'label'.",),
            )

        for row in reader:
            total_rows += 1
            raw_text = row.get("text")
            raw_label = row.get("label")
            if not raw_text or not raw_label:
                empty_or_invalid_rows += 1
                continue

            cleaned_text = preprocess_text(raw_text)
            cleaned_label = raw_label.strip().lower()
            if not cleaned_text:
                empty_or_invalid_rows += 1
                continue

            if cleaned_label not in VALID_LABELS:
                empty_or_invalid_rows += 1
                unknown_labels.add(cleaned_label)
                continue

            valid_rows += 1
            label_counts[cleaned_label] = label_counts.get(cleaned_label, 0) + 1

    errors: list[str] = []
    if total_rows == 0:
        errors.append("File dữ liệu trống, không có dòng nào.")
    if unknown_labels:
        errors.append(
            f"Phát hiện nhãn không hợp lệ {sorted(unknown_labels)}. Chỉ chấp nhận: {sorted(VALID_LABELS)}."
        )
    if total_rows > 0 and (empty_or_invalid_rows / total_rows) > max_empty_ratio:
        errors.append(
            f"Tỉ lệ dòng rỗng hoặc nhiễu vượt ngưỡng cho phép ({empty_or_invalid_rows}/{total_rows} > {max_empty_ratio:.0%})."
        )
    if valid_rows < min_samples:
        errors.append(f"Số lượng mẫu hợp lệ quá ít ({valid_rows} < {min_samples}).")
    if len(label_counts) < min_classes:
        errors.append(
            f"Thiếu số lượng lớp cảm xúc tối thiểu ({len(label_counts)} < {min_classes})."
        )
    if valid_rows > 0:
        for lbl, cnt in sorted(label_counts.items()):
            if (cnt / valid_rows) < min_class_ratio:
                errors.append(
                    f"Lớp '{lbl}' bị mất cân bằng nghiêm trọng ({cnt}/{valid_rows} < {min_class_ratio:.0%})."
                )

    return DataValidationReport(
        passed=len(errors) == 0,
        total_rows=total_rows,
        valid_rows=valid_rows,
        empty_or_invalid_rows=empty_or_invalid_rows,
        label_counts=label_counts,
        errors=tuple(errors),
    )


def main(argv: list[str] | None = None) -> int:
    """Điểm khởi chạy CLI kiểm định dữ liệu trước khi huấn luyện."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Kiểm định chất lượng tập dữ liệu tiếng Việt (Data Quality Gate)."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Đường dẫn file CSV cần kiểm định.",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=10,
        help="Số mẫu hợp lệ tối thiểu.",
    )
    parser.add_argument(
        "--max-empty-ratio",
        type=float,
        default=0.1,
        help="Tỉ lệ dòng rỗng/nhiễu tối đa cho phép.",
    )
    parser.add_argument(
        "--min-class-ratio",
        type=float,
        default=0.1,
        help="Tỉ lệ mẫu tối thiểu của mỗi lớp.",
    )
    args = parser.parse_args(argv if argv is not None else [])

    report = validate_dataset(
        csv_path=args.data_path,
        min_samples=args.min_samples,
        max_empty_ratio=args.max_empty_ratio,
        min_class_ratio=args.min_class_ratio,
    )

    print("=" * 64)
    print("  VISENT MLOPS — KIỂM ĐỊNH CHẤT LƯỢNG DỮ LIỆU")
    print("=" * 64)
    print(f"  File dữ liệu        : {args.data_path}")
    print(f"  Tổng dòng / Hợp lệ  : {report.total_rows} / {report.valid_rows}")
    print(f"  Dòng rỗng / Lỗi     : {report.empty_or_invalid_rows}")
    print(f"  Phân bố nhãn        : {report.label_counts}")
    if report.passed:
        print("  Trạng thái          : ĐẠT (PASSED)")
        print("=" * 64)
        return 0

    print("  Trạng thái          : TỪ CHỐI (FAILED)")
    for err in report.errors:
        print(f"  [LỖI] {err}")
    print("=" * 64)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

"""Mô-đun thu thập Feedback Loop, ẩn danh PII và gộp dữ liệu tái huấn luyện (Module 10)."""

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from ml.src.models.train import DEFAULT_DATA_PATH, VALID_LABELS
from ml.src.preprocess import preprocess_text

DEFAULT_FEEDBACK_FILE = Path("data/feedback/feedback.jsonl")
DEFAULT_PREDICTIONS_FILE = Path("data/feedback/predictions.jsonl")

_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_VN_PHONE_PATTERN = re.compile(r"(?:\+?84|0)(?:3|5|7|8|9)(?:[\s.\-]?\d){8}\b")


def anonymize_text(text: str) -> str:
    """Ẩn danh thông tin nhạy cảm (URL, Email, Số điện thoại Việt Nam) trước khi lưu trữ."""
    masked = _URL_PATTERN.sub("[URL]", text.strip())
    masked = _EMAIL_PATTERN.sub("[EMAIL]", masked)
    masked = _VN_PHONE_PATTERN.sub("[PHONE]", masked)
    return re.sub(r"\s+", " ", masked).strip()


def get_feedback_file() -> Path:
    """Lấy đường dẫn file feedback.jsonl từ biến môi trường FEEDBACK_FILE hoặc mặc định."""
    env_val = os.getenv("FEEDBACK_FILE", "").strip()
    return Path(env_val) if env_val else DEFAULT_FEEDBACK_FILE


def get_predictions_file() -> Path:
    """Lấy đường dẫn file predictions.jsonl từ biến môi trường PREDICTIONS_FILE hoặc mặc định."""
    env_val = os.getenv("PREDICTIONS_FILE", "").strip()
    return Path(env_val) if env_val else DEFAULT_PREDICTIONS_FILE


def append_jsonl(file_path: Path, record: dict[str, object]) -> bool:
    """Nối một bản ghi JSON vào file JSONL một cách an toàn."""
    line = json.dumps(record, ensure_ascii=False)
    try:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with file_path.open(mode="a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        return True
    except OSError:
        return False


def load_jsonl(file_path: Path) -> list[dict[str, object]]:
    """Đọc toàn bộ bản ghi hợp lệ từ file JSONL (bỏ qua dòng trống hoặc JSON lỗi)."""
    if not file_path.exists():
        return []

    records: list[dict[str, object]] = []
    for raw_line in file_path.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                records.append(cast(dict[str, object], parsed))
        except json.JSONDecodeError:
            continue
    return records


def record_inference_sample(
    text: str,
    predicted_label: str,
    confidence: float,
    model_version: str = "local",
    predictions_file: Path | None = None,
) -> dict[str, object]:
    """Lưu mẫu suy luận đã ẩn danh PII để theo dõi phân bố dữ liệu sản xuất (Data & Prediction Drift)."""
    masked = anonymize_text(text)
    record: dict[str, object] = {
        "timestamp": datetime.now(UTC).isoformat(),
        "anonymized_text": masked,
        "char_len": len(masked),
        "word_count": len(masked.split()),
        "predicted_label": predicted_label,
        "confidence": round(float(confidence), 4),
        "model_version": model_version or "local",
    }
    target = (
        predictions_file if predictions_file is not None else get_predictions_file()
    )
    append_jsonl(target, record)
    return record


def record_feedback(
    text: str,
    predicted_label: str,
    confidence: float,
    is_correct: bool,
    corrected_label: str | None = None,
    model_version: str | None = None,
    feedback_file: Path | None = None,
) -> tuple[dict[str, object], bool]:
    """Lưu phản hồi Đúng/Sai của người dùng kèm dữ liệu đầu vào đã ẩn danh."""
    masked = anonymize_text(text)
    effective_label = (
        predicted_label
        if is_correct or not corrected_label
        else corrected_label.strip().lower()
    )
    text_hash = hashlib.sha256(masked.encode("utf-8")).hexdigest()[:16]
    feedback_id = f"fb-{uuid.uuid4().hex[:10]}"

    record: dict[str, object] = {
        "feedback_id": feedback_id,
        "timestamp": datetime.now(UTC).isoformat(),
        "text_sha256": text_hash,
        "anonymized_text": masked,
        "predicted_label": predicted_label,
        "confidence": round(float(confidence), 4),
        "is_correct": is_correct,
        "effective_label": effective_label,
        "model_version": model_version or "local",
    }
    target = feedback_file if feedback_file is not None else get_feedback_file()
    saved = append_jsonl(target, record)
    return record, saved


def compute_feedback_stats(
    feedback_file: Path | None = None,
) -> dict[str, int | float]:
    """Tổng hợp số lượng phản hồi Đúng/Sai và tỉ lệ dự đoán sai theo người dùng."""
    target = feedback_file if feedback_file is not None else get_feedback_file()
    records = load_jsonl(target)
    total = len(records)
    if total == 0:
        return {
            "total_feedback": 0,
            "correct_count": 0,
            "incorrect_count": 0,
            "feedback_accuracy": 0.0,
            "feedback_error_rate": 0.0,
        }

    correct = sum(1 for item in records if item.get("is_correct") is True)
    incorrect = total - correct
    return {
        "total_feedback": total,
        "correct_count": correct,
        "incorrect_count": incorrect,
        "feedback_accuracy": round(correct / total, 4),
        "feedback_error_rate": round(incorrect / total, 4),
    }


def merge_feedback_into_dataset(
    base_csv: Path,
    feedback_jsonl: Path,
    output_csv: Path,
) -> tuple[int, int]:
    """Gộp các mẫu phản hồi hợp lệ (không trùng lặp) vào tập dữ liệu gốc để Retrain."""
    if not base_csv.exists():
        raise FileNotFoundError(f"Không tìm thấy tập dữ liệu gốc tại: {base_csv}")

    rows: list[tuple[str, str]] = []
    seen_keys: set[tuple[str, str]] = set()

    with base_csv.open(mode="r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if (
            reader.fieldnames is None
            or "text" not in reader.fieldnames
            or "label" not in reader.fieldnames
        ):
            raise ValueError("Tập dữ liệu gốc bắt buộc phải có cột 'text' và 'label'.")

        for row in reader:
            raw_text = str(row.get("text") or "").strip()
            raw_label = str(row.get("label") or "").strip().lower()
            cleaned = preprocess_text(raw_text)
            if not cleaned or raw_label not in VALID_LABELS:
                continue
            rows.append((raw_text, raw_label))
            seen_keys.add((cleaned, raw_label))

    base_count = len(rows)
    added_count = 0

    for item in load_jsonl(feedback_jsonl):
        fb_text = str(item.get("anonymized_text") or item.get("text") or "").strip()
        fb_label = str(item.get("effective_label") or "").strip().lower()
        cleaned = preprocess_text(fb_text)
        if not cleaned or fb_label not in VALID_LABELS:
            continue
        key = (cleaned, fb_label)
        if key in seen_keys:
            continue
        rows.append((fb_text, fb_label))
        seen_keys.add(key)
        added_count += 1

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open(mode="w", encoding="utf-8", newline="") as out_fh:
        writer = csv.writer(out_fh)
        writer.writerow(["text", "label"])
        for text_val, label_val in rows:
            writer.writerow([text_val, label_val])

    return base_count, added_count


def main(argv: list[str] | None = None) -> int:
    """Điểm khởi chạy CLI gộp dữ liệu phản hồi cho pipeline Retrain."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Quản lý và gộp dữ liệu phản hồi người dùng (Feedback Loop)."
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Gộp feedback.jsonl vào tập dữ liệu CSV phục vụ Retrain.",
    )
    parser.add_argument(
        "--base",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Đường dẫn tập dữ liệu CSV gốc.",
    )
    parser.add_argument(
        "--feedback",
        type=Path,
        default=DEFAULT_FEEDBACK_FILE,
        help="Đường dẫn file feedback.jsonl.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Đường dẫn file CSV sau khi gộp.",
    )
    args = parser.parse_args(argv if argv is not None else [])

    if not args.merge:
        stats = compute_feedback_stats(args.feedback)
        print(f"[Feedback Stats] {stats}")
        return 0

    try:
        base_cnt, added_cnt = merge_feedback_into_dataset(
            base_csv=args.base,
            feedback_jsonl=args.feedback,
            output_csv=args.out,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"[LỖI GỘP FEEDBACK] {exc}")
        return 1

    print("=" * 64)
    print("  VISENT MLOPS — GỘP DỮ LIỆU PHẢN HỒI ĐỂ RETRAIN")
    print("=" * 64)
    print(f"  Số mẫu gốc        : {base_cnt}")
    print(f"  Mẫu mới từ User   : {added_cnt}")
    print(f"  Tổng mẫu xuất ra  : {base_cnt + added_cnt} -> {args.out}")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

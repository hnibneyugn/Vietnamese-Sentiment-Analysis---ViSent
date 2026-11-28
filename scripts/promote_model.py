"""Kịch bản đăng ký mô hình, kiểm tra Quality Gate, Smoke Test @staging và Promote @production (Module 7)."""

import argparse
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

import joblib

from ml.src.models.onnx_runtime import is_zip_artifact, load_classifier_from_bytes
from ml.src.preprocess import preprocess_text
from ml.src.tracking import (
    DEFAULT_MODEL_NAME,
    MlflowTracker,
    RegisteredModelVersion,
)


class _SmokeClassifier(Protocol):
    """Giao diện tối thiểu để smoke test mô hình tải từ Registry."""

    @property
    def classes_(self) -> list[str]:
        """Danh sách nhãn của bộ phân loại."""
        ...

    def predict_proba(self, raw_documents: list[str]) -> list[list[float]]:
        """Trả về ma trận xác suất dự đoán cho từng văn bản."""
        ...


@dataclass(frozen=True)
class GateEvaluation:
    """Kết quả đánh giá cổng chất lượng (Quality Gate) giữa mô hình ứng viên và Production."""

    passed: bool
    candidate_f1: float
    candidate_accuracy: float
    production_f1: float | None
    min_f1_threshold: float
    min_accuracy_threshold: float
    min_delta: float
    reason: str


def evaluate_quality_gate(
    candidate_f1: float,
    candidate_accuracy: float,
    production_f1: float | None,
    min_f1: float = 0.65,
    min_accuracy: float = 0.65,
    min_delta: float = 0.0,
) -> GateEvaluation:
    """So sánh chất lượng mô hình ứng viên với ngưỡng sàn và mô hình Production hiện tại."""
    if candidate_f1 < min_f1 or candidate_accuracy < min_accuracy:
        reason = (
            f"Ứng viên chưa đạt ngưỡng sàn tối thiểu: "
            f"F1={candidate_f1:.4f} (yêu cầu >= {min_f1:.4f}), "
            f"Accuracy={candidate_accuracy:.4f} (yêu cầu >= {min_accuracy:.4f})."
        )
        return GateEvaluation(
            passed=False,
            candidate_f1=candidate_f1,
            candidate_accuracy=candidate_accuracy,
            production_f1=production_f1,
            min_f1_threshold=min_f1,
            min_accuracy_threshold=min_accuracy,
            min_delta=min_delta,
            reason=reason,
        )

    if production_f1 is None:
        return GateEvaluation(
            passed=True,
            candidate_f1=candidate_f1,
            candidate_accuracy=candidate_accuracy,
            production_f1=None,
            min_f1_threshold=min_f1,
            min_accuracy_threshold=min_accuracy,
            min_delta=min_delta,
            reason="Chưa có mô hình @production trước đó; ứng viên đạt ngưỡng tối thiểu và được chấp nhận.",
        )

    required_f1 = production_f1 + min_delta
    if candidate_f1 >= required_f1:
        return GateEvaluation(
            passed=True,
            candidate_f1=candidate_f1,
            candidate_accuracy=candidate_accuracy,
            production_f1=production_f1,
            min_f1_threshold=min_f1,
            min_accuracy_threshold=min_accuracy,
            min_delta=min_delta,
            reason=(
                f"Ứng viên đạt chuẩn Quality Gate: F1={candidate_f1:.4f} >= "
                f"Production ({production_f1:.4f}) + delta ({min_delta:.4f})."
            ),
        )

    return GateEvaluation(
        passed=False,
        candidate_f1=candidate_f1,
        candidate_accuracy=candidate_accuracy,
        production_f1=production_f1,
        min_f1_threshold=min_f1,
        min_accuracy_threshold=min_accuracy,
        min_delta=min_delta,
        reason=(
            f"Ứng viên kém hơn mô hình @production hiện tại: "
            f"F1={candidate_f1:.4f} < {required_f1:.4f}."
        ),
    )


def smoke_test_model_bytes(
    model_bytes: bytes,
    max_latency_ms: float = 2000.0,
    source_hint: str = "model.joblib",
) -> float:
    """Nạp mô hình từ bytes trong bộ nhớ (joblib hoặc ONNX ZIP) và chạy Smoke Test suy luận + độ trễ."""
    loaded: _SmokeClassifier
    try:
        if is_zip_artifact(model_bytes, source_hint):
            loaded = load_classifier_from_bytes(model_bytes, source_hint=source_hint)
        else:
            loaded = cast(_SmokeClassifier, joblib.load(io.BytesIO(model_bytes)))
    except Exception as exc:
        raise RuntimeError(
            f"Không thể giải mã artifact mô hình từ Registry: {exc}"
        ) from exc

    samples = [
        (
            "Sản phẩm đóng gói cẩn thận, giao hàng siêu nhanh, rất hài lòng!",
            "positive",
        ),
        (
            "Hàng lỗi không dùng được, chất lượng quá kém và thất vọng.",
            "negative",
        ),
    ]
    classes = [str(c) for c in loaded.classes_]

    start = time.perf_counter()
    for raw_text, expected_label in samples:
        cleaned = preprocess_text(raw_text)
        raw_probs = loaded.predict_proba([cleaned])
        probs = [float(p) for p in raw_probs[0]]
        prob_sum = sum(probs)
        if not (0.99 <= prob_sum <= 1.01):
            raise RuntimeError(
                f"Tổng xác suất dự đoán bất thường ({prob_sum:.4f}) cho mẫu '{raw_text}'."
            )
        best_idx = max(range(len(probs)), key=lambda idx: probs[idx])
        predicted_label = classes[best_idx]
        if predicted_label != expected_label:
            raise RuntimeError(
                f"Smoke test mô hình thất bại: mẫu '{raw_text}' dự đoán '{predicted_label}' thay vì '{expected_label}'."
            )

    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
    if latency_ms > max_latency_ms:
        raise RuntimeError(
            f"Độ trễ suy luận vượt ngưỡng smoke test ({latency_ms}ms > {max_latency_ms}ms)."
        )
    return latency_ms


def trigger_api_reload(reload_url: str, timeout: int = 180) -> dict[str, object]:
    """Gửi yêu cầu POST để FastAPI nạp nóng (hot-reload) mô hình @production mới."""
    req = urllib.request.Request(
        url=reload_url,
        data=b"{}",
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_body = resp.read().decode("utf-8")
            parsed = json.loads(raw_body) if raw_body.strip() else {}
            return cast(dict[str, object], parsed) if isinstance(parsed, dict) else {}
    except (urllib.error.HTTPError, urllib.error.URLError) as exc:
        raise RuntimeError(f"Không thể gọi reload API tại {reload_url}: {exc}") from exc


def register_and_promote(
    tracking_uri: str,
    model_name: str,
    run_id: str,
    artifact_uri: str,
    candidate_f1: float,
    candidate_accuracy: float,
    dvc_data_md5: str = "unknown",
    min_f1: float = 0.65,
    min_accuracy: float = 0.65,
    min_delta: float = 0.0,
    auto_promote_production: bool = True,
    api_reload_url: str | None = None,
    strict_reload: bool = False,
    artifact_filename: str = "model.joblib",
) -> tuple[RegisteredModelVersion, GateEvaluation, bool]:
    """Đăng ký version mới, kiểm tra Quality Gate, Smoke Test @staging và Promote @production."""
    tracker = MlflowTracker(tracking_uri)

    # 1. Lấy F1 của phiên bản đang giữ alias @production (nếu đã có)
    prod_f1: float | None = None
    prod_mv = tracker.get_model_version_by_alias(model_name, "production")
    if prod_mv is not None and prod_mv.run_id:
        prod_metrics = tracker.get_run_metrics(prod_mv.run_id)
        if "test_macro_f1" in prod_metrics:
            prod_f1 = prod_metrics["test_macro_f1"]

    # 2. Đánh giá Quality Gate
    gate = evaluate_quality_gate(
        candidate_f1=candidate_f1,
        candidate_accuracy=candidate_accuracy,
        production_f1=prod_f1,
        min_f1=min_f1,
        min_accuracy=min_accuracy,
        min_delta=min_delta,
    )

    # 3. Đăng ký phiên bản mới vào Model Registry (vẫn lưu lại dấu vết nếu bị reject)
    clean_artifact_name = artifact_filename.strip("/") or "model.joblib"
    model_source = f"{artifact_uri.rstrip('/')}/{clean_artifact_name}"
    mv = tracker.register_model_version(
        model_name=model_name,
        run_id=run_id,
        source=model_source,
        tags={
            "test_macro_f1": f"{candidate_f1:.4f}",
            "test_accuracy": f"{candidate_accuracy:.4f}",
            "dvc.data_md5": dvc_data_md5,
            "gate_status": "PASSED" if gate.passed else "REJECTED",
        },
        description=gate.reason,
    )

    if not gate.passed:
        print(f"[QUALITY GATE REJECTED] Version {mv.version} bị từ chối: {gate.reason}")
        return mv, gate, False

    # 4. Đưa lên @staging và tải lại chính artifact đó để chạy Smoke Test
    tracker.set_model_alias(model_name, "staging", mv.version)
    staging_mv = tracker.get_model_version_by_alias(model_name, "staging")
    source_to_test = staging_mv.source if staging_mv is not None else mv.source
    model_bytes = tracker.download_artifact_bytes(
        source_to_test, fallback_artifact_path=clean_artifact_name
    )
    latency_ms = smoke_test_model_bytes(model_bytes, source_hint=source_to_test)
    print(
        f"[STAGING SMOKE TEST OK] Version {mv.version} vượt qua kiểm thử suy luận (latency={latency_ms}ms)."
    )

    # 5. Promote lên @production và hot-reload API nếu được bật
    if not auto_promote_production:
        print(
            f"[STAGING ONLY] Đã gán alias @staging cho Version {mv.version} (chưa promote @production)."
        )
        return mv, gate, False

    tracker.set_model_alias(model_name, "production", mv.version)
    print(
        f"[PROMOTED TO PRODUCTION] Mô hình '{model_name}' Version {mv.version} đã nhận alias @production."
    )

    if api_reload_url:
        try:
            reload_res = trigger_api_reload(api_reload_url)
            print(f"[API RELOAD OK] {reload_res}")
        except RuntimeError as exc:
            if strict_reload:
                raise
            print(f"[CẢNH BÁO API RELOAD] {exc}")

    return mv, gate, True


def print_registry_status(tracking_uri: str, model_name: str) -> None:
    """In trạng thái hiện tại của hai alias @staging và @production trên MLflow Registry."""
    tracker = MlflowTracker(tracking_uri)
    print("=" * 64)
    print(f"  TRẠNG THÁI MODEL REGISTRY: {model_name}")
    print("=" * 64)
    for alias in ("staging", "production"):
        mv = tracker.get_model_version_by_alias(model_name, alias)
        if mv is None:
            print(f"  @{alias:<11}: <chưa gán>")
            continue
        metrics = tracker.get_run_metrics(mv.run_id) if mv.run_id else {}
        f1_str = (
            f"{metrics['test_macro_f1']:.4f}" if "test_macro_f1" in metrics else "N/A"
        )
        print(
            f"  @{alias:<11}: Version {mv.version} | Run={mv.run_id[:10]} | test_macro_f1={f1_str}"
        )
    print("=" * 64)


def main(argv: list[str] | None = None) -> int:
    """Điểm khởi chạy CLI quản lý Quality Gate và thăng hạng Model Registry."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Kiểm tra Quality Gate và Promote mô hình trên MLflow Model Registry."
    )
    parser.add_argument(
        "--tracking-uri",
        type=str,
        default=os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5001"),
        help="Địa chỉ MLflow Tracking Server.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=DEFAULT_MODEL_NAME,
        help="Tên Registered Model trong MLflow Registry.",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Xem phiên bản đang giữ alias @staging và @production.",
    )
    parser.add_argument(
        "--version",
        type=str,
        default=None,
        help="Gán trực tiếp alias cho một phiên bản cụ thể (dùng cho promote/rollback thủ công).",
    )
    parser.add_argument(
        "--alias",
        type=str,
        default="production",
        help="Tên alias cần gán khi dùng cùng --version (mặc định: production).",
    )
    parser.add_argument(
        "--run-metadata",
        type=Path,
        default=None,
        help="Đường dẫn file JSON metadata xuất ra từ `train.py --run-metadata-out`.",
    )
    parser.add_argument(
        "--run-id", type=str, default=None, help="Run ID của lần huấn luyện."
    )
    parser.add_argument(
        "--artifact-uri",
        type=str,
        default=None,
        help="Artifact URI gốc của Run trên MLflow.",
    )
    parser.add_argument(
        "--artifact-filename",
        type=str,
        default=None,
        help="Tên file artifact mô hình trong Run (ví dụ: model.joblib hoặc phobert_onnx.zip).",
    )
    parser.add_argument(
        "--test-f1", type=float, default=None, help="Điểm test_macro_f1 của ứng viên."
    )
    parser.add_argument(
        "--test-accuracy",
        type=float,
        default=None,
        help="Điểm test_accuracy của ứng viên.",
    )
    parser.add_argument(
        "--dvc-md5",
        type=str,
        default="unknown",
        help="Mã băm MD5 của dữ liệu huấn luyện từ DVC.",
    )
    parser.add_argument(
        "--min-f1", type=float, default=0.65, help="Ngưỡng sàn F1 tối thiểu."
    )
    parser.add_argument(
        "--min-accuracy",
        type=float,
        default=0.65,
        help="Ngưỡng sàn Accuracy tối thiểu.",
    )
    parser.add_argument(
        "--min-delta",
        type=float,
        default=0.0,
        help="Mức cải thiện F1 tối thiểu so với bản @production hiện tại.",
    )
    parser.add_argument(
        "--no-promote",
        action="store_true",
        help="Chỉ dừng ở alias @staging, không tự động đẩy lên @production.",
    )
    parser.add_argument(
        "--reload-url",
        type=str,
        default=None,
        help="Endpoint POST của FastAPI để hot-reload mô hình sau khi promote (ví dụ: http://localhost:8000/model/reload).",
    )
    parser.add_argument(
        "--strict-reload",
        action="store_true",
        help="Báo lỗi nếu gọi API hot-reload thất bại.",
    )
    args = parser.parse_args(argv if argv is not None else [])

    if args.status:
        print_registry_status(args.tracking_uri, args.model_name)
        return 0

    if args.version is not None:
        tracker = MlflowTracker(args.tracking_uri)
        tracker.set_model_alias(args.model_name, args.alias, args.version)
        print(
            f"[MANUAL ALIAS] Đã gán @{args.alias.strip().lower()} -> '{args.model_name}' Version {args.version}."
        )
        if args.reload_url and args.alias.strip().lower() == "production":
            reload_res = trigger_api_reload(args.reload_url)
            print(f"[API RELOAD OK] {reload_res}")
        return 0

    run_id = args.run_id
    artifact_uri = args.artifact_uri
    artifact_filename = args.artifact_filename
    candidate_f1 = args.test_f1
    candidate_acc = args.test_accuracy
    dvc_md5 = args.dvc_md5

    if args.run_metadata is not None:
        if not args.run_metadata.exists():
            print(f"[LỖI] Không tìm thấy file metadata: {args.run_metadata}")
            return 1
        meta = cast(
            dict[str, object],
            json.loads(args.run_metadata.read_text(encoding="utf-8")),
        )
        run_id = run_id or (str(meta["run_id"]) if meta.get("run_id") else None)
        artifact_uri = artifact_uri or (
            str(meta["artifact_uri"]) if meta.get("artifact_uri") else None
        )
        if artifact_filename is None and meta.get("artifact_filename"):
            artifact_filename = str(meta["artifact_filename"])
        if candidate_f1 is None and meta.get("test_macro_f1") is not None:
            candidate_f1 = float(cast(float | int | str, meta["test_macro_f1"]))
        if candidate_acc is None and meta.get("test_accuracy") is not None:
            candidate_acc = float(cast(float | int | str, meta["test_accuracy"]))
        if dvc_md5 == "unknown" and meta.get("dvc_data_md5"):
            dvc_md5 = str(meta["dvc_data_md5"])

    if not run_id or not artifact_uri or candidate_f1 is None or candidate_acc is None:
        print(
            "[LỖI] Cần truyền --run-metadata hoặc đầy đủ --run-id, --artifact-uri, --test-f1, --test-accuracy."
        )
        return 1

    _, gate, _ = register_and_promote(
        tracking_uri=args.tracking_uri,
        model_name=args.model_name,
        run_id=run_id,
        artifact_uri=artifact_uri,
        candidate_f1=candidate_f1,
        candidate_accuracy=candidate_acc,
        dvc_data_md5=dvc_md5,
        min_f1=args.min_f1,
        min_accuracy=args.min_accuracy,
        min_delta=args.min_delta,
        auto_promote_production=not args.no_promote,
        api_reload_url=args.reload_url,
        strict_reload=args.strict_reload,
        artifact_filename=artifact_filename or "model.joblib",
    )
    return 0 if gate.passed else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

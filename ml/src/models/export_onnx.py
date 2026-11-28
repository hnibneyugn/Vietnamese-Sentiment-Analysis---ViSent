"""Mô-đun xuất mô hình PhoBERT PyTorch sang ONNX và đo đối chuẩn tốc độ / độ chính xác (Module 8)."""

import argparse
import importlib
import inspect
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

from ml.src.models.onnx_runtime import (
    OnnxSentimentClassifier,
    create_onnx_bundle_zip,
    softmax_rows,
)
from ml.src.models.train import SORTED_LABELS


class _TensorLike(Protocol):
    """Giao diện tensor PyTorch tối thiểu cho export và benchmark."""

    def to(self, device: str) -> "_TensorLike":
        """Chuyển tensor sang thiết bị tính toán."""
        ...

    def detach(self) -> "_TensorLike":
        """Tách tensor khỏi đồ thị gradient."""
        ...

    def cpu(self) -> "_TensorLike":
        """Chuyển tensor về CPU."""
        ...

    def tolist(self) -> list[list[float]]:
        """Chuyển tensor sang danh sách Python."""
        ...


class _ModelOutputLike(Protocol):
    """Giao diện đầu ra chứa logits của mô hình phân loại PyTorch."""

    @property
    def logits(self) -> _TensorLike:
        """Tensor logits chưa qua Softmax."""
        ...


class _PytorchClassifierLike(Protocol):
    """Giao diện mô hình PyTorch sequence classification."""

    def __call__(self, **kwargs: _TensorLike) -> _ModelOutputLike:
        """Chạy suy luận forward pass."""
        ...

    def eval(self) -> object:
        """Chuyển mô hình sang chế độ suy luận."""
        ...

    def to(self, device: str) -> object:
        """Chuyển trọng số mô hình sang thiết bị."""
        ...


class _TokenizerLike(Protocol):
    """Giao diện tokenizer Hugging Face dùng khi export và benchmark."""

    def __call__(
        self,
        text: list[str],
        *,
        padding: bool | str,
        truncation: bool,
        max_length: int,
        return_tensors: str,
    ) -> dict[str, _TensorLike]:
        """Mã hóa văn bản thành tensor đầu vào."""
        ...

    def save_pretrained(self, save_directory: str) -> object:
        """Lưu cấu hình tokenizer ra thư mục."""
        ...


class _PretrainedLoader(Protocol):
    """Giao diện chuẩn Hugging Face from_pretrained."""

    def from_pretrained(self, name_or_path: str) -> object:
        """Tải mô hình hoặc tokenizer từ thư mục hoặc Hugging Face Hub."""
        ...


class _TransformersExportModule(Protocol):
    """Giao diện module transformers phục vụ xuất ONNX."""

    @property
    def AutoTokenizer(self) -> _PretrainedLoader:
        """Lớp AutoTokenizer."""
        ...

    @property
    def AutoModelForSequenceClassification(self) -> _PretrainedLoader:
        """Lớp AutoModelForSequenceClassification."""
        ...


DEFAULT_PT_MODEL_DIR = Path("models/phobert_pt")
DEFAULT_ONNX_DIR = Path("models/phobert_onnx")
DEFAULT_ONNX_ZIP_PATH = Path("models/phobert_onnx.zip")
DEFAULT_BENCHMARK_OUT = Path("metrics/onnx_benchmark.json")


@dataclass(frozen=True)
class OnnxBenchmarkResult:
    """Kết quả so sánh độ chính xác và độ trễ giữa PyTorch và ONNX Runtime."""

    num_samples: int
    pytorch_latency_ms: float
    onnx_cpu_latency_ms: float
    speedup_vs_pytorch: float
    max_prob_diff: float
    predictions_match: bool
    onnx_zip_path: str


def compute_probability_diff(
    probs_a: list[list[float]],
    probs_b: list[list[float]],
) -> tuple[float, bool]:
    """Tính sai số xác suất tuyệt đối lớn nhất và kiểm tra tỉ lệ khớp nhãn dự đoán."""
    if len(probs_a) != len(probs_b) or not probs_a:
        raise ValueError(
            "Hai ma trận xác suất so sánh phải cùng kích thước và không rỗng."
        )

    max_diff = 0.0
    all_match = True
    for row_a, row_b in zip(probs_a, probs_b, strict=True):
        best_a = max(range(len(row_a)), key=lambda idx: row_a[idx])
        best_b = max(range(len(row_b)), key=lambda idx: row_b[idx])
        if best_a != best_b:
            all_match = False
        for val_a, val_b in zip(row_a, row_b, strict=True):
            diff = abs(val_a - val_b)
            max_diff = max(max_diff, diff)

    return round(max_diff, 6), all_match


def export_phobert_to_onnx(
    pt_model_dir: Path = DEFAULT_PT_MODEL_DIR,
    onnx_out_dir: Path = DEFAULT_ONNX_DIR,
    zip_out_path: Path = DEFAULT_ONNX_ZIP_PATH,
    max_length: int = 128,
    opset_version: int = 17,
    labels: list[str] | None = None,
) -> Path:
    """Xuất mô hình PhoBERT PyTorch sang model.onnx kèm tokenizer và đóng gói ZIP."""
    if not pt_model_dir.exists():
        raise FileNotFoundError(
            f"Không tìm thấy thư mục mô hình PyTorch tại: {pt_model_dir}"
        )

    torch = importlib.import_module("torch")
    transformers_mod = cast(
        _TransformersExportModule, importlib.import_module("transformers")
    )
    auto_tokenizer = cast(
        _TokenizerLike,
        transformers_mod.AutoTokenizer.from_pretrained(str(pt_model_dir)),
    )
    pt_model = cast(
        _PytorchClassifierLike,
        transformers_mod.AutoModelForSequenceClassification.from_pretrained(
            str(pt_model_dir)
        ),
    )
    pt_model.eval()
    pt_model.to("cpu")

    onnx_out_dir.mkdir(parents=True, exist_ok=True)
    onnx_file = onnx_out_dir / "model.onnx"

    dummy_inputs = auto_tokenizer(
        ["Sản phẩm chất lượng tốt, giao hàng rất nhanh!"],
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )

    export_kwargs: dict[str, object] = {
        "input_names": ["input_ids", "attention_mask"],
        "output_names": ["logits"],
        "dynamic_axes": {
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "logits": {0: "batch_size"},
        },
        "opset_version": opset_version,
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(
        pt_model,
        (dummy_inputs["input_ids"], dummy_inputs["attention_mask"]),
        str(onnx_file),
        **export_kwargs,
    )

    auto_tokenizer.save_pretrained(str(onnx_out_dir))
    resolved_labels = labels if labels else list(SORTED_LABELS)
    metadata_payload: dict[str, object] = {
        "model_type": "phobert-onnx",
        "labels": resolved_labels,
        "max_length": max_length,
        "opset_version": opset_version,
    }
    (onnx_out_dir / "metadata.json").write_text(
        json.dumps(metadata_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return create_onnx_bundle_zip(onnx_out_dir, zip_out_path)


def benchmark_pytorch_vs_onnx(
    pt_model_dir: Path = DEFAULT_PT_MODEL_DIR,
    onnx_dir: Path = DEFAULT_ONNX_DIR,
    sample_texts: list[str] | None = None,
    max_length: int = 128,
    benchmark_out: Path = DEFAULT_BENCHMARK_OUT,
    zip_path: Path = DEFAULT_ONNX_ZIP_PATH,
    device: str = "cpu",
) -> OnnxBenchmarkResult:
    """So sánh độ trễ trung bình mỗi mẫu và độ lệch xác suất giữa PyTorch và ONNX Runtime."""
    texts = sample_texts or [
        "Sản phẩm đóng gói cẩn thận, giao hàng siêu nhanh, rất hài lòng!",
        "Hàng lỗi không dùng được, chất lượng quá kém và thất vọng.",
        "Sản phẩm bình thường ở mức trung bình, tạm ổn với giá bình dân.",
    ]

    torch = importlib.import_module("torch")
    transformers_mod = cast(
        _TransformersExportModule, importlib.import_module("transformers")
    )
    tokenizer = cast(
        _TokenizerLike,
        transformers_mod.AutoTokenizer.from_pretrained(str(pt_model_dir)),
    )
    pt_model = cast(
        _PytorchClassifierLike,
        transformers_mod.AutoModelForSequenceClassification.from_pretrained(
            str(pt_model_dir)
        ),
    )
    pt_model.eval()
    pt_model.to(device)

    # 1. Đo độ trễ suy luận trên PyTorch
    pt_probs: list[list[float]] = []
    start_pt = time.perf_counter()
    with torch.no_grad():
        for txt in texts:
            enc = tokenizer(
                [txt],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            enc_on_dev = {k: v.to(device) for k, v in enc.items()}
            out = pt_model(**enc_on_dev)
            logits = out.logits.detach().cpu().tolist()
            pt_probs.extend(softmax_rows(logits))
    pt_latency_ms = round(((time.perf_counter() - start_pt) * 1000.0) / len(texts), 2)

    # 2. Đo độ trễ suy luận trên ONNX Runtime (CPU)
    onnx_clf = OnnxSentimentClassifier.from_dir(
        onnx_dir, providers=["CPUExecutionProvider"]
    )
    start_onnx = time.perf_counter()
    onnx_probs = [onnx_clf.predict_proba([txt])[0] for txt in texts]
    onnx_latency_ms = round(
        ((time.perf_counter() - start_onnx) * 1000.0) / len(texts), 2
    )

    max_diff, matched = compute_probability_diff(pt_probs, onnx_probs)
    speedup = round(pt_latency_ms / onnx_latency_ms, 2) if onnx_latency_ms > 0 else 1.0

    result = OnnxBenchmarkResult(
        num_samples=len(texts),
        pytorch_latency_ms=pt_latency_ms,
        onnx_cpu_latency_ms=onnx_latency_ms,
        speedup_vs_pytorch=speedup,
        max_prob_diff=max_diff,
        predictions_match=matched,
        onnx_zip_path=str(zip_path),
    )

    benchmark_out.parent.mkdir(parents=True, exist_ok=True)
    benchmark_out.write_text(
        json.dumps(
            {
                "device": device,
                "num_samples": result.num_samples,
                "pytorch_latency_ms": result.pytorch_latency_ms,
                "onnx_cpu_latency_ms": result.onnx_cpu_latency_ms,
                "speedup_vs_pytorch": result.speedup_vs_pytorch,
                "max_prob_diff": result.max_prob_diff,
                "predictions_match": result.predictions_match,
                "onnx_zip_path": result.onnx_zip_path,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return result


def main(argv: list[str] | None = None) -> int:
    """Điểm khởi chạy CLI để xuất ONNX và chạy đối chuẩn PyTorch vs ONNX."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Xuất PhoBERT sang ONNX và đo đối chuẩn tốc độ / độ chính xác."
    )
    parser.add_argument(
        "--pt-dir",
        type=Path,
        default=DEFAULT_PT_MODEL_DIR,
        help="Thư mục model PyTorch.",
    )
    parser.add_argument(
        "--onnx-dir",
        type=Path,
        default=DEFAULT_ONNX_DIR,
        help="Thư mục lưu model.onnx.",
    )
    parser.add_argument(
        "--zip-out", type=Path, default=DEFAULT_ONNX_ZIP_PATH, help="File ZIP gói ONNX."
    )
    parser.add_argument("--max-len", type=int, default=128, help="Độ dài chuỗi tối đa.")
    parser.add_argument("--opset", type=int, default=17, help="Phiên bản ONNX opset.")
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Thiết bị đo PyTorch khi benchmark (cpu hoặc cuda).",
    )
    parser.add_argument(
        "--benchmark-only",
        action="store_true",
        help="Chỉ chạy benchmark so sánh mà không export lại ONNX.",
    )
    args = parser.parse_args(argv if argv is not None else [])

    if not args.benchmark_only:
        zip_file = export_phobert_to_onnx(
            pt_model_dir=args.pt_dir,
            onnx_out_dir=args.onnx_dir,
            zip_out_path=args.zip_out,
            max_length=args.max_len,
            opset_version=args.opset,
        )
        print(f"[ONNX Export] Đã đóng gói thành công tại: {zip_file}")

    bench = benchmark_pytorch_vs_onnx(
        pt_model_dir=args.pt_dir,
        onnx_dir=args.onnx_dir,
        max_length=args.max_len,
        zip_path=args.zip_out,
        device=args.device,
    )
    print("=" * 64)
    print("  VISENT MLOPS — ĐỐI CHUẨN PYTORCH vs ONNX RUNTIME")
    print("=" * 64)
    print(f"  Thiết bị PyTorch       : {args.device}")
    print(f"  Độ trễ PyTorch / mẫu   : {bench.pytorch_latency_ms} ms")
    print(f"  Độ trễ ONNX CPU / mẫu  : {bench.onnx_cpu_latency_ms} ms")
    print(f"  Tỉ lệ tăng tốc         : {bench.speedup_vs_pytorch}x")
    print(f"  Độ lệch xác suất max   : {bench.max_prob_diff}")
    print(f"  Khớp nhãn 100%         : {bench.predictions_match}")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

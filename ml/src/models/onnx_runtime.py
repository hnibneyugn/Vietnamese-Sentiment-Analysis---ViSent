"""Bộ nạp và suy luận mô hình PhoBERT bằng ONNX Runtime cho FastAPI & Smoke Test (Module 8)."""

import importlib
import io
import json
import math
import tempfile
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Protocol, cast

import joblib


class SentimentClassifier(Protocol):
    """Giao diện chung cho cả mô hình Baseline (joblib) và PhoBERT (ONNX Runtime)."""

    @property
    def classes_(self) -> list[str]:
        """Danh sách tên các lớp cảm xúc theo đúng thứ tự cột xác suất."""
        ...

    def predict_proba(self, raw_documents: list[str]) -> list[list[float]]:
        """Trả về ma trận xác suất dự đoán cho từng văn bản đầu vào."""
        ...


class _NumpyModule(Protocol):
    """Giao diện tối thiểu cho module numpy."""

    @property
    def int64(self) -> object:
        """Kiểu số nguyên 64-bit dùng cho tensor ONNX."""
        ...


class _AutoTokenizerClass(Protocol):
    """Giao diện factory nạp tokenizer từ thư mục cục bộ."""

    def from_pretrained(self, pretrained_model_name_or_path: str) -> object:
        """Nạp tokenizer từ thư mục hoặc tên mô hình."""
        ...


class _TransformersModule(Protocol):
    """Giao diện tối thiểu cho module transformers."""

    @property
    def AutoTokenizer(self) -> _AutoTokenizerClass:
        """Lớp AutoTokenizer."""
        ...


class _OrtModule(Protocol):
    """Giao diện tối thiểu cho module onnxruntime."""

    def InferenceSession(
        self, path_or_bytes: str, providers: list[str]
    ) -> "_OnnxSessionProtocol":
        """Tạo phiên suy luận ONNX Runtime."""
        ...


class _ArrayWithAstype(Protocol):
    """Giao diện mảng có phương thức chuyển kiểu astype."""

    def astype(self, dtype: object) -> object:
        """Ép kiểu phần tử mảng."""
        ...


class _ArrayWithTolist(Protocol):
    """Giao diện mảng có phương thức chuyển sang list Python."""

    def tolist(self) -> object:
        """Chuyển tensor đầu ra thành danh sách Python."""
        ...


class _TokenizerProtocol(Protocol):
    """Giao diện tối thiểu của bộ tách từ Hugging Face dùng cho suy luận ONNX."""

    def __call__(
        self,
        text: list[str],
        *,
        padding: bool,
        truncation: bool,
        max_length: int,
        return_tensors: str,
    ) -> Mapping[str, _ArrayWithAstype]:
        """Mã hóa danh sách văn bản thành input_ids và attention_mask dạng numpy."""
        ...


class _OnnxSessionProtocol(Protocol):
    """Giao diện tối thiểu của onnxruntime.InferenceSession."""

    def get_inputs(self) -> list[object]:
        """Trả về danh sách metadata các tensor đầu vào."""
        ...

    def run(
        self,
        output_names: list[str] | None,
        input_feed: dict[str, object],
    ) -> Sequence[_ArrayWithTolist]:
        """Chạy suy luận trên đồ thị ONNX và trả về danh sách tensor đầu ra."""
        ...


def softmax_rows(logits_rows: list[list[float]]) -> list[list[float]]:
    """Tính hàm Softmax ổn định số học (trừ max logit) cho từng hàng dự đoán."""
    results: list[list[float]] = []
    for row in logits_rows:
        if not row:
            raise ValueError("Hàng logits không được rỗng khi tính Softmax.")
        max_val = max(row)
        exps = [math.exp(val - max_val) for val in row]
        total = sum(exps)
        results.append([val / total for val in exps])
    return results


def is_zip_artifact(raw_bytes: bytes, source_hint: str = "") -> bool:
    """Nhận diện artifact dạng gói ZIP (PhoBERT ONNX) dựa vào tên file hoặc chữ ký PK."""
    return source_hint.lower().endswith(".zip") or raw_bytes[:2] == b"PK"


def create_onnx_bundle_zip(onnx_dir: Path, zip_out_path: Path) -> Path:
    """Đóng gói toàn bộ thư mục ONNX (model.onnx, tokenizer, metadata.json) thành 1 file ZIP."""
    if not onnx_dir.exists() or not onnx_dir.is_dir():
        raise FileNotFoundError(
            f"Không tìm thấy thư mục mô hình ONNX để đóng gói: {onnx_dir}"
        )

    zip_out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(
        zip_out_path, mode="w", compression=zipfile.ZIP_DEFLATED
    ) as zf:
        for file_path in sorted(onnx_dir.rglob("*")):
            if file_path.is_file():
                rel_name = file_path.relative_to(onnx_dir).as_posix()
                zf.write(file_path, arcname=rel_name)
    return zip_out_path


class OnnxSentimentClassifier:
    """Lớp bao bọc ONNX Runtime cho PhoBERT tuân thủ chuẩn predict_proba của FastAPI."""

    def __init__(
        self,
        session: _OnnxSessionProtocol,
        tokenizer: _TokenizerProtocol,
        labels: list[str],
        max_length: int = 128,
    ) -> None:
        """Khởi tạo bộ phân loại ONNX với phiên suy luận, tokenizer và danh sách nhãn."""
        if not labels:
            raise ValueError("Danh sách nhãn của mô hình ONNX không được rỗng.")
        self._session = session
        self._tokenizer = tokenizer
        self._classes = list(labels)
        self._max_length = max_length
        self._input_names = [
            str(getattr(inp, "name", "")) for inp in session.get_inputs()
        ]

    @property
    def classes_(self) -> list[str]:
        """Trả về danh sách nhãn cảm xúc theo đúng thứ tự logit đầu ra."""
        return self._classes

    def predict_proba(self, raw_documents: list[str]) -> list[list[float]]:
        """Mã hóa văn bản, chạy ONNX Runtime và chuẩn hóa xác suất bằng Softmax."""
        encoded = self._tokenizer(
            raw_documents,
            padding=True,
            truncation=True,
            max_length=self._max_length,
            return_tensors="np",
        )
        np_mod = cast(_NumpyModule, importlib.import_module("numpy"))
        int64_dtype = np_mod.int64
        feed: dict[str, object] = {}
        for name in self._input_names:
            if name in encoded:
                arr = encoded[name]
                feed[name] = arr.astype(int64_dtype) if hasattr(arr, "astype") else arr

        outputs = self._session.run(None, feed)
        raw_logits = outputs[0]
        logits_matrix = cast(
            list[list[float]],
            raw_logits.tolist() if hasattr(raw_logits, "tolist") else raw_logits,
        )
        return softmax_rows(logits_matrix)

    @classmethod
    def from_dir(
        cls,
        bundle_dir: Path,
        providers: list[str] | None = None,
    ) -> "OnnxSentimentClassifier":
        """Nạp OnnxSentimentClassifier từ thư mục chứa model.onnx, tokenizer và metadata.json."""
        model_file = bundle_dir / "model.onnx"
        meta_file = bundle_dir / "metadata.json"
        if not model_file.exists():
            raise FileNotFoundError(
                f"Không tìm thấy file model.onnx trong gói ONNX tại: {bundle_dir}"
            )
        if not meta_file.exists():
            raise FileNotFoundError(
                f"Không tìm thấy file metadata.json trong gói ONNX tại: {bundle_dir}"
            )

        meta = cast(
            dict[str, object], json.loads(meta_file.read_text(encoding="utf-8"))
        )
        raw_labels = meta.get("labels", ["negative", "neutral", "positive"])
        labels = (
            [str(x) for x in raw_labels]
            if isinstance(raw_labels, list)
            else ["negative", "neutral", "positive"]
        )
        max_length = int(cast(int | str, meta.get("max_length", 128)))

        ort = cast(_OrtModule, importlib.import_module("onnxruntime"))
        transformers_mod = cast(
            _TransformersModule, importlib.import_module("transformers")
        )
        tokenizer = cast(
            _TokenizerProtocol,
            transformers_mod.AutoTokenizer.from_pretrained(str(bundle_dir)),
        )

        selected_providers = providers or ["CPUExecutionProvider"]
        session = ort.InferenceSession(str(model_file), providers=selected_providers)
        return cls(
            session=session,
            tokenizer=tokenizer,
            labels=labels,
            max_length=max_length,
        )


def load_classifier_from_bytes(
    raw_bytes: bytes,
    source_hint: str = "model.joblib",
    providers: list[str] | None = None,
) -> SentimentClassifier:
    """Tự động nạp đúng bộ phân loại: gói ZIP (PhoBERT ONNX) hoặc file joblib (Baseline)."""
    if is_zip_artifact(raw_bytes, source_hint):
        extract_dir = Path(tempfile.mkdtemp(prefix="visent_onnx_"))
        with zipfile.ZipFile(io.BytesIO(raw_bytes), mode="r") as zf:
            zf.extractall(extract_dir)
        return OnnxSentimentClassifier.from_dir(extract_dir, providers=providers)

    loaded = joblib.load(io.BytesIO(raw_bytes))
    return cast(SentimentClassifier, loaded)

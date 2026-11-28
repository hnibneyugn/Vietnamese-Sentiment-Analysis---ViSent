"""Mô-đun fine-tune PhoBERT tối ưu cho GPU 8GB VRAM (fp16, gradient accumulation), xuất ONNX & log MLflow (Module 8)."""

import argparse
import importlib
import json
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

import yaml
from sklearn.metrics import accuracy_score, f1_score

from ml.src.models.export_onnx import (
    DEFAULT_BENCHMARK_OUT,
    DEFAULT_ONNX_DIR,
    DEFAULT_ONNX_ZIP_PATH,
    DEFAULT_PT_MODEL_DIR,
    benchmark_pytorch_vs_onnx,
    export_phobert_to_onnx,
)
from ml.src.models.train import (
    DEFAULT_CONFUSION_MATRIX_PATH,
    DEFAULT_DATA_PATH,
    DEFAULT_PARAMS_PATH,
    DEFAULT_PROCESSED_TEST_PATH,
    DEFAULT_PROCESSED_TRAIN_PATH,
    SORTED_LABELS,
    load_dataset,
    save_confusion_matrix,
)
from ml.src.tracking import (
    DEFAULT_EXPERIMENT_NAME,
    MlflowTracker,
    extract_dvc_data_hash,
)

LABEL_TO_ID: dict[str, int] = {lbl: idx for idx, lbl in enumerate(SORTED_LABELS)}
ID_TO_LABEL: dict[int, str] = {idx: lbl for idx, lbl in enumerate(SORTED_LABELS)}


@dataclass(frozen=True)
class PhoBertParams:
    """Cấu hình siêu tham số tối ưu cho GPU 8GB VRAM đọc từ params.yaml."""

    model_name: str = "vinai/phobert-base-v2"
    max_len: int = 128
    batch_size: int = 8
    grad_accum_steps: int = 4
    epochs: int = 5
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    fp16: bool = True
    random_state: int = 42
    onnx_opset: int = 17


@dataclass(frozen=True)
class PhoBertTrainResult:
    """Kết quả huấn luyện PhoBERT, xuất ONNX và thông tin MLflow Run."""

    onnx_zip_path: Path
    num_samples: int
    train_accuracy: float
    train_macro_f1: float
    test_accuracy: float
    test_macro_f1: float
    device: str
    pytorch_latency_ms: float
    onnx_cpu_latency_ms: float
    max_prob_diff: float
    run_id: str | None = None
    artifact_uri: str | None = None


def load_phobert_params(params_path: Path = DEFAULT_PARAMS_PATH) -> PhoBertParams:
    """Đọc cấu hình mục phobert trong params.yaml hoặc trả về mặc định an toàn cho 8GB VRAM."""
    if not params_path.exists():
        return PhoBertParams()

    raw = yaml.safe_load(params_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return PhoBertParams()

    cfg = raw.get("phobert")
    if not isinstance(cfg, dict):
        return PhoBertParams()

    return PhoBertParams(
        model_name=str(cfg.get("model_name", "vinai/phobert-base-v2")),
        max_len=int(cast(int | str, cfg.get("max_len", 128))),
        batch_size=int(cast(int | str, cfg.get("batch_size", 8))),
        grad_accum_steps=int(cast(int | str, cfg.get("grad_accum_steps", 4))),
        epochs=int(cast(int | str, cfg.get("epochs", 5))),
        learning_rate=float(cast(float | int | str, cfg.get("learning_rate", 2e-5))),
        weight_decay=float(cast(float | int | str, cfg.get("weight_decay", 0.01))),
        fp16=bool(cfg.get("fp16", True)),
        random_state=int(cast(int | str, cfg.get("random_state", 42))),
        onnx_opset=int(cast(int | str, cfg.get("onnx_opset", 17))),
    )


def estimate_effective_batch_size(params: PhoBertParams) -> int:
    """Tính kích thước batch hiệu dụng (batch_size * grad_accum_steps)."""
    if params.batch_size <= 0 or params.grad_accum_steps <= 0:
        raise ValueError("batch_size và grad_accum_steps phải lớn hơn 0.")
    return params.batch_size * params.grad_accum_steps


class _TensorLike(Protocol):
    """Giao diện tensor PyTorch tối thiểu."""

    def to(self, device: str) -> "_TensorLike":
        """Chuyển tensor sang CPU hoặc CUDA."""
        ...

    def cpu(self) -> "_TensorLike":
        """Đưa tensor về CPU."""
        ...

    def tolist(self) -> list[int]:
        """Chuyển tensor chỉ số nhãn sang danh sách số nguyên."""
        ...


class _LogitsContainer(Protocol):
    """Giao diện kết quả forward pass của mô hình PyTorch."""

    @property
    def logits(self) -> _TensorLike:
        """Tensor logits đầu ra."""
        ...


class _TrainableClassifier(Protocol):
    """Giao diện mô hình PyTorch dùng cho suy luận mini-batch."""

    def eval(self) -> object:
        """Chuyển sang chế độ đánh giá."""
        ...

    def __call__(self, **kwargs: _TensorLike) -> _LogitsContainer:
        """Thực thi forward pass."""
        ...


class _TokenizerCallable(Protocol):
    """Giao diện bộ tách từ Hugging Face."""

    def __call__(
        self,
        text: list[str],
        *,
        padding: bool,
        truncation: bool,
        max_length: int,
        return_tensors: str,
    ) -> dict[str, _TensorLike]:
        """Mã hóa văn bản đầu vào."""
        ...


class _TorchEvalHelper(Protocol):
    """Giao diện rút gọn của module torch cho hàm suy luận."""

    def no_grad(self) -> object:
        """Context manager tắt tính gradient."""
        ...

    def argmax(self, tensor: _TensorLike, dim: int = -1) -> _TensorLike:
        """Tìm chỉ số có giá trị lớn nhất theo chiều dim."""
        ...


def _set_deterministic_seed(seed: int, torch_mod: object) -> None:
    """Cố định hạt giống ngẫu nhiên cho Python và PyTorch để đảm bảo tính tái lập."""
    random.seed(seed)
    manual_seed = getattr(torch_mod, "manual_seed", None)
    if callable(manual_seed):
        manual_seed(seed)
    cuda_mod = getattr(torch_mod, "cuda", None)
    if cuda_mod is not None and bool(cuda_mod.is_available()):
        cuda_mod.manual_seed_all(seed)


def _predict_labels_pytorch(
    model: _TrainableClassifier,
    tokenizer: _TokenizerCallable,
    texts: list[str],
    max_len: int,
    batch_size: int,
    device: str,
    torch_mod: _TorchEvalHelper,
) -> list[str]:
    """Dự đoán danh sách nhãn cảm xúc bằng mô hình PyTorch theo từng mini-batch."""
    model.eval()
    preds: list[str] = []

    with torch_mod.no_grad():  # type: ignore[attr-defined]
        for start_idx in range(0, len(texts), batch_size):
            batch_texts = texts[start_idx : start_idx + batch_size]
            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            )
            enc_dev = {k: v.to(device) for k, v in enc.items()}
            out = model(**enc_dev)
            batch_ids = torch_mod.argmax(out.logits, dim=-1).cpu().tolist()
            preds.extend(ID_TO_LABEL[idx] for idx in batch_ids)
    return preds


def train_phobert_and_export(
    data_path: Path = DEFAULT_PROCESSED_TRAIN_PATH,
    test_data_path: Path | None = None,
    params_path: Path = DEFAULT_PARAMS_PATH,
    params_override: PhoBertParams | None = None,
    pt_model_dir: Path = DEFAULT_PT_MODEL_DIR,
    onnx_dir: Path = DEFAULT_ONNX_DIR,
    onnx_zip_path: Path = DEFAULT_ONNX_ZIP_PATH,
    confusion_matrix_path: Path = DEFAULT_CONFUSION_MATRIX_PATH,
    benchmark_out_path: Path = DEFAULT_BENCHMARK_OUT,
    tracking_uri: str | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    run_name: str | None = None,
    run_metadata_out: Path | None = None,
) -> PhoBertTrainResult:
    """Fine-tune PhoBERT (hỗ trợ fp16 + gradient accumulation), xuất ONNX và log lên MLflow."""
    texts, labels = load_dataset(data_path)
    params = (
        params_override
        if params_override is not None
        else load_phobert_params(params_path)
    )
    effective_batch = estimate_effective_batch_size(params)

    resolved_test = test_data_path
    if resolved_test is None and DEFAULT_PROCESSED_TEST_PATH.exists():
        resolved_test = DEFAULT_PROCESSED_TEST_PATH

    if resolved_test is not None and resolved_test.exists():
        test_texts, test_labels = load_dataset(resolved_test)
    else:
        test_texts, test_labels = texts, labels

    torch = importlib.import_module("torch")
    transformers_mod = importlib.import_module("transformers")
    _set_deterministic_seed(params.random_state, torch)

    use_cuda = bool(torch.cuda.is_available())
    device = "cuda" if use_cuda else "cpu"
    use_fp16 = bool(params.fp16 and use_cuda)

    tokenizer = transformers_mod.AutoTokenizer.from_pretrained(params.model_name)
    model = transformers_mod.AutoModelForSequenceClassification.from_pretrained(
        params.model_name,
        num_labels=len(SORTED_LABELS),
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
    )
    model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=params.learning_rate,
        weight_decay=params.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    indices = list(range(len(texts)))
    model.train()
    for _epoch in range(params.epochs):
        random.shuffle(indices)
        optimizer.zero_grad()

        for step_in_epoch, start_idx in enumerate(
            range(0, len(indices), params.batch_size), start=1
        ):
            batch_idx = indices[start_idx : start_idx + params.batch_size]
            batch_texts = [texts[i] for i in batch_idx]
            batch_y = torch.tensor(
                [LABEL_TO_ID[labels[i]] for i in batch_idx],
                dtype=torch.long,
                device=device,
            )
            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=params.max_len,
                return_tensors="pt",
            )
            enc_dev = {k: v.to(device) for k, v in encoded.items()}

            with torch.amp.autocast("cuda", enabled=use_fp16):
                outputs = model(**enc_dev, labels=batch_y)
                loss = outputs.loss / params.grad_accum_steps

            scaler.scale(loss).backward()

            is_last_batch = (start_idx + params.batch_size) >= len(indices)
            if step_in_epoch % params.grad_accum_steps == 0 or is_last_batch:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

    train_preds = _predict_labels_pytorch(
        cast(_TrainableClassifier, model),
        cast(_TokenizerCallable, tokenizer),
        texts,
        params.max_len,
        params.batch_size,
        device,
        cast(_TorchEvalHelper, torch),
    )
    test_preds = _predict_labels_pytorch(
        cast(_TrainableClassifier, model),
        cast(_TokenizerCallable, tokenizer),
        test_texts,
        params.max_len,
        params.batch_size,
        device,
        cast(_TorchEvalHelper, torch),
    )
    train_acc = float(accuracy_score(labels, train_preds))
    train_f1 = float(f1_score(labels, train_preds, average="macro"))
    test_acc = float(accuracy_score(test_labels, test_preds))
    test_f1 = float(f1_score(test_labels, test_preds, average="macro"))

    pt_model_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(pt_model_dir))
    tokenizer.save_pretrained(str(pt_model_dir))

    cm_file = save_confusion_matrix(test_labels, test_preds, confusion_matrix_path)
    zip_file = export_phobert_to_onnx(
        pt_model_dir=pt_model_dir,
        onnx_out_dir=onnx_dir,
        zip_out_path=onnx_zip_path,
        max_length=params.max_len,
        opset_version=params.onnx_opset,
        labels=list(SORTED_LABELS),
    )
    bench = benchmark_pytorch_vs_onnx(
        pt_model_dir=pt_model_dir,
        onnx_dir=onnx_dir,
        sample_texts=test_texts[: min(len(test_texts), 10)],
        max_length=params.max_len,
        benchmark_out=benchmark_out_path,
        zip_path=zip_file,
        device=device,
    )

    dvc_hash = extract_dvc_data_hash()
    logged_run_id: str | None = None
    logged_artifact_uri: str | None = None
    if tracking_uri:
        tracker = MlflowTracker(tracking_uri)
        exp_id = tracker.get_or_create_experiment(experiment_name)
        effective_run_name = (
            run_name
            if run_name
            else f"phobert_ep{params.epochs}_bs{params.batch_size}x{params.grad_accum_steps}_fp16{int(use_fp16)}"
        )
        run_info = tracker.start_run(
            experiment_id=exp_id,
            run_name=effective_run_name,
            tags={
                "dvc.data_md5": dvc_hash,
                "model.type": "phobert-onnx",
                "compute.device": device,
            },
        )
        tracker.log_batch(
            run_id=run_info.run_id,
            params={
                "model_name": params.model_name,
                "max_len": params.max_len,
                "batch_size": params.batch_size,
                "grad_accum_steps": params.grad_accum_steps,
                "effective_batch_size": effective_batch,
                "epochs": params.epochs,
                "learning_rate": params.learning_rate,
                "fp16": int(use_fp16),
                "random_state": params.random_state,
                "dvc_data_md5": dvc_hash,
            },
            metrics={
                "train_accuracy": round(train_acc, 4),
                "train_macro_f1": round(train_f1, 4),
                "test_accuracy": round(test_acc, 4),
                "test_macro_f1": round(test_f1, 4),
                "pytorch_latency_ms": bench.pytorch_latency_ms,
                "onnx_cpu_latency_ms": bench.onnx_cpu_latency_ms,
                "onnx_max_prob_diff": bench.max_prob_diff,
                "num_samples": len(texts),
            },
        )
        tracker.log_artifact(run_info, cm_file, "confusion_matrix.json")
        tracker.log_artifact(run_info, benchmark_out_path, "onnx_benchmark.json")
        tracker.log_artifact(run_info, zip_file, zip_file.name)
        tracker.end_run(run_info.run_id, status="FINISHED")
        logged_run_id = run_info.run_id
        logged_artifact_uri = run_info.artifact_uri

    if run_metadata_out is not None:
        meta_payload: dict[str, object] = {
            "run_id": logged_run_id,
            "artifact_uri": logged_artifact_uri,
            "artifact_filename": zip_file.name,
            "model_type": "phobert-onnx",
            "dvc_data_md5": dvc_hash,
            "device": device,
            "train_accuracy": round(train_acc, 4),
            "train_macro_f1": round(train_f1, 4),
            "test_accuracy": round(test_acc, 4),
            "test_macro_f1": round(test_f1, 4),
            "pytorch_latency_ms": bench.pytorch_latency_ms,
            "onnx_cpu_latency_ms": bench.onnx_cpu_latency_ms,
            "max_prob_diff": bench.max_prob_diff,
            "num_samples": len(texts),
        }
        run_metadata_out.parent.mkdir(parents=True, exist_ok=True)
        run_metadata_out.write_text(
            json.dumps(meta_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    return PhoBertTrainResult(
        onnx_zip_path=zip_file,
        num_samples=len(texts),
        train_accuracy=train_acc,
        train_macro_f1=train_f1,
        test_accuracy=test_acc,
        test_macro_f1=test_f1,
        device=device,
        pytorch_latency_ms=bench.pytorch_latency_ms,
        onnx_cpu_latency_ms=bench.onnx_cpu_latency_ms,
        max_prob_diff=bench.max_prob_diff,
        run_id=logged_run_id,
        artifact_uri=logged_artifact_uri,
    )


def main(argv: list[str] | None = None) -> int:
    """Điểm khởi chạy CLI fine-tune PhoBERT trên GPU/CPU, xuất ONNX và log MLflow."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Fine-tune PhoBERT (fp16 + gradient accumulation), xuất ONNX và log MLflow."
    )
    parser.add_argument("--data-path", type=Path, default=None, help="File train CSV.")
    parser.add_argument("--test-path", type=Path, default=None, help="File test CSV.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Ghi đè batch_size (hữu ích khi phá thử tìm ngưỡng OOM VRAM).",
    )
    parser.add_argument(
        "--epochs", type=int, default=None, help="Ghi đè số lượng epochs huấn luyện."
    )
    parser.add_argument(
        "--tracking-uri",
        type=str,
        default=os.getenv("MLFLOW_TRACKING_URI"),
        help="Địa chỉ MLflow Tracking Server.",
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default=DEFAULT_EXPERIMENT_NAME,
        help="Tên Experiment trên MLflow.",
    )
    parser.add_argument(
        "--run-name", type=str, default=None, help="Tên Run trên MLflow."
    )
    parser.add_argument(
        "--run-metadata-out",
        type=Path,
        default=None,
        help="Đường dẫn file JSON metadata xuất ra cho scripts/promote_model.py.",
    )
    args = parser.parse_args(argv if argv is not None else [])

    resolved_data = args.data_path
    if resolved_data is None:
        resolved_data = (
            DEFAULT_PROCESSED_TRAIN_PATH
            if DEFAULT_PROCESSED_TRAIN_PATH.exists()
            else DEFAULT_DATA_PATH
        )

    base_params = load_phobert_params()
    override = PhoBertParams(
        model_name=base_params.model_name,
        max_len=base_params.max_len,
        batch_size=args.batch_size
        if args.batch_size is not None
        else base_params.batch_size,
        grad_accum_steps=base_params.grad_accum_steps,
        epochs=args.epochs if args.epochs is not None else base_params.epochs,
        learning_rate=base_params.learning_rate,
        weight_decay=base_params.weight_decay,
        fp16=base_params.fp16,
        random_state=base_params.random_state,
        onnx_opset=base_params.onnx_opset,
    )

    result = train_phobert_and_export(
        data_path=resolved_data,
        test_data_path=args.test_path,
        params_override=override,
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment_name,
        run_name=args.run_name,
        run_metadata_out=args.run_metadata_out,
    )

    print("=" * 68)
    print("  VISENT MLOPS — HUẤN LUYỆN PHOBERT + XUẤT ONNX")
    print("=" * 68)
    print(f"  Thiết bị huấn luyện    : {result.device}")
    print(f"  Số mẫu huấn luyện      : {result.num_samples}")
    print(
        f"  Train Accuracy / F1    : {result.train_accuracy:.4f} / {result.train_macro_f1:.4f}"
    )
    print(
        f"  Test Accuracy / F1     : {result.test_accuracy:.4f} / {result.test_macro_f1:.4f}"
    )
    print(
        f"  Latency PyTorch / ONNX : {result.pytorch_latency_ms} ms / {result.onnx_cpu_latency_ms} ms"
    )
    print(f"  Độ lệch xác suất max   : {result.max_prob_diff}")
    print(f"  Gói ONNX ZIP           : {result.onnx_zip_path}")
    if result.run_id:
        print(f"  MLflow Run ID          : {result.run_id}")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

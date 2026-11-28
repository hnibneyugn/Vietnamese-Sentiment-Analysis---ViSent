"""Bộ kiểm thử toàn diện cho Module 8: PhoBERT, ONNX Runtime, Export/Benchmark và Jenkins GPU Agent."""

import importlib
import io
import json
import re
import types
import zipfile
from pathlib import Path
from unittest.mock import MagicMock

import joblib
import pytest
import yaml

from backend.api.main import load_model_from_mlflow, load_model_if_exists
from ml.src.models.export_onnx import (
    benchmark_pytorch_vs_onnx,
    compute_probability_diff,
    export_phobert_to_onnx,
)
from ml.src.models.export_onnx import main as export_main
from ml.src.models.onnx_runtime import (
    OnnxSentimentClassifier,
    create_onnx_bundle_zip,
    is_zip_artifact,
    load_classifier_from_bytes,
    softmax_rows,
)
from ml.src.models.train import build_pipeline
from ml.src.models.train_phobert import (
    PhoBertParams,
    estimate_effective_batch_size,
    load_phobert_params,
    train_phobert_and_export,
)
from ml.src.models.train_phobert import main as phobert_main
from scripts.promote_model import register_and_promote, smoke_test_model_bytes

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class _FakeTensor:
    """Tensor giả lập hỗ trợ các phép toán PyTorch cơ bản trong kiểm thử đơn vị."""

    def __init__(self, data: object) -> None:
        self._data = data
        self.dtype_cast = False

    def to(self, _device: str) -> "_FakeTensor":
        return self

    def detach(self) -> "_FakeTensor":
        return self

    def cpu(self) -> "_FakeTensor":
        return self

    def astype(self, _dtype: object) -> "_FakeTensor":
        self.dtype_cast = True
        return self

    def tolist(self) -> object:
        return self._data

    def __truediv__(self, _other: float) -> "_FakeTensor":
        return self

    def backward(self) -> None:
        return None


class _FakeOnnxSession:
    """Phiên ONNX Runtime giả lập trả về logits theo từ khóa cảm xúc."""

    def get_inputs(self) -> list[object]:
        inp1 = types.SimpleNamespace(name="input_ids")
        inp2 = types.SimpleNamespace(name="attention_mask")
        return [inp1, inp2]

    def run(
        self, output_names: list[str] | None, input_feed: dict[str, object]
    ) -> list[_FakeTensor]:
        _ = output_names
        raw = getattr(input_feed["input_ids"], "_data", [[0]])
        logits: list[list[float]] = []
        for row in raw:
            code = row[0] if row else 1
            if code == 2:
                logits.append([0.1, 0.2, 4.0])  # positive
            elif code == 0:
                logits.append([4.0, 0.2, 0.1])  # negative
            else:
                logits.append([0.2, 3.0, 0.2])  # neutral
        return [_FakeTensor(logits)]


class _FakeTokenizer:
    """Bộ tách từ giả lập sinh mã token theo nội dung tích cực / tiêu cực."""

    def __call__(
        self,
        text: list[str],
        *,
        padding: bool | str = True,
        truncation: bool = True,
        max_length: int = 128,
        return_tensors: str = "np",
    ) -> dict[str, _FakeTensor]:
        _ = (padding, truncation, max_length, return_tensors)
        ids: list[list[int]] = []
        masks: list[list[int]] = []
        for doc in text:
            lowered = doc.lower()
            if "tốt" in lowered or "hài lòng" in lowered or "nhanh" in lowered:
                ids.append([2, 5])
            elif "lỗi" in lowered or "kém" in lowered or "thất vọng" in lowered:
                ids.append([0, 4])
            else:
                ids.append([1, 3])
            masks.append([1, 1])
        return {"input_ids": _FakeTensor(ids), "attention_mask": _FakeTensor(masks)}

    def save_pretrained(self, out_dir: str) -> None:
        (Path(out_dir) / "tokenizer_config.json").write_text("{}", encoding="utf-8")


class _FakePytorchModel:
    """Mô hình PhoBERT PyTorch giả lập cho train_phobert và export_onnx."""

    def __call__(
        self,
        input_ids: _FakeTensor,
        attention_mask: _FakeTensor | None = None,
        labels: _FakeTensor | None = None,
    ) -> object:
        _ = attention_mask
        raw = input_ids.tolist()
        rows = raw if isinstance(raw, list) else [[1]]
        logits: list[list[float]] = []
        for row in rows:
            code = row[0] if isinstance(row, list) and row else 1
            if code == 2:
                logits.append([0.1, 0.2, 4.0])
            elif code == 0:
                logits.append([4.0, 0.2, 0.1])
            else:
                logits.append([0.2, 3.0, 0.2])
        loss_val = _FakeTensor(0.25) if labels is not None else None
        return types.SimpleNamespace(logits=_FakeTensor(logits), loss=loss_val)

    def parameters(self) -> list[object]:
        return []

    def to(self, _device: str) -> "_FakePytorchModel":
        return self

    def train(self) -> None:
        return None

    def eval(self) -> None:
        return None

    def save_pretrained(self, out_dir: str) -> None:
        (Path(out_dir) / "config.json").write_text("{}", encoding="utf-8")


def _build_fake_ml_modules(
    monkeypatch: pytest.MonkeyPatch, cuda_available: bool = False
) -> None:
    """Đăng ký các module giả lập torch, transformers, onnxruntime, numpy qua importlib."""

    class _NoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: object) -> None:
            return None

    class _DummyOptimizer:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def zero_grad(self) -> None:
            return None

    class _DummyScaler:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def scale(self, loss: _FakeTensor) -> _FakeTensor:
            return loss

        def step(self, _opt: object) -> None:
            return None

        def update(self) -> None:
            return None

    def fake_argmax(tensor: _FakeTensor, dim: int = -1) -> _FakeTensor:
        _ = dim
        rows = tensor.tolist()
        if isinstance(rows, list):
            return _FakeTensor(
                [
                    max(range(len(r)), key=lambda i: r[i])
                    for r in rows
                    if isinstance(r, list)
                ]
            )
        return _FakeTensor([1])

    def fake_export(_model: object, _args: object, f: str, **_kwargs: object) -> None:
        Path(f).write_bytes(b"fake-onnx-binary")

    fake_torch = types.SimpleNamespace(
        long="int64",
        cuda=types.SimpleNamespace(
            is_available=lambda: cuda_available,
            manual_seed_all=lambda _s: None,
        ),
        manual_seed=lambda _s: None,
        no_grad=lambda: _NoGrad(),
        argmax=fake_argmax,
        tensor=lambda vals, **_kw: _FakeTensor(vals),
        optim=types.SimpleNamespace(AdamW=_DummyOptimizer),
        amp=types.SimpleNamespace(
            GradScaler=lambda *_a, **_kw: _DummyScaler(),
            autocast=lambda *_a, **_kw: _NoGrad(),
        ),
        onnx=types.SimpleNamespace(export=fake_export),
    )

    fake_transformers = types.SimpleNamespace(
        AutoTokenizer=types.SimpleNamespace(
            from_pretrained=lambda _name: _FakeTokenizer()
        ),
        AutoModelForSequenceClassification=types.SimpleNamespace(
            from_pretrained=lambda _name, **_kw: _FakePytorchModel()
        ),
    )
    fake_ort = types.SimpleNamespace(
        InferenceSession=lambda _path, **_kw: _FakeOnnxSession()
    )
    fake_numpy = types.SimpleNamespace(int64="int64")

    mapping: dict[str, object] = {
        "torch": fake_torch,
        "transformers": fake_transformers,
        "onnxruntime": fake_ort,
        "numpy": fake_numpy,
    }

    real_import = importlib.import_module

    def fake_import(name: str, package: str | None = None) -> object:
        if name in mapping:
            return mapping[name]
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", fake_import)


def _create_sample_onnx_zip(tmp_path: Path, name: str = "phobert_onnx.zip") -> Path:
    """Tạo một gói ZIP ONNX hợp lệ phục vụ kiểm thử nạp và smoke test."""
    onnx_dir = tmp_path / "onnx_bundle"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    (onnx_dir / "model.onnx").write_bytes(b"fake-onnx-model")
    (onnx_dir / "metadata.json").write_text(
        json.dumps({"labels": ["negative", "neutral", "positive"], "max_length": 128}),
        encoding="utf-8",
    )
    return create_onnx_bundle_zip(onnx_dir, tmp_path / name)


# =====================================================================
# 1. KIỂM THỬ ONNX RUNTIME WRAPPER & BUNDLE (ml/src/models/onnx_runtime.py)
# =====================================================================
def test_onnx_runtime_softmax_zip_and_classifier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kiểm tra softmax_rows, đóng gói ZIP, OnnxSentimentClassifier và load_classifier_from_bytes."""
    probs = softmax_rows([[1.0, 2.0, 3.0]])
    assert len(probs[0]) == 3
    assert sum(probs[0]) == pytest.approx(1.0, abs=1e-6)
    assert probs[0][2] > probs[0][1] > probs[0][0]

    with pytest.raises(ValueError, match=r"không được rỗng"):
        softmax_rows([[]])

    with pytest.raises(ValueError, match=r"không được rỗng"):
        OnnxSentimentClassifier(_FakeOnnxSession(), _FakeTokenizer(), [])

    assert is_zip_artifact(b"abc", "models/phobert_onnx.zip") is True
    assert is_zip_artifact(b"PK\x03\x04...", "unknown") is True
    assert is_zip_artifact(b"\x80\x04", "model.joblib") is False

    with pytest.raises(FileNotFoundError, match=r"Không tìm thấy thư mục mô hình ONNX"):
        create_onnx_bundle_zip(tmp_path / "no_dir", tmp_path / "out.zip")

    # Kiểm tra thiếu model.onnx / metadata.json khi nạp from_dir
    empty_bundle = tmp_path / "empty_bundle"
    empty_bundle.mkdir()
    with pytest.raises(FileNotFoundError, match=r"model\.onnx"):
        OnnxSentimentClassifier.from_dir(empty_bundle)

    (empty_bundle / "model.onnx").write_bytes(b"onnx")
    with pytest.raises(FileNotFoundError, match=r"metadata\.json"):
        OnnxSentimentClassifier.from_dir(empty_bundle)

    # Kiểm tra nạp thành công cả gói ONNX ZIP và joblib qua load_classifier_from_bytes
    _build_fake_ml_modules(monkeypatch)
    zip_path = _create_sample_onnx_zip(tmp_path)
    clf_onnx = load_classifier_from_bytes(
        zip_path.read_bytes(), source_hint=str(zip_path)
    )
    assert clf_onnx.classes_ == ["negative", "neutral", "positive"]
    out_probs = clf_onnx.predict_proba(["Sản phẩm rất tốt, cực kỳ hài lòng"])
    assert out_probs[0][2] > 0.8

    # Nhánh joblib baseline
    pipe = build_pipeline()
    pipe.fit(["tốt quá", "tệ quá", "bình thường"], ["positive", "negative", "neutral"])
    buf = io.BytesIO()
    joblib.dump(pipe, buf)
    clf_joblib = load_classifier_from_bytes(buf.getvalue(), source_hint="model.joblib")
    assert len(clf_joblib.predict_proba(["tốt quá"])[0]) == 3


# =====================================================================
# 2. KIỂM THỬ EXPORT ONNX & BENCHMARK (ml/src/models/export_onnx.py)
# =====================================================================
def test_export_onnx_and_benchmark_flows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kiểm tra compute_probability_diff, export_phobert_to_onnx, benchmark và CLI main."""
    diff, match = compute_probability_diff([[0.1, 0.9]], [[0.12, 0.88]])
    assert diff == pytest.approx(0.02, abs=1e-6)
    assert match is True

    _, mismatch = compute_probability_diff([[0.1, 0.9]], [[0.8, 0.2]])
    assert mismatch is False

    with pytest.raises(ValueError, match=r"phải cùng kích thước"):
        compute_probability_diff([], [[0.5, 0.5]])

    with pytest.raises(
        FileNotFoundError, match=r"Không tìm thấy thư mục mô hình PyTorch"
    ):
        export_phobert_to_onnx(pt_model_dir=tmp_path / "missing_pt")

    _build_fake_ml_modules(monkeypatch)
    pt_dir = tmp_path / "pt_model"
    onnx_dir = tmp_path / "onnx_model"
    zip_out = tmp_path / "phobert_onnx.zip"
    bench_out = tmp_path / "onnx_benchmark.json"
    pt_dir.mkdir()

    produced_zip = export_phobert_to_onnx(
        pt_model_dir=pt_dir,
        onnx_out_dir=onnx_dir,
        zip_out_path=zip_out,
        max_length=128,
        opset_version=17,
    )
    assert produced_zip.exists()
    with zipfile.ZipFile(produced_zip, "r") as zf:
        assert "model.onnx" in zf.namelist()
        assert "metadata.json" in zf.namelist()

    bench = benchmark_pytorch_vs_onnx(
        pt_model_dir=pt_dir,
        onnx_dir=onnx_dir,
        benchmark_out=bench_out,
        zip_path=produced_zip,
        device="cpu",
    )
    assert bench.predictions_match is True
    assert bench.max_prob_diff == 0.0
    assert bench_out.exists()

    monkeypatch.setattr("ml.src.models.export_onnx.DEFAULT_BENCHMARK_OUT", bench_out)
    assert (
        export_main(
            [
                "--pt-dir",
                str(pt_dir),
                "--onnx-dir",
                str(onnx_dir),
                "--zip-out",
                str(zip_out),
            ]
        )
        == 0
    )
    assert (
        export_main(
            [
                "--pt-dir",
                str(pt_dir),
                "--onnx-dir",
                str(onnx_dir),
                "--zip-out",
                str(zip_out),
                "--benchmark-only",
            ]
        )
        == 0
    )


# =====================================================================
# 3. KIỂM THỬ FINE-TUNE PHOBERT (ml/src/models/train_phobert.py)
# =====================================================================
def test_phobert_params_and_training_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kiểm tra load_phobert_params, estimate_effective_batch_size, train_phobert_and_export và CLI main."""
    # Kiểm tra các nhánh fallback của load_phobert_params
    assert load_phobert_params(tmp_path / "no_params.yaml").max_len == 128

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("- not_a_dict\n", encoding="utf-8")
    assert load_phobert_params(bad_yaml).batch_size == 8

    no_phobert_yaml = tmp_path / "no_phobert.yaml"
    no_phobert_yaml.write_text("train:\n  c_value: 1.0\n", encoding="utf-8")
    assert load_phobert_params(no_phobert_yaml).fp16 is True

    real_params = load_phobert_params(PROJECT_ROOT / "params.yaml")
    assert real_params.max_len == 128
    assert estimate_effective_batch_size(real_params) == 32

    with pytest.raises(ValueError, match=r"lớn hơn 0"):
        estimate_effective_batch_size(PhoBertParams(batch_size=0))

    # Tạo tập train/test mini khớp với FakeTokenizer
    train_csv = tmp_path / "train.csv"
    test_csv = tmp_path / "test.csv"
    csv_body = (
        "text,label\n"
        "Sản phẩm rất tốt hài lòng,positive\n"
        "Giao hàng nhanh dùng tốt,positive\n"
        "Hàng lỗi chất lượng kém,negative\n"
        "Thất vọng hàng quá kém,negative\n"
        "Sản phẩm tạm ổn bình thường,neutral\n"
        "Mọi thứ ở mức trung bình,neutral\n"
    )
    train_csv.write_text(csv_body, encoding="utf-8")
    test_csv.write_text(csv_body, encoding="utf-8")

    _build_fake_ml_modules(monkeypatch, cuda_available=True)

    def fake_urlopen(req: object, timeout: int = 30) -> MagicMock:
        url = str(getattr(req, "full_url", ""))
        body = b"{}"
        if "experiments/get-by-name" in url:
            body = b'{"experiment": {"experiment_id": "1"}}'
        elif "runs/create" in url:
            body = b'{"run": {"info": {"run_id": "run-phobert-1", "artifact_uri": "mlflow-artifacts:/1/run-phobert-1/artifacts"}}}'
        cm = MagicMock()
        cm.__enter__.return_value.read.return_value = body
        return cm

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    meta_out = tmp_path / "metrics" / "phobert_run.json"
    res = train_phobert_and_export(
        data_path=train_csv,
        test_data_path=test_csv,
        params_override=PhoBertParams(
            batch_size=4, grad_accum_steps=2, epochs=2, fp16=True
        ),
        pt_model_dir=tmp_path / "pt",
        onnx_dir=tmp_path / "onnx",
        onnx_zip_path=tmp_path / "phobert_onnx.zip",
        confusion_matrix_path=tmp_path / "cm.json",
        benchmark_out_path=tmp_path / "bench.json",
        tracking_uri="http://localhost:5001",
        run_metadata_out=meta_out,
    )
    assert res.device == "cuda"
    assert res.test_macro_f1 == 1.0
    assert res.onnx_zip_path.exists()
    assert res.run_id == "run-phobert-1"
    meta = json.loads(meta_out.read_text(encoding="utf-8"))
    assert meta["artifact_filename"] == "phobert_onnx.zip"
    assert meta["model_type"] == "phobert-onnx"

    # Nhánh không có test_csv và không truyền tracking_uri qua CLI main
    monkeypatch.setattr(
        "ml.src.models.train_phobert.DEFAULT_PT_MODEL_DIR", tmp_path / "pt2"
    )
    monkeypatch.setattr(
        "ml.src.models.train_phobert.DEFAULT_ONNX_DIR", tmp_path / "onnx2"
    )
    monkeypatch.setattr(
        "ml.src.models.train_phobert.DEFAULT_ONNX_ZIP_PATH", tmp_path / "phobert2.zip"
    )
    monkeypatch.setattr(
        "ml.src.models.train_phobert.DEFAULT_CONFUSION_MATRIX_PATH",
        tmp_path / "cm2.json",
    )
    monkeypatch.setattr(
        "ml.src.models.train_phobert.DEFAULT_BENCHMARK_OUT", tmp_path / "bench2.json"
    )
    monkeypatch.setattr(
        "ml.src.models.train_phobert.DEFAULT_PROCESSED_TEST_PATH",
        tmp_path / "nonexistent_test.csv",
    )
    assert (
        phobert_main(
            [
                "--data-path",
                str(train_csv),
                "--batch-size",
                "4",
                "--epochs",
                "1",
            ]
        )
        == 0
    )


# =====================================================================
# 4. KIỂM THỬ TÍCH HỢP ONNX ZIP TRONG FASTAPI & PROMOTE_MODEL
# =====================================================================
def test_api_and_promote_support_onnx_zip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kiểm tra FastAPI và promote_model nạp + smoke test gói phobert_onnx.zip mượt mà."""
    _build_fake_ml_modules(monkeypatch)
    zip_path = _create_sample_onnx_zip(tmp_path)
    zip_bytes = zip_path.read_bytes()

    # 1. FastAPI load_model_if_exists đọc file .zip trên đĩa
    loaded_local = load_model_if_exists(zip_path)
    assert loaded_local is not None
    assert loaded_local.classes_ == ["negative", "neutral", "positive"]

    # 2. smoke_test_model_bytes xác thực gói ZIP ONNX
    latency = smoke_test_model_bytes(zip_bytes, source_hint="phobert_onnx.zip")
    assert latency >= 0.0

    # 3. FastAPI load_model_from_mlflow & register_and_promote dùng artifact phobert_onnx.zip
    def fake_urlopen_onnx(req: object, timeout: int = 30) -> MagicMock:
        url = str(getattr(req, "full_url", ""))
        method = str(getattr(req, "method", "GET"))
        body = b"{}"
        if "registered-models/alias" in url and method == "GET":
            body = b'{"model_version": {"name": "visent-sentiment", "version": "5", "run_id": "r-pb", "source": "mlflow-artifacts:/1/r-pb/artifacts/phobert_onnx.zip"}}'
        elif "runs/get" in url:
            body = b'{"run": {"data": {"metrics": [{"key": "test_macro_f1", "value": 0.85}]}}}'
        elif "registered-models/get" in url:
            body = b'{"registered_model": {"name": "visent-sentiment"}}'
        elif "model-versions/create" in url:
            body = b'{"model_version": {"name": "visent-sentiment", "version": "6", "run_id": "r-pb-new", "source": "mlflow-artifacts:/1/r-pb-new/artifacts/phobert_onnx.zip"}}'
        elif "/api/2.0/mlflow-artifacts/artifacts/" in url:
            body = zip_bytes

        cm = MagicMock()
        cm.__enter__.return_value.read.return_value = body
        return cm

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen_onnx)

    api_res = load_model_from_mlflow(
        "http://localhost:5001", "visent-sentiment", "production"
    )
    assert api_res.model is not None
    assert api_res.version == "5"

    mv, gate, promoted = register_and_promote(
        tracking_uri="http://localhost:5001",
        model_name="visent-sentiment",
        run_id="r-pb-new",
        artifact_uri="mlflow-artifacts:/1/r-pb-new/artifacts",
        candidate_f1=0.96,
        candidate_accuracy=0.96,
        artifact_filename="phobert_onnx.zip",
    )
    assert gate.passed is True
    assert promoted is True
    assert mv.source.endswith("phobert_onnx.zip")


# =====================================================================
# 5. KIỂM THỬ CẤU HÌNH HẠ TẦNG GPU & PIPELINE (MODULE 8)
# =====================================================================
def test_module8_gpu_infrastructure_configs() -> None:
    """Kiểm tra Dockerfile.gpu-agent, docker-compose.gpu.yml, requirements và Jenkinsfile.train."""
    gpu_df = (PROJECT_ROOT / "Dockerfile.gpu-agent").read_text(encoding="utf-8")
    assert "pytorch/pytorch:" in gpu_df
    assert "jenkins/inbound-agent:" in gpu_df
    assert "requirements.gpu.txt" in gpu_df

    gpu_compose = yaml.safe_load(
        (PROJECT_ROOT / "docker-compose.gpu.yml").read_text(encoding="utf-8")
    )
    gpu_svc = gpu_compose["services"]["jenkins-gpu-agent"]
    devices = gpu_svc["deploy"]["resources"]["reservations"]["devices"]
    assert devices[0]["driver"] == "nvidia"
    assert "gpu" in devices[0]["capabilities"]

    prod_reqs = (PROJECT_ROOT / "requirements.prod.txt").read_text(encoding="utf-8")
    assert "onnxruntime" in prod_reqs
    assert "torch" not in prod_reqs

    gpu_reqs = (PROJECT_ROOT / "requirements.gpu.txt").read_text(encoding="utf-8")
    assert "transformers" in gpu_reqs
    assert "onnxruntime" in gpu_reqs

    ct_file = (PROJECT_ROOT / "pipelines" / "Jenkinsfile.train").read_text(
        encoding="utf-8"
    )
    assert re.search(r"agent\s*\{\s*label\s*'gpu'\s*\}", ct_file)
    assert "MODEL_BACKEND" in ct_file
    assert "ml.src.models.train_phobert" in ct_file

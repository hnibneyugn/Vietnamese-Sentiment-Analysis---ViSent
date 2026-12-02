"""Bộ kiểm thử toàn diện cho Module 10: Feedback Loop ẩn danh, Drift Detection & Jenkins Retrain."""

import http.client
import json
import re
import types
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock

import pytest
import yaml
from fastapi import Request
from pydantic import ValidationError

from backend.api.feedback import (
    anonymize_text,
    append_jsonl,
    compute_feedback_stats,
    get_feedback_file,
    get_predictions_file,
    load_jsonl,
    merge_feedback_into_dataset,
    record_feedback,
    record_inference_sample,
)
from backend.api.feedback import main as feedback_main
from backend.api.main import get_feedback_stats, predict_sentiment, submit_feedback
from backend.api.observability import metrics_store
from backend.api.schemas import FeedbackRequest, PredictRequest
from ml.src.monitoring.drift import (
    _compute_label_distribution,
    compute_js_divergence,
    compute_oov_ratio,
    compute_psi,
    detect_drift,
    simulate_current_data,
    trigger_jenkins_retrain,
)
from ml.src.monitoring.drift import main as drift_main

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# =====================================================================
# 1. KIỂM THỬ ẨN DANH PII, FEEDBACK LOOP & GỘP DỮ LIỆU (feedback.py)
# =====================================================================
def test_anonymize_jsonl_and_merge_feedback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kiểm tra ẩn danh email/phone/URL, lưu JSONL, thống kê và gộp feedback không trùng lặp."""
    raw = "Gọi 0912345678 hoặc +84 987 654 321, gửi test@example.com xem https://visent.vn/sp"
    masked = anonymize_text(raw)
    assert "0912345678" not in masked
    assert "test@example.com" not in masked
    assert "https://visent.vn" not in masked
    assert "[PHONE]" in masked and "[EMAIL]" in masked and "[URL]" in masked

    fb_file = tmp_path / "fb" / "feedback.jsonl"
    pred_file = tmp_path / "fb" / "predictions.jsonl"
    monkeypatch.setenv("FEEDBACK_FILE", str(fb_file))
    monkeypatch.setenv("PREDICTIONS_FILE", str(pred_file))
    assert get_feedback_file() == fb_file
    assert get_predictions_file() == pred_file

    # Thống kê khi file chưa tồn tại
    empty_stats = compute_feedback_stats(tmp_path / "missing.jsonl")
    assert empty_stats["total_feedback"] == 0

    record_inference_sample("Hàng tốt liên hệ 0912345678", "positive", 0.91)
    assert len(load_jsonl(pred_file)) == 1

    rec1, saved1 = record_feedback("Sản phẩm tốt quá", "positive", 0.9, is_correct=True)
    rec2, saved2 = record_feedback(
        "Giao hàng siêu chậm lại hỏng nút gọi 0912345678",
        "positive",
        0.55,
        is_correct=False,
        corrected_label="negative",
    )
    assert saved1 and saved2
    assert rec1["effective_label"] == "positive"
    assert rec2["effective_label"] == "negative"
    assert "[PHONE]" in str(rec2["anonymized_text"])

    # Chèn thêm 1 dòng trống và 1 dòng JSON lỗi để kiểm tra load_jsonl chịu lỗi
    with fb_file.open("a", encoding="utf-8") as fh:
        fh.write("\n{bad-json-line\n")
        fh.write(
            json.dumps(
                {"anonymized_text": "Sản phẩm tốt quá", "effective_label": "positive"}
            )
            + "\n"
        )
        fh.write(
            json.dumps({"anonymized_text": "!!!", "effective_label": "unknown"}) + "\n"
        )

    stats = compute_feedback_stats(fb_file)
    assert stats["total_feedback"] == 4
    assert stats["correct_count"] == 1

    # Nhánh OSError khi path là thư mục
    bad_dir = tmp_path / "is_dir"
    bad_dir.mkdir()
    assert append_jsonl(bad_dir, {"a": 1}) is False

    # Gộp feedback vào tập gốc CSV
    base_csv = tmp_path / "base.csv"
    base_csv.write_text(
        "text,label\nSản phẩm tốt quá,positive\nHàng lỗi,negative\n,positive\n",
        encoding="utf-8",
    )
    out_csv = tmp_path / "merged.csv"
    base_cnt, added_cnt = merge_feedback_into_dataset(base_csv, fb_file, out_csv)
    assert base_cnt == 2
    assert added_cnt == 1  # Chỉ thêm mẫu không trùng và hợp lệ
    assert out_csv.exists()

    # Lỗi file gốc thiếu / sai cột
    with pytest.raises(FileNotFoundError, match=r"Không tìm thấy"):
        merge_feedback_into_dataset(tmp_path / "no.csv", fb_file, out_csv)
    bad_cols = tmp_path / "bad.csv"
    bad_cols.write_text("col1,col2\na,b\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"cột 'text' và 'label'"):
        merge_feedback_into_dataset(bad_cols, fb_file, out_csv)

    assert feedback_main(["--feedback", str(fb_file)]) == 0
    assert (
        feedback_main(
            [
                "--merge",
                "--base",
                str(base_csv),
                "--feedback",
                str(fb_file),
                "--out",
                str(out_csv),
            ]
        )
        == 0
    )
    assert feedback_main(["--merge", "--base", str(tmp_path / "no.csv")]) == 1


# =====================================================================
# 2. KIỂM THỬ ENDPOINT /feedback, /feedback/stats & SCHEMA
# =====================================================================
def test_api_feedback_endpoints_and_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kiểm tra FeedbackRequest validation, POST /feedback, GET /feedback/stats và lưu mẫu suy luận."""
    metrics_store.reset()
    fb_file = tmp_path / "api_fb.jsonl"
    pred_file = tmp_path / "api_pred.jsonl"
    monkeypatch.setenv("FEEDBACK_FILE", str(fb_file))
    monkeypatch.setenv("PREDICTIONS_FILE", str(pred_file))

    with pytest.raises(ValidationError, match=r"không được rỗng"):
        FeedbackRequest(
            text="!!!@@@",
            predicted_label="positive",
            confidence=0.8,
            is_correct=True,
        )

    with pytest.raises(ValidationError, match=r"chọn nhãn đúng"):
        FeedbackRequest(
            text="Hàng tệ quá",
            predicted_label="positive",
            confidence=0.6,
            is_correct=False,
        )

    fb_req_ok = FeedbackRequest(
        text="Sản phẩm ổn, gọi 0909123456",
        predicted_label="neutral",
        confidence=0.85,
        is_correct=True,
    )
    assert fb_req_ok.corrected_label == "neutral"

    res_fb = submit_feedback(fb_req_ok)
    assert res_fb.saved is True
    assert "[PHONE]" in res_fb.anonymized_text
    assert (
        'visent_feedback_total{is_correct="true"} 1'
        in metrics_store.render_prometheus()
    )

    stats_res = get_feedback_stats()
    assert stats_res.total_feedback == 1
    assert stats_res.feedback_accuracy == 1.0

    # Gọi predict_sentiment có PREDICTIONS_FILE -> lưu mẫu suy luận ẩn danh
    fake_model = MagicMock()
    fake_model.classes_ = ["negative", "neutral", "positive"]
    fake_model.predict_proba.return_value = [[0.05, 0.05, 0.9]]
    req = SimpleNamespace(
        app=SimpleNamespace(
            state=SimpleNamespace(model=fake_model, model_version="10")
        ),
        state=SimpleNamespace(),
    )
    predict_sentiment(
        PredictRequest(text="Đóng gói đẹp, gọi 0912345678"),
        cast(Request, req),
    )
    preds = load_jsonl(pred_file)
    assert len(preds) == 1
    assert "[PHONE]" in str(preds[0]["anonymized_text"])


# =====================================================================
# 3. KIỂM THỬ DRIFT DETECTION, MÔ PHỎNG & JENKINS RETRAIN TRIGGER
# =====================================================================
def test_drift_metrics_simulation_and_thresholds(tmp_path: Path) -> None:
    """Kiểm tra PSI, JSD, OOV, báo cáo HTML và Phá thử ngưỡng nhạy vs lỏng."""
    assert compute_psi([10.0, 10.0], [10.0, 10.0]) == 0.0
    assert compute_psi([10.0, 20.0, 30.0, 40.0], [10.0, 20.0, 30.0, 40.0]) < 0.01
    with pytest.raises(ValueError, match=r"không được rỗng"):
        compute_psi([], [1.0])

    assert compute_js_divergence({}, {}) == 0.0
    assert compute_js_divergence({"positive": 0.0}, {"positive": 1.0}) == 0.0
    assert (
        compute_js_divergence(
            {"positive": 1.0, "negative": 0.0}, {"positive": 0.0, "negative": 1.0}
        )
        == 1.0
    )

    assert compute_oov_ratio(["tốt đẹp"], ["!!!"]) == 0.0
    assert compute_oov_ratio(["tốt đẹp"], ["tốt livestream"]) == 0.5
    assert _compute_label_distribution([])["positive"] == 0.0

    with pytest.raises(ValueError, match=r"mode mô phỏng"):
        simulate_current_data("invalid", tmp_path / "x.jsonl")

    ref_csv = PROJECT_ROOT / "data" / "raw" / "reviews_sample.csv"
    normal_jsonl = tmp_path / "normal.jsonl"
    shifted_csv = tmp_path / "shifted.csv"
    simulate_current_data("normal", normal_jsonl, count=30)
    simulate_current_data("shifted", shifted_csv, count=40)

    fb_file = tmp_path / "fb.jsonl"
    record_feedback(
        "Sai rồi",
        "positive",
        0.5,
        is_correct=False,
        corrected_label="negative",
        feedback_file=fb_file,
    )

    html_normal = tmp_path / "reports" / "normal.html"
    json_normal = tmp_path / "reports" / "normal.json"
    rep_normal = detect_drift(
        reference_csv=ref_csv,
        current_source=normal_jsonl,
        threshold=0.25,
        html_out=html_normal,
        json_out=json_normal,
    )
    assert rep_normal.drift_detected is False
    assert html_normal.exists()

    # Dữ liệu shifted với ngưỡng chuẩn 0.25 -> phát hiện Drift!
    html_shifted = tmp_path / "reports" / "shifted.html"
    json_shifted = tmp_path / "reports" / "shifted.json"
    rep_shifted = detect_drift(
        reference_csv=ref_csv,
        current_source=shifted_csv,
        threshold=0.25,
        feedback_jsonl=fb_file,
        html_out=html_shifted,
        json_out=json_shifted,
    )
    assert rep_shifted.drift_detected is True
    assert rep_shifted.oov_ratio > 0.2
    assert "PHÁT HIỆN DRIFT" in html_shifted.read_text(encoding="utf-8")

    # Phá thử: ngưỡng quá nhạy (0.01) -> bình thường cũng báo Drift; quá lỏng (0.99) -> shifted vẫn bỏ lọt
    assert (
        detect_drift(
            ref_csv,
            normal_jsonl,
            threshold=0.01,
            html_out=html_normal,
            json_out=json_normal,
        ).drift_detected
        is True
    )
    assert (
        detect_drift(
            ref_csv,
            shifted_csv,
            threshold=0.99,
            html_out=html_shifted,
            json_out=json_shifted,
        ).drift_detected
        is False
    )

    # Kiểm tra lỗi tham số & file rỗng/thiếu
    with pytest.raises(ValueError, match=r"Ngưỡng Drift"):
        detect_drift(ref_csv, normal_jsonl, threshold=1.5)
    with pytest.raises(FileNotFoundError, match=r"Không tìm thấy dữ liệu tham chiếu"):
        detect_drift(tmp_path / "no_ref.csv", normal_jsonl)
    with pytest.raises(FileNotFoundError, match=r"Không tìm thấy dữ liệu hiện tại"):
        detect_drift(ref_csv, tmp_path / "no_cur.jsonl")
    empty_ref = tmp_path / "empty_ref.csv"
    empty_ref.write_text("text,label\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"tham chiếu rỗng"):
        detect_drift(empty_ref, normal_jsonl)
    empty_cur = tmp_path / "empty_cur.jsonl"
    empty_cur.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"không có mẫu hợp lệ"):
        detect_drift(ref_csv, empty_cur)


def test_evidently_hook_jenkins_trigger_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kiểm tra tích hợp Evidently tùy chọn, gọi Jenkins Remote API và CLI drift.py."""
    ref_csv = PROJECT_ROOT / "data" / "raw" / "reviews_sample.csv"
    cur_jsonl = tmp_path / "cur.jsonl"
    simulate_current_data("shifted", cur_jsonl, count=20)
    html_out = tmp_path / "evidently.html"
    json_out = tmp_path / "evidently.json"

    # Giả lập Evidently để kiểm tra nhánh use_evidently=True
    class _FakeReport:
        def __init__(self, metrics: list[object]) -> None:
            _ = metrics

        def run(self, reference_data: object, current_data: object) -> None:
            _ = (reference_data, current_data)

        def save_html(self, path: str) -> None:
            Path(path).write_text("<html>Evidently OK</html>", encoding="utf-8")

    real_import = __import__("importlib").import_module
    fake_modules: dict[str, object] = {
        "pandas": types.SimpleNamespace(DataFrame=lambda d: d),
        "evidently.report": types.SimpleNamespace(Report=_FakeReport),
        "evidently.metric_preset": types.SimpleNamespace(
            DataDriftPreset=lambda: "preset"
        ),
    }

    def fake_import(name: str, package: str | None = None) -> object:
        if name in fake_modules:
            return fake_modules[name]
        return real_import(name, package)

    import importlib

    monkeypatch.setattr(importlib, "import_module", fake_import)
    rep_ev = detect_drift(
        ref_csv,
        cur_jsonl,
        threshold=0.25,
        html_out=html_out,
        json_out=json_out,
        use_evidently=True,
    )
    assert rep_ev.evidently_used is True
    assert "Evidently OK" in html_out.read_text(encoding="utf-8")

    # Kiểm tra trigger_jenkins_retrain (dry_run, API Token, Crumb+CookieJar, fallback 400, và các mã lỗi)
    dry_res = trigger_jenkins_retrain(
        "http://localhost:8081", "visent-retrain", 0.55, "drift", dry_run=True
    )
    assert dry_res["dry_run"] is True

    # 1) API Token gửi POST trực tiếp không gọi crumbIssuer
    called_urls: list[str] = []

    class _DirectOpener:
        def open(self, req: urllib.request.Request, timeout: int = 15) -> MagicMock:
            called_urls.append(req.full_url)
            cm = MagicMock()
            cm.__enter__.return_value.status = 201
            cm.__enter__.return_value.headers = {
                "Location": "http://localhost:8081/queue/item/1"
            }
            return cm

    monkeypatch.setattr(
        urllib.request, "build_opener", lambda *args, **kwargs: _DirectOpener()
    )
    trig_res = trigger_jenkins_retrain(
        "http://localhost:8081",
        "visent-retrain",
        0.55,
        "drift",
        user="binh",
        api_token="tok",
    )
    assert trig_res["triggered"] is True
    assert not any("crumbIssuer" in u for u in called_urls)

    # 2) Job chưa từng chạy Build #1 -> buildWithParameters trả 400 -> fallback sang /build
    class _Fallback400Opener:
        def open(self, req: urllib.request.Request, timeout: int = 15) -> MagicMock:
            if "buildWithParameters" in req.full_url:
                raise urllib.error.HTTPError(
                    req.full_url, 400, "Bad Request", http.client.HTTPMessage(), None
                )
            cm = MagicMock()
            cm.__enter__.return_value.status = 201
            cm.__enter__.return_value.headers = {
                "Location": "http://localhost:8081/queue/item/2"
            }
            return cm

    monkeypatch.setattr(
        urllib.request, "build_opener", lambda *args, **kwargs: _Fallback400Opener()
    )
    fb_res = trigger_jenkins_retrain(
        "http://localhost:8081",
        "visent-retrain",
        0.55,
        "drift",
        user="binh",
        api_token="tok",
    )
    assert fb_res["triggered"] is True
    assert fb_res["fallback_unparameterized"] is True

    # 3) Basic auth gặp 403 (dùng mật khẩu) -> tự động lấy CSRF Crumb kèm CookieJar và retry thành công
    class _RetryCrumbOpener:
        def open(self, req: urllib.request.Request, timeout: int = 15) -> MagicMock:
            cm = MagicMock()
            if "crumbIssuer" in req.full_url:
                cm.__enter__.return_value.read.return_value = (
                    b'{"crumbRequestField": "Jenkins-Crumb", "crumb": "abc"}'
                )
                return cm
            if (
                req.headers.get("Jenkins-crumb") != "abc"
                and req.headers.get("Jenkins-Crumb") != "abc"
            ):
                raise urllib.error.HTTPError(
                    req.full_url, 403, "Forbidden", http.client.HTTPMessage(), None
                )
            cm.__enter__.return_value.status = 201
            cm.__enter__.return_value.headers = {
                "Location": "http://localhost:8081/queue/item/3"
            }
            return cm

    monkeypatch.setattr(
        urllib.request, "build_opener", lambda *args, **kwargs: _RetryCrumbOpener()
    )
    crumb_retry_res = trigger_jenkins_retrain(
        "http://localhost:8081",
        "visent-retrain",
        0.55,
        "drift",
        user="binh",
        api_token="password_not_token",
    )
    assert crumb_retry_res["triggered"] is True

    # 4) Không có user/token -> lấy crumb (kể cả rỗng hoặc lỗi lấy crumb) rồi vẫn POST thành công
    class _AnonEmptyCrumbOpener:
        def open(self, req: urllib.request.Request, timeout: int = 15) -> MagicMock:
            if "crumbIssuer" in req.full_url:
                cm = MagicMock()
                cm.__enter__.return_value.read.return_value = b"{}"
                return cm
            cm = MagicMock()
            cm.__enter__.return_value.status = 201
            cm.__enter__.return_value.headers = {
                "Location": "http://localhost:8081/queue/item/4"
            }
            return cm

    monkeypatch.setattr(
        urllib.request, "build_opener", lambda *args, **kwargs: _AnonEmptyCrumbOpener()
    )
    anon_res = trigger_jenkins_retrain(
        "http://localhost:8081", "visent-retrain", 0.5, "drift"
    )
    assert anon_res["triggered"] is True

    class _AnonFailCrumbOpener:
        def open(self, req: urllib.request.Request, timeout: int = 15) -> MagicMock:
            if "crumbIssuer" in req.full_url:
                raise urllib.error.URLError("No crumb")
            cm = MagicMock()
            cm.__enter__.return_value.status = 201
            cm.__enter__.return_value.headers = {
                "Location": "http://localhost:8081/queue/item/5"
            }
            return cm

    monkeypatch.setattr(
        urllib.request, "build_opener", lambda *args, **kwargs: _AnonFailCrumbOpener()
    )
    anon_fail_crumb_res = trigger_jenkins_retrain(
        "http://localhost:8081", "visent-retrain", 0.5, "drift"
    )
    assert anon_fail_crumb_res["triggered"] is True

    # CLI drift_main với shifted + --trigger-jenkins --dry-run (exit code 2) và normal (exit code 0)
    assert (
        drift_main(
            [
                "--simulate-drift",
                "shifted",
                "--current",
                str(cur_jsonl),
                "--html-out",
                str(html_out),
                "--json-out",
                str(json_out),
                "--trigger-jenkins",
                "--dry-run",
            ]
        )
        == 2
    )
    assert (
        drift_main(
            [
                "--simulate-drift",
                "normal",
                "--current",
                str(tmp_path / "norm.jsonl"),
                "--html-out",
                str(html_out),
                "--json-out",
                str(json_out),
            ]
        )
        == 0
    )

    # 5) Các nhánh lỗi HTTP 401 / 403 / 404 / 500 và URLError kèm gợi ý tiếng Việt
    for code, expected_regex in [
        (401, r"--jenkins-user"),
        (403, r"CSRF|API Token"),
        (404, r"Pipeline job"),
        (500, r"Không thể kích hoạt job Jenkins"),
    ]:

        class _HttpErrOpener:
            err_code = code

            def open(self, req: urllib.request.Request, timeout: int = 15) -> MagicMock:
                if "crumbIssuer" in req.full_url:
                    cm = MagicMock()
                    cm.__enter__.return_value.read.return_value = (
                        b'{"crumbRequestField": "Jenkins-Crumb", "crumb": "abc"}'
                    )
                    return cm
                raise urllib.error.HTTPError(
                    req.full_url,
                    self.err_code,
                    "Error",
                    http.client.HTTPMessage(),
                    None,
                )

        monkeypatch.setattr(
            urllib.request, "build_opener", lambda *args, **kwargs: _HttpErrOpener()
        )
        with pytest.raises(RuntimeError, match=expected_regex):
            trigger_jenkins_retrain(
                "http://localhost:8081",
                "visent-retrain",
                0.5,
                "drift",
                user="binh",
                api_token="tok",
            )

    class _UrlErrOpener:
        def open(self, req: urllib.request.Request, timeout: int = 15) -> MagicMock:
            raise urllib.error.URLError("Jenkins down")

    monkeypatch.setattr(
        urllib.request, "build_opener", lambda *args, **kwargs: _UrlErrOpener()
    )
    with pytest.raises(RuntimeError, match=r"Không thể kích hoạt job Jenkins"):
        trigger_jenkins_retrain("http://localhost:8081", "visent-retrain", 0.5, "drift")


# =====================================================================
# 4. KIỂM THỬ CẤU HÌNH FRONTEND, RETRAIN PIPELINE & COMPOSE (MODULE 10)
# =====================================================================
def test_module10_frontend_and_retrain_configs() -> None:
    """Kiểm tra frontend React không dùng any, có nút Đúng/Sai và Jenkinsfile.retrain hợp lệ."""
    app_tsx = (PROJECT_ROOT / "frontend" / "src" / "App.tsx").read_text(
        encoding="utf-8"
    )
    assert "/api/feedback" in app_tsx
    assert "Đúng" in app_tsx and "Sai" in app_tsx
    assert not re.search(r":\s*any\b|\bas\s+any\b|@ts-ignore", app_tsx)

    retrain_jf = (PROJECT_ROOT / "pipelines" / "Jenkinsfile.retrain").read_text(
        encoding="utf-8"
    )
    assert re.search(r"stage\('Merge Feedback Data'\)", retrain_jf)
    assert re.search(r"stage\('Quality Gate & Promote'\)", retrain_jf)
    assert "scripts.promote_model" in retrain_jf

    app_compose = yaml.safe_load(
        (PROJECT_ROOT / "docker-compose.app.yml").read_text(encoding="utf-8")
    )
    api_envs = app_compose["services"]["api"]["environment"]
    assert any("FEEDBACK_FILE" in str(e) for e in api_envs)
    assert any("PREDICTIONS_FILE" in str(e) for e in api_envs)

    gpu_compose = yaml.safe_load(
        (PROJECT_ROOT / "docker-compose.gpu.yml").read_text(encoding="utf-8")
    )
    assert "visent_logs" in gpu_compose["volumes"]

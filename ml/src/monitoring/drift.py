"""Job phát hiện Data/Prediction/Concept Drift, xuất báo cáo HTML (Evidently) & kích hoạt Jenkins Retrain (Module 10)."""

import argparse
import base64
import csv
import html
import http.cookiejar
import importlib
import json
import math
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from backend.api.feedback import compute_feedback_stats, load_jsonl
from ml.src.models.train import DEFAULT_DATA_PATH, SORTED_LABELS
from ml.src.preprocess import preprocess_text

DEFAULT_HTML_REPORT = Path("reports/drift_report.html")
DEFAULT_JSON_REPORT = Path("reports/drift_report.json")


@dataclass(frozen=True)
class DriftReport:
    """Kết quả phân tích Data Drift, Prediction Drift và Concept Drift."""

    reference_count: int
    current_count: int
    length_psi: float
    oov_ratio: float
    label_jsd: float
    feedback_error_rate: float
    drift_score: float
    threshold: float
    drift_detected: bool
    reference_label_dist: dict[str, float]
    current_label_dist: dict[str, float]
    html_report_path: str
    evidently_used: bool
    recommendation: str


def compute_psi(
    reference_values: list[float],
    current_values: list[float],
    num_bins: int = 5,
) -> float:
    """Tính chỉ số ổn định quần thể PSI (Population Stability Index) giữa hai phân bố số."""
    if not reference_values or not current_values:
        raise ValueError("Danh sách giá trị tham chiếu và hiện tại không được rỗng.")

    min_val = min(min(reference_values), min(current_values))
    max_val = max(max(reference_values), max(current_values))
    if math.isclose(min_val, max_val):
        return 0.0

    step = (max_val - min_val) / max(1, num_bins)
    ref_counts = [0] * num_bins
    cur_counts = [0] * num_bins

    for val in reference_values:
        idx = min(num_bins - 1, int((val - min_val) / step))
        ref_counts[idx] += 1
    for val in current_values:
        idx = min(num_bins - 1, int((val - min_val) / step))
        cur_counts[idx] += 1

    ref_total = float(len(reference_values) + num_bins)
    cur_total = float(len(current_values) + num_bins)
    psi = 0.0
    for r_cnt, c_cnt in zip(ref_counts, cur_counts, strict=True):
        p_ref = (r_cnt + 1.0) / ref_total
        p_cur = (c_cnt + 1.0) / cur_total
        psi += (p_cur - p_ref) * math.log(p_cur / p_ref)

    return round(max(0.0, psi), 4)


def compute_js_divergence(
    ref_dist: dict[str, float],
    cur_dist: dict[str, float],
) -> float:
    """Tính khoảng cách Jensen-Shannon (trong đoạn [0.0, 1.0]) giữa hai phân bố nhãn."""
    keys = sorted(set(ref_dist.keys()) | set(cur_dist.keys()))
    if not keys:
        return 0.0

    ref_sum = sum(max(0.0, ref_dist.get(k, 0.0)) for k in keys)
    cur_sum = sum(max(0.0, cur_dist.get(k, 0.0)) for k in keys)
    if ref_sum <= 0.0 or cur_sum <= 0.0:
        return 0.0

    jsd = 0.0
    for k in keys:
        p = max(0.0, ref_dist.get(k, 0.0)) / ref_sum
        q = max(0.0, cur_dist.get(k, 0.0)) / cur_sum
        m = 0.5 * (p + q)
        if p > 0.0:
            jsd += 0.5 * p * math.log2(p / m)
        if q > 0.0:
            jsd += 0.5 * q * math.log2(q / m)

    return round(min(1.0, max(0.0, jsd)), 4)


def compute_oov_ratio(
    reference_texts: list[str],
    current_texts: list[str],
) -> float:
    """Tính tỉ lệ từ vựng mới ngoài từ điển tập huấn luyện (Out-Of-Vocabulary ratio)."""
    ref_vocab: set[str] = set()
    for doc in reference_texts:
        ref_vocab.update(preprocess_text(doc).split())

    total_tokens = 0
    oov_tokens = 0
    for doc in current_texts:
        for tok in preprocess_text(doc).split():
            total_tokens += 1
            if tok not in ref_vocab:
                oov_tokens += 1

    if total_tokens == 0:
        return 0.0
    return round(oov_tokens / total_tokens, 4)


def _compute_label_distribution(labels: list[str]) -> dict[str, float]:
    """Chuẩn hóa tỉ lệ xuất hiện của từng nhãn cảm xúc."""
    total = len(labels)
    if total == 0:
        return {lbl: 0.0 for lbl in SORTED_LABELS}
    counts: dict[str, int] = {lbl: 0 for lbl in SORTED_LABELS}
    for lbl in labels:
        norm = lbl.strip().lower()
        counts[norm] = counts.get(norm, 0) + 1
    return {k: round(v / total, 4) for k, v in counts.items()}


def _load_reference_samples(csv_path: Path) -> tuple[list[str], list[str]]:
    """Đọc danh sách văn bản và nhãn chuẩn từ file CSV tham chiếu."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Không tìm thấy dữ liệu tham chiếu tại: {csv_path}")

    texts: list[str] = []
    labels: list[str] = []
    with csv_path.open(mode="r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            txt = str(row.get("text") or "").strip()
            lbl = str(row.get("label") or "").strip().lower()
            if txt and lbl:
                texts.append(txt)
                labels.append(lbl)

    if not texts:
        raise ValueError(f"Tập dữ liệu tham chiếu rỗng: {csv_path}")
    return texts, labels


def _load_current_samples(current_path: Path) -> tuple[list[str], list[str]]:
    """Đọc dữ liệu thực tế hiện tại từ file JSONL (predictions.jsonl) hoặc file CSV."""
    if not current_path.exists():
        raise FileNotFoundError(f"Không tìm thấy dữ liệu hiện tại tại: {current_path}")

    texts: list[str] = []
    labels: list[str] = []
    if current_path.suffix.lower() == ".jsonl":
        for item in load_jsonl(current_path):
            txt = str(item.get("anonymized_text") or item.get("text") or "").strip()
            lbl = (
                str(item.get("predicted_label") or item.get("label") or "")
                .strip()
                .lower()
            )
            if txt and lbl:
                texts.append(txt)
                labels.append(lbl)
    else:
        with current_path.open(mode="r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                txt = str(row.get("text") or "").strip()
                lbl = (
                    str(row.get("label") or row.get("predicted_label") or "")
                    .strip()
                    .lower()
                )
                if txt and lbl:
                    texts.append(txt)
                    labels.append(lbl)

    if not texts:
        raise ValueError(f"Tập dữ liệu hiện tại không có mẫu hợp lệ: {current_path}")
    return texts, labels


def _try_run_evidently_report(
    ref_texts: list[str],
    ref_labels: list[str],
    cur_texts: list[str],
    cur_labels: list[str],
    html_out: Path,
) -> bool:
    """Thử chạy thư viện Evidently (nếu đã cài đặt trong môi trường) để xuất báo cáo HTML."""
    try:
        pd_mod = importlib.import_module("pandas")
        ev_report = importlib.import_module("evidently.report")
        ev_preset = importlib.import_module("evidently.metric_preset")
    except ModuleNotFoundError:
        return False

    df_ctor = pd_mod.DataFrame
    ref_df = df_ctor(
        {
            "text_len": [len(t) for t in ref_texts],
            "word_count": [len(t.split()) for t in ref_texts],
            "label": ref_labels,
        }
    )
    cur_df = df_ctor(
        {
            "text_len": [len(t) for t in cur_texts],
            "word_count": [len(t.split()) for t in cur_texts],
            "label": cur_labels,
        }
    )
    report_obj = ev_report.Report(metrics=[ev_preset.DataDriftPreset()])
    report_obj.run(reference_data=ref_df, current_data=cur_df)
    html_out.parent.mkdir(parents=True, exist_ok=True)
    report_obj.save_html(str(html_out))
    return True


def render_drift_html_report(report: DriftReport, html_out: Path) -> Path:
    """Tạo báo cáo HTML trực quan về Data/Prediction/Concept Drift bằng chuẩn HTML5 thuần."""
    badge_color = "#dc2626" if report.drift_detected else "#16a34a"
    badge_text = (
        "PHÁT HIỆN DRIFT — CẦN RETRAIN"
        if report.drift_detected
        else "ỔN ĐỊNH — CHƯA CẦN RETRAIN"
    )

    label_rows = []
    for lbl in sorted(
        set(report.reference_label_dist.keys()) | set(report.current_label_dist.keys())
    ):
        ref_pct = round(report.reference_label_dist.get(lbl, 0.0) * 100, 1)
        cur_pct = round(report.current_label_dist.get(lbl, 0.0) * 100, 1)
        label_rows.append(
            f"<tr><td><strong>{html.escape(lbl)}</strong></td>"
            f"<td>{ref_pct}%</td><td>{cur_pct}%</td>"
            f"<td>{round(cur_pct - ref_pct, 1):+.1f}%</td></tr>"
        )

    doc_html = f"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <title>ViSent MLOps — Báo cáo Drift</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; max-width: 900px; margin: 32px auto; padding: 0 16px; color: #0f172a; background: #f8fafc; }}
    .card {{ background: #fff; border-radius: 12px; padding: 20px; box-shadow: 0 2px 8px rgba(0,0,0,0.06); margin-bottom: 16px; }}
    .badge {{ display: inline-block; padding: 6px 14px; border-radius: 999px; color: #fff; background: {badge_color}; font-weight: 700; font-size: 14px; }}
    .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-top: 16px; }}
    .kpi {{ background: #f1f5f9; padding: 14px; border-radius: 8px; }}
    .kpi .val {{ font-size: 22px; font-weight: 700; margin-top: 4px; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 12px; }}
    th, td {{ border-bottom: 1px solid #e2e8f0; padding: 10px; text-align: left; }}
    th {{ background: #f8fafc; }}
  </style>
</head>
<body>
  <div class="card">
    <h1>ViSent MLOps — Báo cáo Kiểm định Drift</h1>
    <p>Thời gian tạo: {datetime.now(UTC).isoformat()} | Mẫu tham chiếu: <strong>{report.reference_count}</strong> | Mẫu hiện tại: <strong>{report.current_count}</strong></p>
    <span class="badge">{badge_text}</span>
    <p style="margin-top: 12px;"><strong>Điểm Drift tổng hợp:</strong> {report.drift_score:.4f} (Ngưỡng kích hoạt: {report.threshold:.4f})</p>
    <p><strong>Khuyến nghị:</strong> {html.escape(report.recommendation)}</p>
    <div class="grid">
      <div class="kpi"><div>Data Drift (Length PSI)</div><div class="val">{report.length_psi:.4f}</div></div>
      <div class="kpi"><div>Data Drift (OOV Ratio)</div><div class="val">{report.oov_ratio:.4f}</div></div>
      <div class="kpi"><div>Prediction Drift (JSD)</div><div class="val">{report.label_jsd:.4f}</div></div>
      <div class="kpi"><div>Concept Drift (FB Err)</div><div class="val">{report.feedback_error_rate:.4f}</div></div>
    </div>
  </div>
  <div class="card">
    <h2>So sánh phân bố nhãn dự đoán (Reference vs Current)</h2>
    <table>
      <thead><tr><th>Nhãn</th><th>Tập gốc (Reference)</th><th>Thực tế (Current)</th><th>Chênh lệch</th></tr></thead>
      <tbody>{"".join(label_rows)}</tbody>
    </table>
  </div>
</body>
</html>
"""
    html_out.parent.mkdir(parents=True, exist_ok=True)
    html_out.write_text(doc_html, encoding="utf-8")
    return html_out


def detect_drift(
    reference_csv: Path = DEFAULT_DATA_PATH,
    current_source: Path = Path("data/feedback/predictions.jsonl"),
    threshold: float = 0.25,
    feedback_jsonl: Path | None = None,
    html_out: Path = DEFAULT_HTML_REPORT,
    json_out: Path = DEFAULT_JSON_REPORT,
    use_evidently: bool = False,
) -> DriftReport:
    """So sánh phân bố dữ liệu hiện tại với tập huấn luyện, xuất HTML/JSON và kết luận có cần Retrain hay không."""
    if not (0.0 < threshold <= 1.0):
        raise ValueError(
            f"Ngưỡng Drift (threshold) phải nằm trong (0.0, 1.0]: {threshold}"
        )

    ref_texts, ref_labels = _load_reference_samples(reference_csv)
    cur_texts, cur_labels = _load_current_samples(current_source)

    ref_lengths = [float(len(t)) for t in ref_texts]
    cur_lengths = [float(len(t)) for t in cur_texts]
    length_psi = compute_psi(ref_lengths, cur_lengths)
    oov_ratio = compute_oov_ratio(ref_texts, cur_texts)

    ref_dist = _compute_label_distribution(ref_labels)
    cur_dist = _compute_label_distribution(cur_labels)
    label_jsd = compute_js_divergence(ref_dist, cur_dist)

    fb_error_rate = 0.0
    if feedback_jsonl is not None and feedback_jsonl.exists():
        fb_stats = compute_feedback_stats(feedback_jsonl)
        fb_error_rate = float(fb_stats["feedback_error_rate"])

    drift_score = round(
        min(
            1.0,
            0.35 * min(length_psi, 1.0)
            + 0.25 * oov_ratio
            + 0.30 * label_jsd
            + 0.10 * fb_error_rate,
        ),
        4,
    )
    drift_detected = drift_score >= threshold
    recommendation = (
        "Phân bố dữ liệu hoặc nhãn dự đoán đã lệch vượt ngưỡng. Nên kích hoạt Jenkinsfile.retrain và kiểm tra qua Quality Gate."
        if drift_detected
        else "Dữ liệu thực tế vẫn bám sát phân bố tập huấn luyện. Tiếp tục theo dõi định kỳ."
    )

    evidently_used = False
    if use_evidently:
        evidently_used = _try_run_evidently_report(
            ref_texts, ref_labels, cur_texts, cur_labels, html_out
        )

    report = DriftReport(
        reference_count=len(ref_texts),
        current_count=len(cur_texts),
        length_psi=length_psi,
        oov_ratio=oov_ratio,
        label_jsd=label_jsd,
        feedback_error_rate=fb_error_rate,
        drift_score=drift_score,
        threshold=threshold,
        drift_detected=drift_detected,
        reference_label_dist=ref_dist,
        current_label_dist=cur_dist,
        html_report_path=str(html_out),
        evidently_used=evidently_used,
        recommendation=recommendation,
    )

    if not evidently_used:
        render_drift_html_report(report, html_out)

    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(
        json.dumps(
            {
                "reference_count": report.reference_count,
                "current_count": report.current_count,
                "length_psi": report.length_psi,
                "oov_ratio": report.oov_ratio,
                "label_jsd": report.label_jsd,
                "feedback_error_rate": report.feedback_error_rate,
                "drift_score": report.drift_score,
                "threshold": report.threshold,
                "drift_detected": report.drift_detected,
                "reference_label_dist": report.reference_label_dist,
                "current_label_dist": report.current_label_dist,
                "html_report_path": report.html_report_path,
                "evidently_used": report.evidently_used,
                "recommendation": report.recommendation,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return report


def simulate_current_data(
    mode: str,
    out_path: Path,
    count: int = 60,
) -> Path:
    """Tạo dữ liệu giả lập bình thường (normal) hoặc bị lệch phân bố nặng (shifted) để kiểm thử Drift."""
    norm_mode = mode.strip().lower()
    if norm_mode not in {"normal", "shifted"}:
        raise ValueError("mode mô phỏng chỉ chấp nhận 'normal' hoặc 'shifted'.")

    normal_pool = [
        ("Sản phẩm đóng gói cẩn thận, giao hàng siêu nhanh, rất hài lòng!", "positive"),
        ("Chất lượng tuyệt vời so với tầm giá, sẽ tiếp tục ủng hộ shop.", "positive"),
        ("Sản phẩm xịn, dùng rất thích và bền, giao hàng nhanh chóng.", "positive"),
        (
            "Mua lần thứ 3 rồi vẫn rất ưng ý, đóng gói kỹ càng và giao hàng rất nhanh chóng.",
            "positive",
        ),
        ("Hàng lỗi không dùng được, chất lượng quá kém và thất vọng.", "negative"),
        ("Máy mới mua đã bị đơ và nóng ran, phí tiền thực sự.", "negative"),
        (
            "Đóng gói sơ sài làm móp méo hết hộp, trải nghiệm mua hàng tệ hại.",
            "negative",
        ),
        (
            "Chất lượng quá kém, mới dùng hai ngày đã hỏng, khuyên mọi người đừng mua.",
            "negative",
        ),
        ("Sản phẩm dùng tạm ổn, phù hợp với mức giá bình dân.", "neutral"),
        ("Thiết kế bình thường, tính năng cơ bản đủ dùng hàng ngày.", "neutral"),
        ("Giá rẻ nên chất lượng cũng tương xứng, không đòi hỏi thêm được.", "neutral"),
        ("Chất lượng ở mức trung bình, dùng chống cháy thì được.", "neutral"),
    ]
    shifted_pool = [
        (
            "Shop livestream flashsale 11/11 ship hỏa tốc bị delay xuyên tuần do đơn vị vận chuyển quá tải, hộp carton rách bươm bết bát không chấp nhận nổi!",
            "negative",
        ),
        (
            "Hàng order pre-order đợt mega sale bị boom mất phụ kiện kèm theo, nhắn CSKH phản hồi chatbot tự động cực kỳ bực bội và thất vọng!",
            "negative",
        ),
        (
            "Voucher freeship không áp dụng được mà đóng gói sơ sài làm trầy xước toàn bộ vỏ ngoài, trải nghiệm quá tệ hại so với quảng cáo livestream!",
            "negative",
        ),
        (
            "Giao nhầm phiên bản nội địa không có tiếng Việt, pin tụt nhanh như tụt huyết áp, hoàn tiền ngay lập tức!",
            "negative",
        ),
        ("Sản phẩm dùng tạm ổn trong tầm giá sale.", "neutral"),
    ]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    samples: list[tuple[str, str]] = []
    for idx in range(count):
        if norm_mode == "normal":
            samples.append(normal_pool[idx % len(normal_pool)])
        else:
            # 90% mẫu bị dịch chuyển sang phàn nàn dài + từ vựng mới (livestream, flashsale, voucher...)
            samples.append(shifted_pool[idx % len(shifted_pool)])

    if out_path.suffix.lower() == ".jsonl":
        with out_path.open(mode="w", encoding="utf-8") as fh:
            for text_val, label_val in samples:
                fh.write(
                    json.dumps(
                        {
                            "anonymized_text": text_val,
                            "char_len": len(text_val),
                            "predicted_label": label_val,
                            "confidence": 0.85,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    else:
        with out_path.open(mode="w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["text", "label"])
            for text_val, label_val in samples:
                writer.writerow([text_val, label_val])

    return out_path


def _post_jenkins_url(
    opener: urllib.request.OpenerDirector,
    url: str,
    headers: dict[str, str],
) -> dict[str, object]:
    """Gửi yêu cầu HTTP POST kích hoạt job Jenkins qua opener dùng chung CookieJar."""
    post_req = urllib.request.Request(
        url=url,
        data=b"",
        headers=headers,
        method="POST",
    )
    with opener.open(post_req, timeout=15) as resp:
        return {
            "triggered": True,
            "status_code": resp.status,
            "url": url,
            "queue_location": resp.headers.get("Location", ""),
        }


def _fetch_jenkins_crumb(
    opener: urllib.request.OpenerDirector,
    base_url: str,
    headers: dict[str, str],
) -> dict[str, str]:
    """Lấy CSRF Crumb của Jenkins kèm cookie JSESSIONID trên cùng một opener."""
    updated = dict(headers)
    try:
        crumb_req = urllib.request.Request(
            url=f"{base_url}/crumbIssuer/api/json",
            headers=headers,
            method="GET",
        )
        with opener.open(crumb_req, timeout=10) as resp:
            crumb_data = cast(
                dict[str, object], json.loads(resp.read().decode("utf-8"))
            )
            field = str(crumb_data.get("crumbRequestField", ""))
            crumb = str(crumb_data.get("crumb", ""))
            if field and crumb:
                updated[field] = crumb
    except (urllib.error.HTTPError, urllib.error.URLError, json.JSONDecodeError):
        pass
    return updated


def _format_jenkins_error_hint(
    exc: urllib.error.HTTPError | urllib.error.URLError,
    job_name: str,
) -> str:
    """Trả về gợi ý xử lý chi tiết cho các mã lỗi HTTP phổ biến của Jenkins."""
    if isinstance(exc, urllib.error.HTTPError):
        hints = {
            401: " (Gợi ý: sai --jenkins-user hoặc --jenkins-token; kiểm tra lại API Token của tài khoản Jenkins).",
            403: " (Gợi ý: tài khoản thiếu quyền build hoặc bị chặn CSRF; hãy dùng Jenkins API Token thay vì mật khẩu).",
            404: f" (Gợi ý: chưa tạo Pipeline job '{job_name}' trên Jenkins hoặc sai tên --jenkins-job).",
        }
        return hints.get(exc.code, "")
    return ""


def trigger_jenkins_retrain(
    jenkins_url: str,
    job_name: str,
    drift_score: float,
    reason: str,
    user: str | None = None,
    api_token: str | None = None,
    model_backend: str = "phobert",
    dry_run: bool = False,
) -> dict[str, object]:
    """Gọi Jenkins Remote API (tự động xử lý API Token, CSRF Crumb kèm CookieJar và fallback Build #1)."""
    base_url = jenkins_url.strip().rstrip("/")
    quoted_job = urllib.parse.quote(job_name)
    query = urllib.parse.urlencode(
        {
            "DRIFT_SCORE": f"{drift_score:.4f}",
            "TRIGGER_REASON": reason,
            "MODEL_BACKEND": model_backend,
        }
    )
    trigger_url = f"{base_url}/job/{quoted_job}/buildWithParameters?{query}"
    fallback_url = f"{base_url}/job/{quoted_job}/build"

    if dry_run:
        return {"triggered": False, "dry_run": True, "url": trigger_url}

    headers: dict[str, str] = {"Accept": "application/json"}
    has_basic_auth = bool(user and api_token)
    if user and api_token:
        raw_creds = f"{user}:{api_token}".encode()
        headers["Authorization"] = (
            f"Basic {base64.b64encode(raw_creds).decode('ascii')}"
        )

    cookie_jar = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cookie_jar))

    def _send_with_fallback(req_headers: dict[str, str]) -> dict[str, object]:
        try:
            return _post_jenkins_url(opener, trigger_url, req_headers)
        except urllib.error.HTTPError as err:
            # Build #1 của job mới tạo chưa đăng ký parameters nên Jenkins trả 400 cho buildWithParameters
            if err.code == 400:
                res = _post_jenkins_url(opener, fallback_url, req_headers)
                res["fallback_unparameterized"] = True
                return res
            raise

    try:
        if has_basic_auth:
            # Dùng API Token không cần Crumb; gửi Crumb không khớp cookie trên Jenkins 2.x sẽ gây 403
            try:
                return _send_with_fallback(headers)
            except urllib.error.HTTPError as auth_err:
                if auth_err.code != 403:
                    raise
                crumb_headers = _fetch_jenkins_crumb(opener, base_url, headers)
                return _send_with_fallback(crumb_headers)

        crumb_headers = _fetch_jenkins_crumb(opener, base_url, headers)
        return _send_with_fallback(crumb_headers)
    except (urllib.error.HTTPError, urllib.error.URLError) as exc:
        hint = _format_jenkins_error_hint(exc, job_name)
        raise RuntimeError(
            f"Không thể kích hoạt job Jenkins '{job_name}' tại {base_url}: {exc}{hint}"
        ) from exc


def main(argv: list[str] | None = None) -> int:
    """Điểm khởi chạy CLI phát hiện Drift, xuất báo cáo HTML và kích hoạt Jenkins Retrain."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Kiểm tra Data/Prediction/Concept Drift và tự động gọi Jenkins Retrain."
    )
    parser.add_argument(
        "--reference", type=Path, default=DEFAULT_DATA_PATH, help="File CSV gốc."
    )
    parser.add_argument(
        "--current",
        type=Path,
        default=Path("data/feedback/predictions.jsonl"),
        help="File dữ liệu hiện tại (.jsonl hoặc .csv).",
    )
    parser.add_argument(
        "--feedback",
        type=Path,
        default=None,
        help="File feedback.jsonl để tính Concept Drift.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.25,
        help="Ngưỡng điểm Drift tổng hợp để quyết định Retrain (mặc định: 0.25).",
    )
    parser.add_argument(
        "--html-out",
        type=Path,
        default=DEFAULT_HTML_REPORT,
        help="Đường dẫn xuất báo cáo HTML.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=DEFAULT_JSON_REPORT,
        help="Đường dẫn xuất báo cáo JSON.",
    )
    parser.add_argument(
        "--use-evidently",
        action="store_true",
        help="Thử dùng thư viện Evidently nếu đã cài trong môi trường.",
    )
    parser.add_argument(
        "--simulate-drift",
        choices=["normal", "shifted"],
        default=None,
        help="Sinh dữ liệu giả lập bình thường (normal) hoặc bị lệch phân bố (shifted).",
    )
    parser.add_argument(
        "--trigger-jenkins",
        action="store_true",
        help="Gọi Jenkins API kích hoạt Jenkinsfile.retrain nếu phát hiện Drift.",
    )
    parser.add_argument(
        "--jenkins-url",
        type=str,
        default=os.getenv("JENKINS_URL", "http://localhost:8081"),
        help="Địa chỉ máy chủ Jenkins.",
    )
    parser.add_argument(
        "--jenkins-job",
        type=str,
        default="visent-retrain",
        help="Tên Jenkins Pipeline Job Retrain.",
    )
    parser.add_argument(
        "--jenkins-user",
        type=str,
        default=os.getenv("JENKINS_USER"),
        help="Tên đăng nhập Jenkins.",
    )
    parser.add_argument(
        "--jenkins-token",
        type=str,
        default=os.getenv("JENKINS_API_TOKEN"),
        help="API Token của Jenkins.",
    )
    parser.add_argument(
        "--model-backend",
        type=str,
        default="phobert",
        help="Backend mô hình khi retrain (phobert hoặc baseline).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Chỉ in lệnh kích hoạt Jenkins thay vì gửi POST thật.",
    )
    args = parser.parse_args(argv if argv is not None else [])

    current_path = args.current
    if args.simulate_drift is not None:
        simulate_current_data(args.simulate_drift, current_path)

    report = detect_drift(
        reference_csv=args.reference,
        current_source=current_path,
        threshold=args.threshold,
        feedback_jsonl=args.feedback,
        html_out=args.html_out,
        json_out=args.json_out,
        use_evidently=args.use_evidently,
    )

    print("=" * 68)
    print("  VISENT MLOPS — BÁO CÁO PHÁT HIỆN DRIFT (MODULE 10)")
    print("=" * 68)
    print(
        f"  Mẫu tham chiếu / Hiện tại : {report.reference_count} / {report.current_count}"
    )
    print(f"  Data Drift (Length PSI)   : {report.length_psi:.4f}")
    print(f"  Data Drift (OOV Ratio)    : {report.oov_ratio:.4f}")
    print(f"  Prediction Drift (JSD)    : {report.label_jsd:.4f}")
    print(f"  Concept Drift (FB Error)  : {report.feedback_error_rate:.4f}")
    print(
        f"  Điểm tổng hợp / Ngưỡng    : {report.drift_score:.4f} / {report.threshold:.4f}"
    )
    print(f"  Báo cáo HTML              : {report.html_report_path}")
    print(
        f"  Kết luận                  : {'PHÁT HIỆN DRIFT!' if report.drift_detected else 'ỔN ĐỊNH'}"
    )
    print("=" * 68)

    if report.drift_detected and args.trigger_jenkins:
        res = trigger_jenkins_retrain(
            jenkins_url=args.jenkins_url,
            job_name=args.jenkins_job,
            drift_score=report.drift_score,
            reason=f"drift_score={report.drift_score:.4f}>={report.threshold:.4f}",
            user=args.jenkins_user,
            api_token=args.jenkins_token,
            model_backend=args.model_backend,
            dry_run=args.dry_run,
        )
        print(f"[Jenkins Retrain Trigger] {res}")

    return 2 if report.drift_detected else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

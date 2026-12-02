import { type FormEvent, useState } from "react";

/** Nhãn cảm xúc trả về từ API */
export type SentimentLabel = "positive" | "negative" | "neutral";

/** Dữ liệu phản hồi thành công từ POST /api/predict */
export interface PredictResponse {
  label: SentimentLabel;
  confidence: number;
  model_version?: string | null;
}

/** Dữ liệu phản hồi sau khi gửi đánh giá Đúng/Sai tới POST /api/feedback */
export interface FeedbackResponse {
  feedback_id: string;
  saved: boolean;
  anonymized_text: string;
  effective_label: SentimentLabel;
  detail: string;
}

/** Dữ liệu lỗi trả về từ FastAPI */
interface ApiErrorDetail {
  detail?: string | Array<{ msg?: string }>;
}

const LABEL_MAP: Record<SentimentLabel, { text: string; color: string }> = {
  positive: { text: "Tích cực (Positive)", color: "#16a34a" },
  negative: { text: "Tiêu cực (Negative)", color: "#dc2626" },
  neutral: { text: "Trung lập (Neutral)", color: "#ca8a04" },
};

const LABEL_CHOICES: SentimentLabel[] = ["positive", "negative", "neutral"];

/** Giao diện chính phân tích cảm xúc tiếng Việt kèm Feedback Loop (Module 10) */
export function App(): JSX.Element {
  const [text, setText] = useState<string>("");
  const [submittedText, setSubmittedText] = useState<string>("");
  const [loading, setLoading] = useState<boolean>(false);
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [showCorrection, setShowCorrection] = useState<boolean>(false);
  const [selectedLabel, setSelectedLabel] = useState<SentimentLabel>("positive");
  const [feedbackSubmitting, setFeedbackSubmitting] = useState<boolean>(false);
  const [feedbackStatus, setFeedbackStatus] = useState<FeedbackResponse | null>(null);
  const [feedbackError, setFeedbackError] = useState<string | null>(null);

  const handleSubmit = async (event: FormEvent<HTMLFormElement>): Promise<void> => {
    event.preventDefault();
    setLoading(true);
    setError(null);
    setResult(null);
    setFeedbackStatus(null);
    setFeedbackError(null);
    setShowCorrection(false);

    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });

      if (!response.ok) {
        const errBody = (await response.json().catch(() => ({}))) as ApiErrorDetail;
        const msg =
          typeof errBody.detail === "string"
            ? errBody.detail
            : errBody.detail?.[0]?.msg ?? `Lỗi HTTP ${response.status}`;
        throw new Error(msg);
      }

      const data = (await response.json()) as PredictResponse;
      setResult(data);
      setSubmittedText(text);
      setSelectedLabel(data.label);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Đã xảy ra lỗi không xác định.");
    } finally {
      setLoading(false);
    }
  };

  const sendFeedback = async (
    isCorrect: boolean,
    correctedLabel?: SentimentLabel
  ): Promise<void> => {
    if (!result || !submittedText.trim()) {
      return;
    }

    setFeedbackSubmitting(true);
    setFeedbackError(null);

    try {
      const response = await fetch("/api/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text: submittedText,
          predicted_label: result.label,
          confidence: result.confidence,
          is_correct: isCorrect,
          corrected_label: isCorrect ? result.label : correctedLabel,
          model_version: result.model_version ?? null,
        }),
      });

      if (!response.ok) {
        const errBody = (await response.json().catch(() => ({}))) as ApiErrorDetail;
        const msg =
          typeof errBody.detail === "string"
            ? errBody.detail
            : errBody.detail?.[0]?.msg ?? `Lỗi HTTP ${response.status}`;
        throw new Error(msg);
      }

      const saved = (await response.json()) as FeedbackResponse;
      setFeedbackStatus(saved);
      setShowCorrection(false);
    } catch (err: unknown) {
      setFeedbackError(
        err instanceof Error ? err.message : "Không gửi được phản hồi."
      );
    } finally {
      setFeedbackSubmitting(false);
    }
  };

  return (
    <main
      style={{
        maxWidth: 640,
        margin: "48px auto",
        padding: 24,
        background: "#fff",
        borderRadius: 12,
        boxShadow: "0 4px 12px rgba(0,0,0,0.08)",
      }}
    >
      <h1 style={{ marginTop: 0 }}>ViSent — Phân tích cảm xúc tiếng Việt</h1>
      <p style={{ color: "#475569" }}>
        Nhập đánh giá sản phẩm để mô hình dự đoán nhãn cảm xúc, độ tin cậy và đóng góp phản hồi cải thiện mô hình.
      </p>

      <form onSubmit={(e) => void handleSubmit(e)}>
        <textarea
          rows={4}
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="Ví dụ: Sản phẩm đóng gói cẩn thận, giao hàng siêu nhanh!"
          style={{
            width: "100%",
            padding: 12,
            fontSize: 16,
            borderRadius: 8,
            border: "1px solid #cbd5e1",
            boxSizing: "border-box",
          }}
        />
        <button
          type="submit"
          disabled={loading}
          style={{
            marginTop: 12,
            padding: "10px 20px",
            fontSize: 16,
            fontWeight: 600,
            color: "#fff",
            background: loading ? "#94a3b8" : "#2563eb",
            border: "none",
            borderRadius: 8,
            cursor: loading ? "not-allowed" : "pointer",
          }}
        >
          {loading ? "Đang phân tích..." : "Phân tích cảm xúc"}
        </button>
      </form>

      {error && (
        <div
          role="alert"
          style={{
            marginTop: 16,
            padding: 12,
            background: "#fef2f2",
            color: "#b91c1c",
            borderRadius: 8,
          }}
        >
          <strong>Lỗi:</strong> {error}
        </div>
      )}

      {result && (
        <div
          style={{
            marginTop: 16,
            padding: 16,
            background: "#f8fafc",
            borderRadius: 8,
            borderLeft: `6px solid ${LABEL_MAP[result.label].color}`,
          }}
        >
          <div
            style={{
              fontSize: 18,
              fontWeight: 700,
              color: LABEL_MAP[result.label].color,
            }}
          >
            Nhãn: {LABEL_MAP[result.label].text}
          </div>
          <div style={{ marginTop: 4, color: "#334155" }}>
            Độ tin cậy (Confidence):{" "}
            <strong>{(result.confidence * 100).toFixed(2)}%</strong>
            {result.model_version && (
              <span style={{ marginLeft: 12, color: "#64748b", fontSize: 14 }}>
                (Model Version {result.model_version})
              </span>
            )}
          </div>

          {!feedbackStatus && (
            <div style={{ marginTop: 14, paddingTop: 12, borderTop: "1px solid #e2e8f0" }}>
              <div style={{ fontSize: 14, color: "#475569", marginBottom: 8 }}>
                Dự đoán trên có chính xác không? (Phản hồi được ẩn danh thông tin cá nhân)
              </div>
              <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                <button
                  type="button"
                  disabled={feedbackSubmitting}
                  onClick={() => void sendFeedback(true)}
                  style={{
                    padding: "8px 14px",
                    borderRadius: 6,
                    border: "1px solid #16a34a",
                    background: "#dcfce7",
                    color: "#15803d",
                    fontWeight: 600,
                    cursor: feedbackSubmitting ? "not-allowed" : "pointer",
                  }}
                >
                  Đúng (Chính xác)
                </button>
                <button
                  type="button"
                  disabled={feedbackSubmitting}
                  onClick={() => setShowCorrection(true)}
                  style={{
                    padding: "8px 14px",
                    borderRadius: 6,
                    border: "1px solid #dc2626",
                    background: "#fee2e2",
                    color: "#b91c1c",
                    fontWeight: 600,
                    cursor: feedbackSubmitting ? "not-allowed" : "pointer",
                  }}
                >
                  Sai (Cần sửa nhãn)
                </button>
              </div>

              {showCorrection && (
                <div style={{ marginTop: 12 }}>
                  <div style={{ fontSize: 13, color: "#334155", marginBottom: 6 }}>
                    Chọn nhãn đúng cho bình luận này:
                  </div>
                  <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
                    {LABEL_CHOICES.map((choice) => (
                      <button
                        key={choice}
                        type="button"
                        onClick={() => setSelectedLabel(choice)}
                        style={{
                          padding: "6px 12px",
                          borderRadius: 6,
                          border:
                            selectedLabel === choice
                              ? `2px solid ${LABEL_MAP[choice].color}`
                              : "1px solid #cbd5e1",
                          background: selectedLabel === choice ? "#eff6ff" : "#fff",
                          cursor: "pointer",
                          fontWeight: selectedLabel === choice ? 700 : 400,
                        }}
                      >
                        {LABEL_MAP[choice].text}
                      </button>
                    ))}
                    <button
                      type="button"
                      disabled={feedbackSubmitting}
                      onClick={() => void sendFeedback(false, selectedLabel)}
                      style={{
                        padding: "6px 14px",
                        borderRadius: 6,
                        border: "none",
                        background: "#0f172a",
                        color: "#fff",
                        fontWeight: 600,
                        cursor: feedbackSubmitting ? "not-allowed" : "pointer",
                      }}
                    >
                      {feedbackSubmitting ? "Đang gửi..." : "Gửi nhãn đúng"}
                    </button>
                  </div>
                </div>
              )}
            </div>
          )}

          {feedbackError && (
            <div style={{ marginTop: 10, color: "#b91c1c", fontSize: 14 }}>
              <strong>Lỗi gửi phản hồi:</strong> {feedbackError}
            </div>
          )}

          {feedbackStatus && (
            <div
              style={{
                marginTop: 12,
                padding: 10,
                background: "#ecfdf5",
                color: "#065f46",
                borderRadius: 6,
                fontSize: 14,
              }}
            >
              <div>
                <strong>Cảm ơn phản hồi của bạn!</strong> ({feedbackStatus.feedback_id}) — Nhãn lưu:{" "}
                <strong>{LABEL_MAP[feedbackStatus.effective_label].text}</strong>
              </div>
              <div style={{ marginTop: 4, color: "#047857", fontSize: 13 }}>
                Nội dung sau khi ẩn danh: <code>{feedbackStatus.anonymized_text}</code>
              </div>
            </div>
          )}
        </div>
      )}
    </main>
  );
}

"""Định nghĩa các Pydantic schema kiểm tra dữ liệu đầu vào và đầu ra cho FastAPI."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ml.src.preprocess import preprocess_text

SentimentLabel = Literal["positive", "negative", "neutral"]


class PredictRequest(BaseModel):
    """Schema yêu cầu dự đoán cảm xúc văn bản."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Câu bình luận hoặc đánh giá tiếng Việt cần phân loại cảm xúc (tối đa 2000 ký tự).",
        examples=["Sản phẩm đóng gói cẩn thận, giao hàng siêu nhanh!"],
    )

    @field_validator("text")
    @classmethod
    def validate_meaningful_text(cls, value: str) -> str:
        """Đảm bảo văn bản sau khi tiền xử lý vẫn còn nội dung có nghĩa (không chỉ chứa khoảng trắng hoặc ký tự đặc biệt)."""
        cleaned = preprocess_text(value)
        if not cleaned:
            raise ValueError(
                "Văn bản đầu vào không được rỗng hoặc chỉ chứa khoảng trắng / ký tự đặc biệt."
            )
        return value.strip()


class PredictResponse(BaseModel):
    """Schema phản hồi kết quả dự đoán cảm xúc."""

    label: SentimentLabel = Field(
        ..., description="Nhãn cảm xúc dự đoán: positive, negative, hoặc neutral."
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Độ tin cậy (xác suất cao nhất) của dự đoán trong khoảng [0.0, 1.0].",
    )
    model_version: str | None = Field(
        default=None,
        description="Phiên bản mô hình trong Model Registry đang phục vụ dự đoán.",
    )


class HealthResponse(BaseModel):
    """Schema phản hồi trạng thái sức khoẻ (liveness) của dịch vụ API."""

    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_path: str
    model_source: str = "local"
    model_version: str | None = None
    model_alias: str | None = None
    model_error: str | None = None


class ReadyResponse(BaseModel):
    """Schema phản hồi mức độ sẵn sàng nhận traffic (readiness) của dịch vụ API."""

    ready: bool
    model_source: str
    model_version: str | None = None
    model_alias: str | None = None
    detail: str


class ReloadResponse(BaseModel):
    """Schema phản hồi kết quả nạp nóng lại mô hình từ Model Registry hoặc đĩa cục bộ."""

    reloaded: bool
    model_source: str
    model_version: str | None = None
    model_alias: str | None = None
    detail: str


class FeedbackRequest(BaseModel):
    """Schema yêu cầu lưu phản hồi Đúng/Sai từ người dùng để phục vụ Retrain (Module 10)."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=1, max_length=2000)
    predicted_label: SentimentLabel
    confidence: float = Field(..., ge=0.0, le=1.0)
    is_correct: bool
    corrected_label: SentimentLabel | None = None
    model_version: str | None = None

    @field_validator("text")
    @classmethod
    def validate_feedback_text(cls, value: str) -> str:
        """Đảm bảo văn bản phản hồi vẫn còn nội dung hợp lệ sau tiền xử lý."""
        cleaned = preprocess_text(value)
        if not cleaned:
            raise ValueError(
                "Văn bản phản hồi không được rỗng hoặc chỉ chứa ký tự đặc biệt."
            )
        return value.strip()

    @model_validator(mode="after")
    def validate_correction_consistency(self) -> "FeedbackRequest":
        """Kiểm tra bắt buộc có nhãn sửa đúng (corrected_label) nếu đánh dấu dự đoán Sai."""
        if not self.is_correct and self.corrected_label is None:
            raise ValueError(
                "Vui lòng chọn nhãn đúng (corrected_label) khi phản hồi mô hình dự đoán sai."
            )
        if self.is_correct and self.corrected_label is None:
            self.corrected_label = self.predicted_label
        return self


class FeedbackResponse(BaseModel):
    """Schema phản hồi sau khi lưu dữ liệu ẩn danh vào Feedback Loop."""

    feedback_id: str
    saved: bool
    anonymized_text: str
    effective_label: SentimentLabel
    detail: str


class FeedbackStatsResponse(BaseModel):
    """Schema thống kê phản hồi Đúng/Sai từ người dùng."""

    total_feedback: int
    correct_count: int
    incorrect_count: int
    feedback_accuracy: float
    feedback_error_rate: float

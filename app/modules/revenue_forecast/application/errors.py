"""Khai báo mã lỗi Forecast trong envelope chung của AI Service, không lộ payload hoặc kết nối Redis."""

from app.core.errors import AppError


# Cache miss được Seller nhận diện bằng mã này; lỗi Redis đi qua 503.
class ForecastNotFound(AppError):
    status_code = 404
    code = "FORECAST_NOT_FOUND"
    public_message = "No revenue forecast exists for this date."


# Tạo đồng thời được thử lại sau khi yêu cầu đang cầm lease có thời gian hoàn tất.
class ForecastInProgress(AppError):
    status_code = 409
    code = "FORECAST_IN_PROGRESS"
    public_message = "A revenue forecast is already being generated."
    headers = {"Retry-After": "2"}


# Redis/solver tạm thời không phục vụ thì giữ lỗi kỹ thuật riêng với kết quả nghiệp vụ.
class ForecastUnavailable(AppError):
    status_code = 503
    code = "FORECAST_UNAVAILABLE"
    public_message = "Revenue forecasting is temporarily unavailable."


# Từ chối chuỗi lịch sử sai định dạng hoặc sai biên ngày trước khi fit.
class ForecastInvalidInput(AppError):
    status_code = 422
    code = "FORECAST_INVALID_INPUT"
    public_message = "Revenue history does not match the forecast contract."


# Từ chối body lớn ở ranh giới HTTP trước khi phân tích JSON.
class ForecastPayloadTooLarge(AppError):
    status_code = 413
    code = "FORECAST_PAYLOAD_TOO_LARGE"
    public_message = "Revenue forecast input exceeds 64 KiB."

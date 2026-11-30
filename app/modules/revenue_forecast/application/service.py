"""Use case dự báo và chọn phương pháp, không mở HTTP, đọc database hoặc ghi snapshot."""

from collections.abc import Sequence
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from math import isfinite

from app.modules.revenue_forecast.domain.models import (
    BACKTEST_WEEKS,
    CENT,
    HORIZON,
    MAX_HISTORY_DAYS,
    MILLION_VND,
    MIN_HISTORY_DAYS,
    BacktestFold,
    BacktestPoint,
    DailyRevenue,
    ForecastErrors,
    ForecastMethod,
    ForecastResult,
    InsufficientHistory,
    ReadyForecast,
)
from app.modules.revenue_forecast.domain.ridge import MAX_LAG, fit_predict_week

EVALUATION_DAYS = HORIZON * BACKTEST_WEEKS
ZERO = Decimal("0.00")
# Giới hạn kỹ thuật giúp tổng 180 điểm và sai số vẫn tính decimal chính xác trong context mặc định.
MAX_DAILY_VND = Decimal("999999999999999999.99")


# Kiểm tra toàn chuỗi trước khi phân nhánh thiếu lịch sử để input sai không bị diễn giải là thiếu dữ liệu.
# Từ thứ tự ngày suy ra đúng một lịch liên tục, kết thúc trước cutoff; không tự sắp hay tự bù điểm.
# Kiểm tra miền tiền trước khi chuyển sang float trong solver, giữ nguồn và chấm điểm ở dạng Decimal.
def _validate_history(cutoff: date, history: Sequence[DailyRevenue]) -> None:
    if len(history) > MAX_HISTORY_DAYS:
        raise ValueError("Lịch sử dự báo không được vượt quá 180 ngày.")
    first_ordinal = cutoff.toordinal() - len(history)
    for index, point in enumerate(history):
        if point.date.toordinal() != first_ordinal + index:
            raise ValueError("Lịch sử phải liên tục, không trùng ngày và kết thúc ngay trước ngày cắt.")
        value = point.gross_revenue_vnd
        if not value.is_finite() or not ZERO <= value <= MAX_DAILY_VND or value.quantize(CENT) != value:
            raise ValueError("Doanh thu ngày phải hữu hạn, không âm và chính xác đến phần trăm đơn vị VND.")


# Chặn số âm và làm tròn ngay tại biên dự báo để số đem chấm và số phục vụ dùng cùng quy tắc.
def _ridge_to_money(value: float) -> Decimal:
    if not isfinite(value):
        raise ArithmeticError("Ridge trả giá trị dự báo không hữu hạn.")
    return max(ZERO, Decimal(str(value)) * MILLION_VND).quantize(CENT, rounding=ROUND_HALF_UP)


# Baseline lấy đúng 7 ngày liền trước; giữ decimal gốc thay vì đi qua float như khi fit Ridge.
def _seasonal_naive(history: Sequence[DailyRevenue]) -> tuple[Decimal, ...]:
    return tuple(point.gross_revenue_vnd.quantize(CENT, rounding=ROUND_HALF_UP) for point in history[-HORIZON:])


# Tính số đo từ cùng mẫu số thực tế; tuần toàn số 0 vẫn giữ tử số để cộng vào WAPE tổng.
def _errors(actual: Decimal, ridge: Decimal, naive: Decimal) -> ForecastErrors:
    return ForecastErrors(
        actual, ridge, naive, 100 * ridge / actual if actual else None, 100 * naive / actual if actual else None
    )


# Khóa hai bộ dự báo bằng prefix trước khi đọc các điểm giữ lại để tính sai số.
# Giữ từng cặp dự báo và đáp án để có thể tái lập bảng báo cáo mà không cần chạy lại model.
def _evaluate_week(history: Sequence[DailyRevenue], actual: Sequence[DailyRevenue]) -> BacktestFold:
    ridge = tuple(_ridge_to_money(value) for value in fit_predict_week(history))
    naive = _seasonal_naive(history)
    points = tuple(
        BacktestPoint(point.date, point.gross_revenue_vnd, ridge_vnd, naive_vnd)
        for point, ridge_vnd, naive_vnd in zip(actual, ridge, naive, strict=True)
    )
    errors = _errors(
        sum((point.actual_vnd for point in points), ZERO),
        sum((abs(point.ridge_vnd - point.actual_vnd) for point in points), ZERO),
        sum((abs(point.seasonal_naive_vnd - point.actual_vnd) for point in points), ZERO),
    )
    return BacktestFold(actual[0].date, len(history) - MAX_LAG, points, errors)


# Chấm bốn lượt tiến dần theo thời gian, mỗi lượt cố định mốc trước khi nhìn tuần chấm.
# Chọn Ridge nếu tổng sai số tuyệt đối nhỏ hơn, vì cả hai chia cho cùng một mẫu số WAPE.
# Tạo dự báo phục vụ từ lịch sử đầy đủ sau khi đã chọn, không tái dùng kết quả backtest làm dự báo mới.
def generate_forecast(cutoff: date, history: Sequence[DailyRevenue]) -> ForecastResult:
    _validate_history(cutoff, history)
    size = len(history)
    if size < MIN_HISTORY_DAYS:
        return InsufficientHistory(cutoff, size, "HISTORY_TOO_SHORT")
    if not any(point.gross_revenue_vnd for point in history[-EVALUATION_DAYS:]):
        return InsufficientHistory(cutoff, size, "NO_RECENT_REVENUE")

    folds = tuple(
        _evaluate_week(history[:origin], history[origin : origin + HORIZON])
        for origin in range(size - EVALUATION_DAYS, size, HORIZON)
    )
    # Cộng tử và mẫu qua các kỳ, kể cả những kỳ WAPE riêng không xác định.
    errors = _errors(
        sum((fold.errors.actual_sum_vnd for fold in folds), ZERO),
        sum((fold.errors.ridge_absolute_error_vnd for fold in folds), ZERO),
        sum((fold.errors.seasonal_naive_absolute_error_vnd for fold in folds), ZERO),
    )
    method: ForecastMethod = "seasonal_naive"
    if errors.ridge_absolute_error_vnd < errors.seasonal_naive_absolute_error_vnd:
        method = "ridge"
        forecast_amounts = tuple(_ridge_to_money(value) for value in fit_predict_week(history))
    else:
        forecast_amounts = _seasonal_naive(history)

    forecast = tuple(DailyRevenue(cutoff + timedelta(days=index), amount) for index, amount in enumerate(forecast_amounts))
    return ReadyForecast(cutoff, size, method, forecast, sum(forecast_amounts, ZERO), folds, errors)

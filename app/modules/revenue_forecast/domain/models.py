"""Kiểu dữ liệu bên trong Forecast, giữ tiền và sai số ở dạng Decimal, không tự gọi I/O."""

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import Literal

MODEL_VERSION = "ridge-v1"
METRIC_VERSION = "seller-dashboard-gross-revenue-v1"
RIDGE_ALPHA = 10.0
HORIZON = 7
BACKTEST_WEEKS = 4
MAX_HISTORY_DAYS = 180
MIN_HISTORY_DAYS = 90
CENT = Decimal("0.01")
MILLION_VND = Decimal("1000000")

type ForecastMethod = Literal["ridge", "seasonal_naive"]
type InsufficientReason = Literal["HISTORY_TOO_SHORT", "NO_RECENT_REVENUE"]


# Một ngày lịch Việt Nam kèm doanh thu gộp chính xác đến phần trăm đơn vị VND.
@dataclass(frozen=True, slots=True)
class DailyRevenue:
    date: date
    gross_revenue_vnd: Decimal


# Lưu vai trò kiểm toán của một điểm: thực tế được mở để chấm và hai giá trị dự báo đã khóa.
@dataclass(frozen=True, slots=True)
class BacktestPoint:
    date: date
    actual_vnd: Decimal
    ridge_vnd: Decimal
    seasonal_naive_vnd: Decimal


# Giữ tử và mẫu riêng để WAPE tổng dùng đủ điểm, kể cả tuần có mẫu số bằng 0.
@dataclass(frozen=True, slots=True)
class ForecastErrors:
    actual_sum_vnd: Decimal
    ridge_absolute_error_vnd: Decimal
    seasonal_naive_absolute_error_vnd: Decimal
    ridge_wape_percent: Decimal | None
    seasonal_naive_wape_percent: Decimal | None


# Ghi mốc đầu tuần và số mẫu fit để có thể đối chiếu dữ liệu lúc dự báo.
@dataclass(frozen=True, slots=True)
class BacktestFold:
    cutoff_date: date
    train_samples: int
    points: tuple[BacktestPoint, ...]
    errors: ForecastErrors


# Trả kết quả phục vụ và bằng chứng chọn phương pháp cho lớp API hoặc lệnh đánh giá.
@dataclass(frozen=True, slots=True)
class ReadyForecast:
    cutoff_date: date
    history_days: int
    method: ForecastMethod
    forecast: tuple[DailyRevenue, ...]
    total_gross_revenue_vnd: Decimal
    folds: tuple[BacktestFold, ...]
    errors: ForecastErrors
    status: Literal["ready"] = field(default="ready", init=False)


# Lịch sử hợp lệ nhưng chưa đủ điều kiện tạo kết quả, tách khỏi payload sai hoặc solver lỗi.
@dataclass(frozen=True, slots=True)
class InsufficientHistory:
    cutoff_date: date
    history_days: int
    reason: InsufficientReason
    status: Literal["insufficient_history"] = field(default="insufficient_history", init=False)


type ForecastResult = ReadyForecast | InsufficientHistory

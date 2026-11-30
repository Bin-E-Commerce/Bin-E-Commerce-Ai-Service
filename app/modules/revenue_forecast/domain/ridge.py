"""Tạo đặc trưng và fit Ridge bằng NumPy trên phần lịch sử đã biết, không đọc dữ liệu kiểm tra."""

from collections.abc import Sequence
from datetime import date, timedelta

import numpy as np
from numpy.typing import NDArray

from app.modules.revenue_forecast.domain.models import HORIZON, MILLION_VND, RIDGE_ALPHA, DailyRevenue

LAGS = (7, 14, 28)
MAX_LAG = max(LAGS)
type FloatArray = NDArray[np.float64]


# Đọc ba doanh thu cũ và mã hóa thứ Ba đến Chủ nhật, lấy thứ Hai làm mốc.
def _feature_row(amounts: Sequence[float], index: int, day: date) -> list[float]:
    return [*(amounts[index - days] for days in LAGS), *(float(day.weekday() == weekday) for weekday in range(1, 7))]


# Giải least squares có phạt L2 tương đương StandardScaler + Ridge(alpha=10) trên các cột có biến thiên.
# Chuẩn hóa chỉ bằng ma trận train và dùng mức nền từ trung bình y để không phạt intercept.
# Dùng hệ mở rộng với sqrt(alpha) * I thay vì nghịch đảo XᵀX để ổn định số học.
def _fit(x: FloatArray, y: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray, float]:
    means = x.mean(axis=0)
    scales = x.std(axis=0)
    intercept = float(y.mean())
    normalized = (x - means) / scales
    width = x.shape[1]
    regularizer = np.sqrt(RIDGE_ALPHA) * np.eye(width, dtype=np.float64)
    weights, _, _, _ = np.linalg.lstsq(
        np.vstack((normalized, regularizer)),
        np.concatenate((y - intercept, np.zeros(width, dtype=np.float64))),
        rcond=None,
    )
    return means, scales, weights, intercept


# Mỗi lần gọi huấn luyện trên đúng prefix đã chốt và dự báo trọn 7 ngày.
# Bỏ 28 ngày đầu khỏi tập có nhãn vì chưa dựng được đủ độ trễ.
# Chỉ giữ các cột thay đổi trong tập train và áp dụng cùng phép lọc khi dự báo.
# Feature cho ngày xa nhất đọc tối đa ngày cuối prefix, nên không cần đưa doanh thu dự báo quay lại đầu vào.
def fit_predict_week(history: Sequence[DailyRevenue]) -> tuple[float, ...]:
    if len(history) <= MAX_LAG:
        raise ValueError("Ridge cần nhiều hơn 28 ngày để tạo ít nhất một mẫu huấn luyện.")

    amounts = [float(point.gross_revenue_vnd / MILLION_VND) for point in history]
    x = np.asarray(
        [_feature_row(amounts, index, history[index].date) for index in range(MAX_LAG, len(history))],
        dtype=np.float64,
    )
    y = np.asarray(amounts[MAX_LAG:], dtype=np.float64)
    # So trực tiếp với hàng đầu vì độ lệch chuẩn của cột hằng có thể khác 0 do làm tròn.
    # Cột bị loại không được góp vào kết quả kể cả khi giá trị của nó đổi ở tuần dự báo.
    varying = np.any(x != x[0], axis=0)
    means, scales, weights, intercept = _fit(x[:, varying], y)
    future = np.asarray(
        [
            _feature_row(amounts, len(history) + offset, history[-1].date + timedelta(days=offset + 1))
            for offset in range(HORIZON)
        ],
        dtype=np.float64,
    )
    return tuple(float(value) for value in ((future[:, varying] - means) / scales) @ weights + intercept)

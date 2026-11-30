"""Kiểm tra Ridge, mốc backtest và quy tắc chọn phương pháp trên chuỗi nhỏ, không đọc hạ tầng."""

from datetime import date, timedelta
from decimal import Decimal

import pytest

from app.modules.revenue_forecast.application.service import generate_forecast
from app.modules.revenue_forecast.domain.models import DailyRevenue, InsufficientHistory, ReadyForecast

CUTOFF = date(2026, 11, 29)


# Gán các số tiền chuẩn bị trước cho đúng ngày lịch liền trước cutoff.
def _series(amounts: list[int]) -> tuple[DailyRevenue, ...]:
    start = CUTOFF - timedelta(days=len(amounts))
    return tuple(DailyRevenue(start + timedelta(days=index), Decimal(value)) for index, value in enumerate(amounts))


# Thay một đáp án tuần đầu phải đổi sai số nhưng giữ nguyên cả hai bộ dự báo đã khóa của tuần đó.
def test_changing_held_out_value_does_not_change_predictions_for_its_fold() -> None:
    amounts = [200_000 + (index % 7) * 30_000 + index * 2_000 for index in range(180)]
    changed = amounts.copy()
    changed[-28] += 1_000_000

    original = generate_forecast(CUTOFF, _series(amounts))
    updated = generate_forecast(CUTOFF, _series(changed))

    assert isinstance(original, ReadyForecast)
    assert isinstance(updated, ReadyForecast)
    first, modified = original.folds[0], updated.folds[0]
    assert [fold.train_samples for fold in original.folds] == [124, 131, 138, 145]
    assert [point.ridge_vnd for point in first.points] == [point.ridge_vnd for point in modified.points]
    assert [point.seasonal_naive_vnd for point in first.points] == [point.seasonal_naive_vnd for point in modified.points]
    assert first.points[0].actual_vnd != modified.points[0].actual_vnd
    assert first.errors.ridge_wape_percent != modified.errors.ridge_wape_percent


# Chuỗi tuần lặp hoàn hảo làm baseline đạt lỗi 0; model phục vụ phải chọn 7 ngày vừa biết.
def test_baseline_wins_or_ties_and_keeps_next_seven_days() -> None:
    history = _series([100 + (index % 7) * 17 for index in range(90)])

    result = generate_forecast(CUTOFF, history)

    assert isinstance(result, ReadyForecast)
    assert result.method == "seasonal_naive"
    assert result.errors.seasonal_naive_wape_percent == 0
    assert [row.date for row in result.forecast] == [CUTOFF + timedelta(days=index) for index in range(7)]
    assert [row.gross_revenue_vnd for row in result.forecast] == [row.gross_revenue_vnd for row in history[-7:]]
    assert result.total_gross_revenue_vnd == sum(row.gross_revenue_vnd for row in history[-7:])


# Giữ ca hồi quy nơi cột doanh thu cách 28 ngày là hằng trong lần fit cuối nhưng thay đổi ở tuần dự báo.
# Ridge phải thắng baseline và khớp từng ngày với nghiệm độc lập được tính sau khi loại cột hằng.
def test_ridge_ignores_constant_training_feature_when_forecast_values_change() -> None:
    amounts = [1_200_000] * 124 + [2_700_000] * 7 + [400_000] * 14 + [2_700_000] * 7
    expected = [Decimal("1149937.49"), Decimal("1148475.66")] + [Decimal("1143912.86")] * 5

    result = generate_forecast(CUTOFF, _series(amounts))

    assert isinstance(result, ReadyForecast)
    assert result.method == "ridge"
    assert [row.date for row in result.forecast] == [CUTOFF + timedelta(days=index) for index in range(7)]
    assert [row.gross_revenue_vnd for row in result.forecast] == expected
    assert result.total_gross_revenue_vnd == sum(expected)


# Tuần bằng 0 doanh thu không có WAPE riêng nhưng sai số tuyệt đối vẫn đi vào mốc so sánh toàn kỳ.
def test_zero_revenue_fold_keeps_error_in_combined_wape() -> None:
    history = _series([100] * 62 + [0] * 7 + [100] * 21)

    result = generate_forecast(CUTOFF, history)

    assert isinstance(result, ReadyForecast)
    zero_week = result.folds[0].errors
    assert zero_week.ridge_wape_percent is None
    assert zero_week.seasonal_naive_wape_percent is None
    assert zero_week.seasonal_naive_absolute_error_vnd == 700
    total = result.errors
    assert total.seasonal_naive_absolute_error_vnd == 1400
    assert total.seasonal_naive_wape_percent == Decimal(140_000) / Decimal(2100)


# Lịch sử hợp lệ nhưng ngắn hoặc không có doanh thu gần đây cần lý do riêng và không cho ra dự báo.
@pytest.mark.parametrize(
    ("amounts", "reason"),
    [([100] * 89, "HISTORY_TOO_SHORT"), ([100] * 62 + [0] * 28, "NO_RECENT_REVENUE")],
)
def test_insufficient_history_has_specific_reason(amounts: list[int], reason: str) -> None:
    result = generate_forecast(CUTOFF, _series(amounts))

    assert isinstance(result, InsufficientHistory)
    assert result.reason == reason


# Mất ngày ở giữa không được biến thành ngày 0 hoặc bị bỏ qua do lịch sử còn ngắn.
def test_missing_day_is_invalid_even_when_history_is_short() -> None:
    history = _series([100] * 10)

    with pytest.raises(ValueError, match="liên tục"):
        generate_forecast(CUTOFF, history[:4] + history[5:])


# Chặn dữ liệu sai ở biên trước khi gọi NumPy để solver không nhận NaN hoặc tiền báo sai precision.
@pytest.mark.parametrize("amount", [Decimal("NaN"), Decimal("-1.00"), Decimal("15.001")])
def test_invalid_money_is_rejected(amount: Decimal) -> None:
    with pytest.raises(ValueError, match="Doanh thu ngày"):
        generate_forecast(CUTOFF, (DailyRevenue(CUTOFF - timedelta(days=1), amount),))

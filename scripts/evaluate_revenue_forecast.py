"""Đọc lịch sử Forecast từ JSON và xuất dự báo cùng chi tiết backtest, không gọi mạng hay ghi model."""

import argparse
import hashlib
import json
import re
from dataclasses import asdict
from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np

from app.modules.revenue_forecast.application.service import generate_forecast
from app.modules.revenue_forecast.domain.models import (
    MAX_HISTORY_DAYS,
    METRIC_VERSION,
    MODEL_VERSION,
    RIDGE_ALPHA,
    DailyRevenue,
)

MONEY_TEXT = re.compile(r"(?:0|[1-9][0-9]{0,17})\.[0-9]{2}")


# Chỉ nhận đúng khóa ngày của Order, tránh nhận cả ISO tuần hoặc ngày thiếu dấu gạch.
def _parse_date(value: object) -> date:
    if not isinstance(value, str):
        raise ValueError("Ngày phải có định dạng YYYY-MM-DD.")
    parsed = date.fromisoformat(value)
    if parsed.isoformat() != value:
        raise ValueError("Ngày phải có định dạng YYYY-MM-DD.")
    return parsed


# Kiểm tra shape ở biên lệnh và giữ tiền dạng decimal ngay từ lúc đọc chuỗi.
# Chỉ lấy các trường làm đầu vào, để metadata fixture như shop ID không đi vào báo cáo.
def _parse_history(payload: object) -> tuple[date, tuple[DailyRevenue, ...]]:
    if not isinstance(payload, dict) or not isinstance(payload.get("history"), list):
        raise ValueError("JSON cần chứa cutoffDate và danh sách history.")
    cutoff = _parse_date(payload.get("cutoffDate"))
    history = payload["history"]
    if len(history) > MAX_HISTORY_DAYS:
        raise ValueError("Lịch sử dự báo không được vượt quá 180 ngày.")

    points: list[DailyRevenue] = []
    for entry in history:
        if not isinstance(entry, dict):
            raise ValueError("Mỗi điểm lịch sử phải là một object.")
        amount = entry.get("grossRevenueVnd")
        if not isinstance(amount, str) or not MONEY_TEXT.fullmatch(amount):
            raise ValueError("grossRevenueVnd phải là chuỗi decimal không âm có đúng hai chữ số lẻ.")
        points.append(DailyRevenue(_parse_date(entry.get("date")), Decimal(amount)))
    return cutoff, tuple(points)


# Mã hóa số tiền thành chuỗi để JSON có thể round-trip mà không mất phần thập phân.
def _json_value(value: object) -> str:
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Decimal):
        return format(value, "f")
    raise TypeError(f"Không mã hóa được kiểu {type(value).__name__}.")


# Đọc một file rõ ràng, fit bằng hàm dùng chung của service và xuất report ra stdout để lưu khi cần.
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="JSON từ chuỗi Order/Seller hoặc fixture demo")
    arguments = parser.parse_args()
    try:
        cutoff, history = _parse_history(json.loads(arguments.input.read_text(encoding="utf-8-sig")))
        forecast = generate_forecast(cutoff, history)
    except (OSError, ValueError, ArithmeticError, np.linalg.LinAlgError) as error:
        parser.error(str(error))

    # Hash chỉ dựa trên chính dữ liệu đã fit để đối chiếu giữa hai lần chạy, không gồm metadata tài khoản.
    canonical = json.dumps([cutoff, [asdict(point) for point in history]], default=_json_value, separators=(",", ":"))
    result = {
        "modelVersion": MODEL_VERSION,
        "metricVersion": METRIC_VERSION,
        "alpha": RIDGE_ALPHA,
        "numpyVersion": np.__version__,
        "historySha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        "result": asdict(forecast),
    }
    print(json.dumps(result, ensure_ascii=False, indent=4, default=_json_value))


if __name__ == "__main__":
    main()

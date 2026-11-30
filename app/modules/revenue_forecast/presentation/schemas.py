"""Kiểm tra ngày, tiền và đơn vị trước khi dữ liệu Forecast đi vào use case."""

from datetime import date
from re import fullmatch
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, StringConstraints

from app.modules.revenue_forecast.domain.models import MAX_HISTORY_DAYS

MoneyText = Annotated[str, StringConstraints(strict=True, pattern=r"^(?:0|[1-9][0-9]{0,17})\.[0-9]{2}$")]


# Date của Pydantic có thể nhận timestamp số; hợp đồng này chỉ chấp nhận khóa ngày lịch.
def parse_calendar_day(value: object) -> date:
    if not isinstance(value, str) or not fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        raise ValueError("Ngày phải có dạng YYYY-MM-DD.")
    return date.fromisoformat(value)


CalendarDay = Annotated[date, BeforeValidator(parse_calendar_day)]


# Giữ đơn vị VND và hai chữ số thập phân ngay ở biên JSON nhận từ Seller.
class ForecastInputPoint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    date: CalendarDay
    gross_revenue_vnd: MoneyText = Field(alias="grossRevenueVnd")


# Chặn trường lạ hoặc sai đơn vị trước khi vào use case, cho phép shop mới gửi chuỗi rỗng.
class ForecastInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    timezone: Literal["Asia/Ho_Chi_Minh"]
    currency: Literal["VND"]
    history: list[ForecastInputPoint] = Field(max_length=MAX_HISTORY_DAYS)


# Schema body đến từ chính validator. Nhúng point vào history để OpenAPI không có tham chiếu cục bộ bị treo.
def forecast_input_schema() -> dict[str, object]:
    schema = ForecastInput.model_json_schema()
    schema["properties"]["history"]["items"] = schema.pop("$defs")["ForecastInputPoint"]
    return schema


# Mô tả envelope chuẩn do error handler của AI Service trả về thay cho chi tiết validation gốc.
class ForecastErrorResponse(BaseModel):
    code: str
    message: str
    request_id: str = Field(alias="requestId")

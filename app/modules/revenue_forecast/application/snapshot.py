"""Định nghĩa dữ liệu snapshot và port lưu trữ dùng chung cho use case, Redis và HTTP."""

from collections.abc import Sequence
from datetime import UTC, date, datetime
from typing import Annotated, Literal, Protocol, Self
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints, model_validator
from pydantic.alias_generators import to_camel

from app.modules.revenue_forecast.domain.models import (
    HORIZON,
    MAX_HISTORY_DAYS,
    MIN_HISTORY_DAYS,
    MODEL_VERSION,
    DailyRevenue,
    ForecastMethod,
    ForecastResult,
    InsufficientReason,
    ReadyForecast,
)

type SnapshotTotal = Annotated[str, StringConstraints(strict=True, pattern=r"^(?:0|[1-9][0-9]*)\.[0-9]{2}$")]


# Giữ tiền dạng chuỗi ở biên lưu trữ và HTTP để VND luôn khớp với số dùng khi backtest.
class SnapshotPoint(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="forbid", frozen=True)

    date: date
    gross_revenue_vnd: SnapshotTotal


# Chỉ giữ các điểm cần cho Dashboard và khóa định danh cần để phát hiện snapshot đặt nhầm shop/ngày.
class ForecastSnapshot(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="forbid", frozen=True)

    shop_id: UUID
    cutoff_date: date
    status: Literal["ready", "insufficient_history"]
    timezone: Literal["Asia/Ho_Chi_Minh"] = "Asia/Ho_Chi_Minh"
    currency: Literal["VND"] = "VND"
    history_days: int = Field(ge=0, le=MAX_HISTORY_DAYS)
    history: tuple[SnapshotPoint, ...] = Field(max_length=HORIZON)
    forecast: tuple[SnapshotPoint, ...] = Field(max_length=HORIZON)
    total_gross_revenue_vnd: SnapshotTotal | None
    method: ForecastMethod | None
    model_version: str = MODEL_VERSION
    generated_at: AwareDatetime
    reason: InsufficientReason | None

    # Kiểm tra snapshot ngay lúc đọc Redis; dữ liệu cũ/sai không được trả thành kết quả hợp lệ.
    @model_validator(mode="after")
    def check_snapshot(self) -> Self:
        start = self.cutoff_date.toordinal() - min(self.history_days, HORIZON)
        if self.model_version != MODEL_VERSION or [point.date.toordinal() for point in self.history] != list(
            range(start, self.cutoff_date.toordinal())
        ):
            raise ValueError("Lịch sử hoặc phiên bản snapshot không hợp lệ.")
        if self.status == "ready":
            # So tiền ở dạng số nguyên quy về 0,01 VND để kiểm tra tổng mà không qua float.
            if (
                self.reason is not None
                or self.method is None
                or self.total_gross_revenue_vnd is None
                or self.history_days < MIN_HISTORY_DAYS
                or [point.date.toordinal() for point in self.forecast]
                != list(range(self.cutoff_date.toordinal(), self.cutoff_date.toordinal() + HORIZON))
                or sum(int(point.gross_revenue_vnd.replace(".", "")) for point in self.forecast)
                != int(self.total_gross_revenue_vnd.replace(".", ""))
            ):
                raise ValueError("Dự báo đã lưu phải đủ ngày và khớp tổng.")
        elif (
            self.forecast
            or self.total_gross_revenue_vnd is not None
            or self.method is not None
            or self.reason != ("HISTORY_TOO_SHORT" if self.history_days < MIN_HISTORY_DAYS else "NO_RECENT_REVENUE")
        ):
            raise ValueError("Snapshot thiếu lịch sử không được chứa dự báo.")
        # Nếu 28 ngày gần nhất đều bằng 0 thì phần lịch sử 7 ngày lưu trong snapshot cũng phải bằng 0.
        if self.reason == "NO_RECENT_REVENUE" and any(point.gross_revenue_vnd != "0.00" for point in self.history):
            raise ValueError("Lý do không có doanh thu gần đây mâu thuẫn với lịch sử đã lưu.")
        return self


# Chuyển kết quả mô hình thành đúng snapshot 7 ngày, không sao chép bảng chấm chi tiết vào Redis.
def make_snapshot(shop_id: UUID, result: ForecastResult, history: Sequence[DailyRevenue]) -> ForecastSnapshot:
    # Dự báo hoàn thành có đúng 7 điểm; kết quả thiếu lịch sử chỉ lưu lý do.
    forecast: tuple[SnapshotPoint, ...] = ()
    total = None
    method: ForecastMethod | None = None
    reason: InsufficientReason | None = None
    if isinstance(result, ReadyForecast):
        forecast = tuple(
            SnapshotPoint(date=point.date, gross_revenue_vnd=format(point.gross_revenue_vnd, ".2f")) for point in result.forecast
        )
        total = format(result.total_gross_revenue_vnd, ".2f")
        method = result.method
    else:
        reason = result.reason

    return ForecastSnapshot(
        shop_id=shop_id,
        cutoff_date=result.cutoff_date,
        status=result.status,
        history_days=result.history_days,
        history=tuple(
            SnapshotPoint(date=point.date, gross_revenue_vnd=format(point.gross_revenue_vnd, ".2f"))
            for point in history[-HORIZON:]
        ),
        forecast=forecast,
        total_gross_revenue_vnd=total,
        method=method,
        generated_at=datetime.now(UTC),
        reason=reason,
    )


# Port chỉ cho phép publish khi còn quyền giữ lease; adapter sở hữu Redis và khóa vật lý.
class ForecastSnapshotStore(Protocol):
    # Trả snapshot đúng shop và ngày, hoặc None khi key thật sự chưa tồn tại.
    async def get(self, shop_id: UUID, cutoff: date) -> ForecastSnapshot | None: ...

    # Chỉ cấp lease khi key chưa có lease hoạt động.
    async def acquire(self, shop_id: UUID, cutoff: date, token: str) -> bool: ...

    # Chỉ ghi snapshot hoàn chỉnh nếu token vẫn sở hữu lease và chưa có người ghi trước.
    async def publish(self, snapshot: ForecastSnapshot, token: str) -> bool: ...

    # Dọn đúng lease của yêu cầu hiện tại, kể cả khi có request khác vừa tiếp quản.
    async def release(self, shop_id: UUID, cutoff: date, token: str) -> None: ...

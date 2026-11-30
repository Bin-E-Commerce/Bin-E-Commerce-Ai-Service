"""Khai báo API Forecast nội bộ, giới hạn body và dùng cùng envelope lỗi của AI Service."""

from collections.abc import Callable, Coroutine
from datetime import date
from decimal import Decimal
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Path, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from pydantic import ValidationError

from app.modules.revenue_forecast.application.errors import ForecastInvalidInput, ForecastPayloadTooLarge, ForecastUnavailable
from app.modules.revenue_forecast.application.snapshot import ForecastSnapshot
from app.modules.revenue_forecast.application.snapshot_service import ForecastSnapshotService
from app.modules.revenue_forecast.domain.models import HORIZON, DailyRevenue
from app.modules.revenue_forecast.presentation.internal_token import require_forecast_internal_token
from app.modules.revenue_forecast.presentation.schemas import (
    ForecastErrorResponse,
    ForecastInput,
    forecast_input_schema,
    parse_calendar_day,
)

MAX_BODY_BYTES = 64 * 1024
_FORECAST_PATH = "/{shopId}/{cutoffDate}"


# Dùng AppError cho lỗi tham số route để giữ cùng envelope với lỗi body và không phản chiếu dữ liệu đầu vào.
class ForecastRoute(APIRoute):
    # Chỉ bọc route Forecast để giữ validation hiện tại của các API khác.
    def get_route_handler(self) -> Callable[[Request], Coroutine[object, object, Response]]:
        handle = super().get_route_handler()

        # Lỗi UUID hoặc tham số FastAPI được chuyển thành lỗi hợp đồng Forecast.
        async def handle_validation(request: Request) -> Response:
            try:
                return await handle(request)
            except RequestValidationError as error:
                raise ForecastInvalidInput() from error

        return handle_validation


# Xác thực bằng dependency của Forecast trước khi mở stream.
# Đọc theo byte thực nhận để giới hạn cả request không gửi Content-Length.
# Giải mã và kiểm tra schema cùng lúc để cả JSON lỗi lẫn UTF-8 lỗi trả cùng envelope.
async def read_forecast_input(request: Request, _: Annotated[None, Depends(require_forecast_internal_token)]) -> ForecastInput:
    # Giữ cách nhận JSON cũ của FastAPI, kể cả khi client không khai báo Content-Type.
    media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if media_type and not (
        media_type == "application/json" or (media_type.startswith("application/") and media_type.endswith("+json"))
    ):
        raise ForecastInvalidInput()

    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_BODY_BYTES:
            raise ForecastPayloadTooLarge()
        body.extend(chunk)

    try:
        return ForecastInput.model_validate_json(body)
    except ValidationError as error:
        raise ForecastInvalidInput() from error


# Dùng instance sống cùng application để mọi request chia sẻ giới hạn CPU.
def get_service(request: Request) -> ForecastSnapshotService:
    service = getattr(request.app.state, "revenue_forecast", None)
    if not isinstance(service, ForecastSnapshotService):
        raise ForecastUnavailable()
    return service


# Cắt theo khóa ngày lịch và bảo đảm đủ khoảng biểu diễn cho cả 7 ngày dự báo.
def get_cutoff(cutoff_date: Annotated[str, Path(alias="cutoffDate")]) -> date:
    try:
        parsed = parse_calendar_day(cutoff_date)
        if parsed.toordinal() + HORIZON - 1 > date.max.toordinal():
            raise ValueError()
    except ValueError as error:
        raise ForecastInvalidInput() from error
    return parsed


router = APIRouter(
    prefix="/api/v1/internal/revenue-forecasts",
    tags=["internal revenue forecast"],
    route_class=ForecastRoute,
)
type ShopId = Annotated[UUID, Path(alias="shopId")]
type Cutoff = Annotated[date, Depends(get_cutoff)]
type SnapshotService = Annotated[ForecastSnapshotService, Depends(get_service)]


# Chỉ phục vụ snapshot đã ghi; thiếu key và Redis lỗi có phản hồi riêng.
@router.get(
    _FORECAST_PATH,
    dependencies=[Depends(require_forecast_internal_token)],
    response_model=ForecastSnapshot,
    responses={
        401: {"model": ForecastErrorResponse, "description": "Invalid internal service token"},
        404: {"model": ForecastErrorResponse, "description": "FORECAST_NOT_FOUND"},
        422: {"model": ForecastErrorResponse, "description": "FORECAST_INVALID_INPUT"},
        503: {"model": ForecastErrorResponse, "description": "FORECAST_UNAVAILABLE"},
    },
)
async def get_forecast(shop_id: ShopId, cutoff: Cutoff, service: SnapshotService) -> ForecastSnapshot:
    return await service.get(shop_id, cutoff)


# Chuyển chuỗi đã kiểm tra sang Decimal và gắn ID middleware để ghép log fit/publish với lần tạo.
# Phản hồi 201 chỉ khi chính request đã publish, nếu dùng snapshot trước đó thì trả 200.
@router.put(
    _FORECAST_PATH,
    response_model=ForecastSnapshot,
    status_code=201,
    openapi_extra={"requestBody": {"required": True, "content": {"application/json": {"schema": forecast_input_schema()}}}},
    responses={
        200: {"model": ForecastSnapshot, "description": "Previously published snapshot"},
        401: {"model": ForecastErrorResponse, "description": "Invalid internal service token"},
        409: {"model": ForecastErrorResponse, "description": "FORECAST_IN_PROGRESS"},
        413: {"model": ForecastErrorResponse, "description": "FORECAST_PAYLOAD_TOO_LARGE"},
        422: {"model": ForecastErrorResponse, "description": "FORECAST_INVALID_INPUT"},
        503: {"model": ForecastErrorResponse, "description": "FORECAST_UNAVAILABLE"},
    },
)
async def put_forecast(
    payload: Annotated[ForecastInput, Depends(read_forecast_input)],
    shop_id: ShopId,
    cutoff: Cutoff,
    service: SnapshotService,
    request: Request,
    response: Response,
) -> ForecastSnapshot:
    history = tuple(DailyRevenue(point.date, Decimal(point.gross_revenue_vnd)) for point in payload.history)
    request_id: str | None = getattr(request.state, "request_id", None)
    snapshot, created = await service.put(shop_id, cutoff, history, request_id=request_id)
    response.status_code = 201 if created else 200
    return snapshot

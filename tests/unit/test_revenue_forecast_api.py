"""Kiểm tra contract HTTP và điều phối snapshot Forecast với store giả, không gọi Redis hoặc API trả phí."""

import asyncio
from collections.abc import AsyncIterator
from datetime import date, timedelta
from uuid import UUID

import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr, ValidationError

from app.core.config import Settings, get_settings
from app.core.errors import AppError
from app.modules.revenue_forecast.application import snapshot_service
from app.modules.revenue_forecast.application.errors import ForecastUnavailable
from app.modules.revenue_forecast.application.snapshot import ForecastSnapshot
from app.modules.revenue_forecast.application.snapshot_service import ForecastSnapshotService
from app.modules.revenue_forecast.presentation.router import router

SHOP = UUID("22d9b456-6b36-4be5-9c64-d3d0aacfd850")
OTHER_SHOP = UUID("52aa8f2c-8311-4d04-b540-10be6c2dc738")
CUTOFF = date(2026, 11, 29)
BASE = "/api/v1/internal/revenue-forecasts"
RESOURCE = f"{BASE}/{SHOP}/{CUTOFF}"
TOKEN = "test-forecast-token"


# Giữ các bất biến của port trong bộ nhớ và cho phép chủ động dừng ở bước publish để thử cạnh tranh.
class MemorySnapshotStore:
    # Store mới cho mỗi bài test để không chia sẻ snapshot hoặc lease giữa ca.
    def __init__(self) -> None:
        self.snapshots: dict[tuple[UUID, date], ForecastSnapshot] = {}
        self.leases: dict[tuple[UUID, date], str] = {}
        self.publish_started = asyncio.Event()
        self.publish_gate = asyncio.Event()
        self.publish_gate.set()
        self.unavailable = False

    # Mô phỏng Redis mất kết nối độc lập với trường hợp không có key.
    async def get(self, shop_id: UUID, cutoff: date) -> ForecastSnapshot | None:
        if self.unavailable:
            raise ForecastUnavailable()
        return self.snapshots.get((shop_id, cutoff))

    # setdefault thực hiện một bước trước khi có điểm await, tương tự lease NX trong test đơn luồng.
    async def acquire(self, shop_id: UUID, cutoff: date, token: str) -> bool:
        return self.leases.setdefault((shop_id, cutoff), token) == token

    # Chỉ ghi khi còn token và chưa có snapshot để test đọc đúng trạng thái giữa lúc publish.
    async def publish(self, snapshot: ForecastSnapshot, token: str) -> bool:
        self.publish_started.set()
        await self.publish_gate.wait()
        key = (snapshot.shop_id, snapshot.cutoff_date)
        if self.leases.get(key) != token or key in self.snapshots:
            return False
        self.snapshots[key] = snapshot
        return True

    # Xóa đúng token của request, không dọn nhầm lease chuyển chủ.
    async def release(self, shop_id: UUID, cutoff: date, token: str) -> None:
        key = (shop_id, cutoff)
        if self.leases.get(key) == token:
            self.leases.pop(key)


# Dựng request theo đúng biên ngày để các ca chỉ thay đổi điều kiện nghiệp vụ đang kiểm tra.
def payload(days: int, amount: str = "125.25") -> dict[str, object]:
    return {
        "timezone": "Asia/Ho_Chi_Minh",
        "currency": "VND",
        "history": [
            {"date": (CUTOFF - timedelta(days=days - index)).isoformat(), "grossRevenueVnd": amount} for index in range(days)
        ],
    }


# Dùng router thật và envelope của AppError; fixture chỉ thay startup và Redis để tránh phụ thuộc Image Search.
@pytest.fixture
async def api() -> AsyncIterator[tuple[AsyncClient, MemorySnapshotStore]]:
    app = FastAPI()
    store = MemorySnapshotStore()
    app.state.revenue_forecast = ForecastSnapshotService(store)
    app.include_router(router)

    # Cấp token riêng cho fixture để file môi trường cục bộ không ảnh hưởng đến test.
    def settings() -> Settings:
        return Settings(_env_file=None, internal_service_token=SecretStr(TOKEN))

    app.dependency_overrides[get_settings] = settings

    # Tái tạo envelope AppError kiểm tra bởi Seller client mà không khởi động các module AI khác.
    @app.exception_handler(AppError)
    async def handle_error(request: Request, error: AppError) -> JSONResponse:
        return JSONResponse(
            {"code": error.code, "message": error.public_message, "requestId": request.headers.get("x-request-id", "test")},
            status_code=error.status_code,
            headers=error.headers,
        )

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://ai", headers={"x-internal-service-token": TOKEN}
    ) as client:
        yield client, store


# Kiểm tra chu trình GET miss, lần tạo 201, lần đọc lại 200, không đổi kết quả khi nguồn thay đổi trong ngày.
async def test_publish_ready_and_return_same_snapshot_on_retry(api: tuple[AsyncClient, MemorySnapshotStore]) -> None:
    client, store = api
    missing = await client.get(RESOURCE)
    created = await client.put(RESOURCE, json=payload(90))
    repeated = await client.put(RESOURCE, json=payload(90, "266.00"))
    cached = await client.get(RESOURCE)

    assert (missing.status_code, missing.json()["code"]) == (404, "FORECAST_NOT_FOUND")
    assert (created.status_code, repeated.status_code, cached.status_code) == (201, 200, 200)
    value = created.json()
    assert value == repeated.json() == cached.json()
    assert (value["status"], value["historyDays"], value["method"]) == ("ready", 90, "seasonal_naive")
    assert value["shopId"] == str(SHOP)
    assert value["totalGrossRevenueVnd"] == "876.75"
    assert value["forecast"] == [
        {"date": (CUTOFF + timedelta(days=index)).isoformat(), "grossRevenueVnd": "125.25"} for index in range(7)
    ]
    assert (await client.get(f"{BASE}/{OTHER_SHOP}/{CUTOFF}")).status_code == 404
    assert (await client.get(f"{BASE}/{SHOP}/{CUTOFF + timedelta(days=1)}")).status_code == 404
    assert not store.leases


# Shop mới và shop có 28 ngày bằng 0 đều được ghi snapshot thiếu dữ liệu, với lý do riêng.
@pytest.mark.parametrize(
    ("days", "amount", "reason"),
    [(0, "0.00", "HISTORY_TOO_SHORT"), (1, "125.25", "HISTORY_TOO_SHORT"), (90, "0.00", "NO_RECENT_REVENUE")],
)
async def test_returns_insufficient_history_as_snapshot(
    api: tuple[AsyncClient, MemorySnapshotStore], days: int, amount: str, reason: str
) -> None:
    client, _ = api
    response = await client.put(RESOURCE, json=payload(days, amount))

    assert response.status_code == 201
    data = response.json()
    assert (data["status"], data["reason"], data["historyDays"]) == ("insufficient_history", reason, days)
    assert data["forecast"] == [] and data["method"] is None and data["totalGrossRevenueVnd"] is None
    assert len(data["history"]) == min(days, 7)
    assert (await client.get(RESOURCE)).json() == data


# Khi đọc Redis, lý do không có doanh thu phải khớp cả 7 điểm lịch sử được giữ trong snapshot.
def test_rejects_stored_snapshot_with_positive_recent_revenue() -> None:
    stored = {
        "shopId": str(SHOP),
        "cutoffDate": CUTOFF.isoformat(),
        "status": "insufficient_history",
        "historyDays": 90,
        "history": payload(7)["history"],
        "forecast": [],
        "totalGrossRevenueVnd": None,
        "method": None,
        "reason": "NO_RECENT_REVENUE",
        "generatedAt": "2026-11-29T02:00:00Z",
    }

    with pytest.raises(ValidationError, match="mâu thuẫn"):
        ForecastSnapshot.model_validate(stored)


# Hold ở bước publish để xác thực chỉ một writer, không phụ thuộc thứ tự thực thi theo wall clock.
async def test_concurrent_put_returns_conflict_then_cached_result(api: tuple[AsyncClient, MemorySnapshotStore]) -> None:
    client, store = api
    store.publish_gate.clear()
    first = asyncio.create_task(client.put(RESOURCE, json=payload(0)))
    await asyncio.wait_for(store.publish_started.wait(), timeout=2)
    duplicate = await client.put(RESOURCE, json=payload(0))
    store.publish_gate.set()

    assert (duplicate.status_code, duplicate.json()["code"], duplicate.headers["retry-after"]) == (
        409,
        "FORECAST_IN_PROGRESS",
        "2",
    )
    assert (await first).status_code == 201
    assert (await client.put(RESOURCE, json=payload(0))).status_code == 200


# Redis hỏng và deadline tính toán đều trả 503; timeout không giữ lease đến hết TTL khi Redis vẫn ghi được.
async def test_unavailable_and_timeout_allow_retry(
    api: tuple[AsyncClient, MemorySnapshotStore], monkeypatch: pytest.MonkeyPatch
) -> None:
    client, store = api
    store.unavailable = True
    unavailable = await client.get(RESOURCE)
    store.unavailable = False
    store.publish_gate.clear()
    with monkeypatch.context() as patch:
        patch.setattr(snapshot_service, "OPERATION_TIMEOUT_SECONDS", 0.05)
        timed_out = await client.put(RESOURCE, json=payload(0))

    assert (unavailable.status_code, unavailable.json()["code"]) == (503, "FORECAST_UNAVAILABLE")
    assert (timed_out.status_code, timed_out.json()["code"]) == (503, "FORECAST_UNAVAILABLE")
    assert not store.snapshots and not store.leases
    store.publish_gate.set()
    assert (await client.put(RESOURCE, json=payload(0))).status_code == 201


# Xác thực và validation chặn trước bước ghi; trường hợp ngày trùng bị chặn dù lịch sử dưới ngưỡng.
async def test_rejects_token_and_invalid_payload_before_publishing(api: tuple[AsyncClient, MemorySnapshotStore]) -> None:
    client, store = api
    unauthorized = await client.put(RESOURCE, json=payload(0), headers={"x-internal-service-token": "invalid"})
    invalid_currency = await client.put(RESOURCE, json={**payload(0), "currency": "USD"})
    from_day = {"date": "2026-11-28", "grossRevenueVnd": "1.00"}
    invalid_days = await client.put(RESOURCE, json={**payload(0), "history": [from_day, from_day]})
    invalid_money = await client.put(RESOURCE, json={**payload(0), "history": [{**from_day, "grossRevenueVnd": 1}]})
    invalid_cutoff = await client.get(f"{BASE}/{SHOP}/2026-11-31")

    assert (unauthorized.status_code, unauthorized.json()["code"]) == (401, "UNAUTHORIZED")
    assert {
        (item.status_code, item.json()["code"]) for item in (invalid_currency, invalid_days, invalid_money, invalid_cutoff)
    } == {(422, "FORECAST_INVALID_INPUT")}
    assert not store.snapshots and not store.leases


# Token sai phải trả 401 ngay cả khi body hỏng. HTTPX ghi nhận nếu app đã yêu cầu đọc chunk.
async def test_rejects_invalid_token_without_receiving_body(api: tuple[AsyncClient, MemorySnapshotStore]) -> None:
    client, store = api
    started = False

    # Chỉ đánh dấu khi server thật sự đọc stream để phân biệt xác thực sớm với parse rồi từ chối.
    async def chunks() -> AsyncIterator[bytes]:
        nonlocal started
        started = True
        yield b"{"

    response = await client.put(
        RESOURCE, content=chunks(), headers={"content-type": "application/json", "x-internal-service-token": "invalid"}
    )

    assert (response.status_code, response.json()["code"]) == (401, "UNAUTHORIZED")
    assert not started
    assert not store.snapshots and not store.leases


# Với token hợp lệ, lỗi cú pháp JSON và lỗi UTF-8 dùng cùng envelope để Seller đọc mã lỗi ổn định.
@pytest.mark.parametrize("body", [b"{", b'{"currency":"\xff"}'])
async def test_returns_forecast_envelope_for_invalid_json(api: tuple[AsyncClient, MemorySnapshotStore], body: bytes) -> None:
    client, store = api

    response = await client.put(RESOURCE, content=body, headers={"content-type": "application/json", "x-request-id": "review"})

    assert (response.status_code, response.json()) == (
        422,
        {
            "code": "FORECAST_INVALID_INPUT",
            "message": "Revenue history does not match the forecast contract.",
            "requestId": "review",
        },
    )
    assert not store.snapshots and not store.leases


# Đọc body sau khi xác thực vẫn phải giữ schema PUT cho caller Seller và các công cụ OpenAPI.
async def test_openapi_describes_authenticated_put_body(api: tuple[AsyncClient, MemorySnapshotStore]) -> None:
    client, _ = api

    operation = (await client.get("/openapi.json")).json()["paths"][f"{BASE}/{{shopId}}/{{cutoffDate}}"]["put"]

    assert any(parameter["name"] == "x-internal-service-token" for parameter in operation["parameters"])
    body = operation["requestBody"]
    assert body["required"] is True
    schema = body["content"]["application/json"]["schema"]
    assert schema["required"] == ["timezone", "currency", "history"]
    assert schema["properties"]["history"]["maxItems"] == 180
    assert schema["properties"]["history"]["items"]["required"] == ["date", "grossRevenueVnd"]


# Stream không có Content-Length vẫn bị giới hạn theo số byte đọc thực tế.
async def test_limits_streamed_body_before_json_parse(api: tuple[AsyncClient, MemorySnapshotStore]) -> None:
    client, store = api

    # Hai chunk nhỏ ngang ngưỡng làm tổng vượt 64 KiB, giữ riêng ca kiểm thử chunked.
    async def chunks() -> AsyncIterator[bytes]:
        yield b" " * (32 * 1024)
        yield b" " * (32 * 1024 + 1)

    response = await client.put(RESOURCE, content=chunks())

    assert (response.status_code, response.json()["code"]) == (413, "FORECAST_PAYLOAD_TOO_LARGE")
    assert not store.leases

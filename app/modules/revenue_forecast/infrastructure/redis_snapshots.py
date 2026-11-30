"""Lưu snapshot Forecast bằng Redis, chỉ publish hoặc xóa lease khi token vẫn đúng."""

import asyncio
from collections.abc import Awaitable
from datetime import date
from typing import cast
from uuid import UUID

from pydantic import ValidationError
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.modules.revenue_forecast.application.errors import ForecastUnavailable
from app.modules.revenue_forecast.application.snapshot import ForecastSnapshot
from app.modules.revenue_forecast.domain.models import MODEL_VERSION

SNAPSHOT_TTL_SECONDS = 8 * 24 * 60 * 60
LEASE_TTL_SECONDS = 15
REDIS_TIMEOUT_SECONDS = 0.75

_PUBLISH = """
if redis.call('GET', KEYS[2]) ~= ARGV[1] then return 0 end
local stored = redis.call('SET', KEYS[1], ARGV[2], 'EX', ARGV[3], 'NX')
if stored then return 1 end
return 0
"""

_RELEASE = """
if redis.call('GET', KEYS[1]) == ARGV[1] then return redis.call('DEL', KEYS[1]) end
return 0
"""


# Adapter dùng pool Redis do lifespan sở hữu và chuyển lỗi kết nối thành lỗi dịch vụ nhất quán.
class RedisForecastSnapshotStore:
    # Redis client hiện có giải mã response thành UTF-8 để model đọc JSON trực tiếp.
    def __init__(self, client: Redis) -> None:
        self._client = client

    # Xác minh khóa trong nội dung để không trả nhầm shop/ngày kể cả khi key bị ghi sai.
    async def get(self, shop_id: UUID, cutoff: date) -> ForecastSnapshot | None:
        raw = await _redis(self._client.get(_key(shop_id, cutoff)))
        if raw is None:
            return None
        try:
            snapshot = ForecastSnapshot.model_validate_json(raw)
        except ValidationError as error:
            raise ForecastUnavailable() from error
        if snapshot.shop_id != shop_id or snapshot.cutoff_date != cutoff:
            raise ForecastUnavailable()
        return snapshot

    # NX ngăn request mới chiếm lease đang hoạt động; EX bảo đảm khôi phục nếu worker bị dừng.
    async def acquire(self, shop_id: UUID, cutoff: date, token: str) -> bool:
        return bool(await _redis(self._client.set(_lease(shop_id, cutoff), token, nx=True, ex=LEASE_TTL_SECONDS)))

    # Kiểm tra quyền giữ lease và ghi snapshot trong một lượt Redis. Lua trả về 0 hoặc 1.
    async def publish(self, snapshot: ForecastSnapshot, token: str) -> bool:
        shop_id, cutoff = snapshot.shop_id, snapshot.cutoff_date
        operation = self._client.eval(
            _PUBLISH,
            2,
            _key(shop_id, cutoff),
            _lease(shop_id, cutoff),
            token,
            snapshot.model_dump_json(by_alias=True),
            str(SNAPSHOT_TTL_SECONDS),
        )
        # Redis dùng cùng chữ ký EVAL cho client sync và async. Client của adapter luôn là redis.asyncio.Redis.
        return bool(await _redis(cast(Awaitable[int], operation)))

    # Chỉ dọn token của chính request để không xóa lease của writer mới. Lua trả về số key đã xóa.
    async def release(self, shop_id: UUID, cutoff: date, token: str) -> None:
        operation = self._client.eval(_RELEASE, 1, _lease(shop_id, cutoff), token)
        # Client async gửi lệnh trong giới hạn thời gian chung cho snapshot.
        await _redis(cast(Awaitable[int], operation))


# Tách phiên bản storage và mô hình trong key để kết quả cũ không lọt sang kỳ tra cứu mới.
def _key(shop_id: UUID, cutoff: date) -> str:
    return f"revenue-forecast:v1:{MODEL_VERSION}:{shop_id}:{cutoff.isoformat()}"


# Lease cùng phạm vi snapshot nhưng dùng key khác để kết quả chỉ xuất hiện sau khi publish.
def _lease(shop_id: UUID, cutoff: date) -> str:
    return f"{_key(shop_id, cutoff)}:lease"


# Chặn Redis treo ở từng lệnh và phân biệt lỗi kết nối với cache miss.
async def _redis[T](operation: Awaitable[T]) -> T:
    try:
        async with asyncio.timeout(REDIS_TIMEOUT_SECONDS):
            return await operation
    except (RedisError, TimeoutError) as error:
        raise ForecastUnavailable() from error

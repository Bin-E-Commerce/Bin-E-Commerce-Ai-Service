"""Điều phối đọc và tạo snapshot của shop, giới hạn số lượt fit CPU và không phụ thuộc Redis cụ thể."""

import asyncio
import logging
from collections.abc import Sequence
from contextlib import suppress
from datetime import date
from time import perf_counter
from uuid import UUID, uuid4

from numpy.linalg import LinAlgError

from app.modules.revenue_forecast.application.errors import (
    ForecastInProgress,
    ForecastInvalidInput,
    ForecastNotFound,
    ForecastUnavailable,
)
from app.modules.revenue_forecast.application.service import generate_forecast
from app.modules.revenue_forecast.application.snapshot import ForecastSnapshot, ForecastSnapshotStore, make_snapshot
from app.modules.revenue_forecast.domain.models import DailyRevenue, ForecastResult

OPERATION_TIMEOUT_SECONDS = 3.5
MAX_CONCURRENT_FITS = 2
logger = logging.getLogger(__name__)


# Điều phối first writer wins và giữ tối đa hai phép fit đang chạy cho mỗi process AI.
class ForecastSnapshotService:
    # Semaphore sống cùng service để hợp nhất giới hạn cho tất cả request.
    def __init__(self, store: ForecastSnapshotStore) -> None:
        self._store = store
        self._fit_slots = asyncio.Semaphore(MAX_CONCURRENT_FITS)

    # Chỉ báo 404 khi adapter xác nhận key thật sự vắng; lỗi Redis vẫn giữ 503.
    async def get(self, shop_id: UUID, cutoff: date) -> ForecastSnapshot:
        snapshot = await self._store.get(shop_id, cutoff)
        if snapshot is None:
            raise ForecastNotFound()
        return snapshot

    # Chốt điều kiện chuỗi trước khi đọc cache để retry sai payload vẫn bị từ chối.
    # Gắn một deadline xuyên suốt việc lấy lease, chờ slot CPU, fit, và publish.
    # Request ID từ middleware chỉ dùng để đối chiếu thời gian xử lý, không tham gia khóa snapshot.
    async def put(
        self, shop_id: UUID, cutoff: date, history: Sequence[DailyRevenue], *, request_id: str | None = None
    ) -> tuple[ForecastSnapshot, bool]:
        first = cutoff.toordinal() - len(history)
        if any(point.date.toordinal() != first + index for index, point in enumerate(history)):
            raise ForecastInvalidInput()
        try:
            async with asyncio.timeout(OPERATION_TIMEOUT_SECONDS):
                return await self._put_with_lease(shop_id, cutoff, history, request_id)
        except (TimeoutError, ArithmeticError, LinAlgError) as error:
            raise ForecastUnavailable() from error
        except ValueError as error:
            raise ForecastInvalidInput() from error

    # Kiểm tra lại sau khi lấy lease vì một request khác có thể đã publish giữa hai lần I/O.
    # Nếu quyền ghi hết hạn hoặc chuyển chủ, chỉ chấp nhận snapshot đã được công bố.
    # Dọn lease trong finally để lần retry tiếp tục được cả khi fit hoặc publish lỗi.
    async def _put_with_lease(
        self, shop_id: UUID, cutoff: date, history: Sequence[DailyRevenue], request_id: str | None
    ) -> tuple[ForecastSnapshot, bool]:
        existing = await self._store.get(shop_id, cutoff)
        if existing is not None:
            return existing, False

        token = uuid4().hex
        if not await self._store.acquire(shop_id, cutoff, token):
            existing = await self._store.get(shop_id, cutoff)
            if existing is not None:
                return existing, False
            raise ForecastInProgress()

        try:
            existing = await self._store.get(shop_id, cutoff)
            if existing is not None:
                return existing, False
            # Đo cả thời gian chờ slot và fit/backtest. Log chỉ mang ID và thời lượng của bước đã xong.
            fit_started = perf_counter()
            result = await self._fit(cutoff, history)
            logger.info(
                "Forecast fit and backtest completed",
                extra={
                    "event": "forecast.fit.completed",
                    "request_id": request_id,
                    "duration_ms": round((perf_counter() - fit_started) * 1000, 3),
                },
            )
            snapshot = make_snapshot(shop_id, result, history)
            # Tách phép đo publish khỏi tạo snapshot và chỉ ghi nhận khi adapter xác nhận đã ghi.
            publish_started = perf_counter()
            if await self._store.publish(snapshot, token):
                logger.info(
                    "Forecast snapshot published",
                    extra={
                        "event": "forecast.publish.completed",
                        "request_id": request_id,
                        "duration_ms": round((perf_counter() - publish_started) * 1000, 3),
                    },
                )
                return snapshot, True
            existing = await self._store.get(shop_id, cutoff)
            if existing is not None:
                return existing, False
            raise ForecastInProgress()
        finally:
            # Lease có TTL độc lập nên lỗi dọn dẹp không che kết quả hoặc lỗi chính.
            with suppress(ForecastUnavailable):
                await self._store.release(shop_id, cutoff, token)

    # Giữ slot tới khi thread thực sự kết thúc, kể cả khi deadline HTTP đã ngắt chờ.
    # Nếu trả slot khi request timeout, nhiều request sau có thể xếp thêm job CPU vô giới hạn.
    async def _fit(self, cutoff: date, history: Sequence[DailyRevenue]) -> ForecastResult:
        await self._fit_slots.acquire()
        task = asyncio.create_task(asyncio.to_thread(generate_forecast, cutoff, history))
        task.add_done_callback(self._free_fit_slot)
        return await asyncio.shield(task)

    # Thu lỗi của job chạy quá deadline để event loop không báo exception không được đọc.
    def _free_fit_slot(self, task: asyncio.Task[ForecastResult]) -> None:
        self._fit_slots.release()
        if not task.cancelled():
            task.exception()

"""Khởi tạo và đóng tài nguyên dùng chung theo vòng đời FastAPI application.

Production fail-fast khi thiếu PostgreSQL, Redis, service token hoặc OpenAI key;
memory adapter chỉ hoạt động khi `AI_RUNTIME_MODE=memory` được cấu hình rõ.
"""

from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager

import httpx
from fastapi import FastAPI

from app.core.config import Settings, get_settings
from app.core.logging import configure_logging
from app.modules.image_optimization.infrastructure.messaging.in_memory_publisher import InMemoryOptimizationEventPublisher
from app.modules.image_optimization.infrastructure.persistence.in_memory_repository import InMemoryImageOptimizationJobRepository
from app.modules.product_content.application.ports import ProductDescriptionProvider, ProductNameProvider
from app.modules.product_content.infrastructure.cache.memory_cache import MemoryResultCache
from app.modules.product_content.infrastructure.providers.provider_factory import build_product_content_providers
from app.modules.product_content.infrastructure.providers.unavailable_provider import UnavailableProductContentProvider
from app.modules.product_content.infrastructure.rate_limiting.memory_rate_limiter import MemoryRateLimiter
from app.modules.ranking.infrastructure.registry.model_registry import build_ranking_model
from app.modules.revenue_forecast.application.snapshot_service import ForecastSnapshotService
from app.modules.revenue_forecast.infrastructure.redis_snapshots import RedisForecastSnapshotStore
from app.modules.search_ranking.image_embedding.application.service import SearchImageEmbeddingService
from app.modules.search_ranking.image_embedding.infrastructure.onnx_provider import build_search_image_embedding_provider
from app.modules.search_ranking.infrastructure.query_embedding_provider import build_search_query_embedding_provider
from app.modules.search_ranking.infrastructure.registry import build_search_reranker
from app.shared.infrastructure.redis import RedisRateLimiter, RedisResultCache


# Kiểm tra cấu hình trước khi mở socket để production không chạy ở trạng thái fail-open.
def validate_runtime_settings(settings: Settings) -> None:
    """Raise lỗi không chứa secret khi runtime service thiếu dependency bắt buộc."""

    if settings.node_env == "production" and settings.ai_runtime_mode != "service":
        raise RuntimeError("Production AI Service requires AI_RUNTIME_MODE=service")
    if settings.ai_runtime_mode == "memory":
        return
    missing: list[str] = []
    if not settings.database_url:
        missing.append("DATABASE_URL")
    if not settings.redis_url:
        missing.append("REDIS_URL")
    if not settings.internal_service_token or not settings.internal_service_token.get_secret_value():
        missing.append("INTERNAL_SERVICE_TOKEN")
    if not settings.openai_api_key or not settings.openai_api_key.get_secret_value():
        missing.append("OPENAI_API_KEY")
    if settings.ai_image_optimization_enabled and not settings.ai_image_background_encryption_key:
        missing.append("AI_IMAGE_BACKGROUND_ENCRYPTION_KEY")
    if missing:
        raise RuntimeError(f"AI Service runtime configuration is incomplete: {', '.join(missing)}")


# Mở connection pool một lần và gắn adapter phù hợp vào application state.
@asynccontextmanager
async def application_lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Đóng HTTP, Redis và database pool khi process shutdown."""

    configure_logging()
    settings = get_settings()
    validate_runtime_settings(settings)
    async with AsyncExitStack() as resources:
        # Callback được đăng ký ngay sau mỗi lần acquire để startup lỗi giữa chừng vẫn giải phóng tài nguyên trước đó.
        limits = httpx.Limits(max_connections=50, max_keepalive_connections=20)
        http_client = httpx.AsyncClient(limits=limits, timeout=httpx.Timeout(30.0, connect=5.0))
        resources.push_async_callback(http_client.aclose)
        application.state.http_client = http_client
        application.state.ai_runtime_mode = settings.ai_runtime_mode
        name_provider: ProductNameProvider
        description_provider: ProductDescriptionProvider
        if settings.ai_runtime_mode == "memory" and (
            settings.openai_api_key is None or not settings.openai_api_key.get_secret_value()
        ):
            # Cho phép AI HTTP boot cho ranking/health; content endpoint sẽ trả lỗi cấu hình, không tạo dữ liệu giả.
            unavailable_provider = UnavailableProductContentProvider()
            name_provider = unavailable_provider
            description_provider = unavailable_provider
        else:
            name_provider, description_provider = build_product_content_providers(settings)
        application.state.product_name_provider = name_provider
        application.state.product_description_provider = description_provider
        application.state.ranking_model = build_ranking_model(settings)
        application.state.search_reranker = build_search_reranker(settings)
        search_embedding_provider = build_search_query_embedding_provider(settings)
        application.state.search_query_embedding_provider = search_embedding_provider
        application.state.revenue_forecast = None
        if search_embedding_provider is not None:
            resources.push_async_callback(search_embedding_provider.aclose)
        # Artifact ảnh là tùy chọn; lỗi/thiếu model chỉ để image-indexing unavailable và không làm text search dừng.
        image_embedding_provider = build_search_image_embedding_provider(settings)
        application.state.search_image_embedding_service = (
            SearchImageEmbeddingService(
                image_embedding_provider,
                settings.image_search_max_bytes,
                settings.image_search_max_pixels,
                metrics=application.state.metrics,
            )
            if image_embedding_provider is not None
            else None
        )

        if settings.ai_runtime_mode == "memory":
            application.state.result_cache = MemoryResultCache()
            application.state.rate_limiter = MemoryRateLimiter()
            application.state.image_optimization_repository = InMemoryImageOptimizationJobRepository()
            application.state.image_optimization_publisher = InMemoryOptimizationEventPublisher()
        else:
            from redis.asyncio import Redis
            from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

            if settings.database_url is None or settings.redis_url is None:
                raise RuntimeError("Validated service runtime is missing database or Redis configuration")
            engine = create_async_engine(settings.database_url, pool_pre_ping=True)
            resources.push_async_callback(engine.dispose)
            application.state.image_database_engine = engine
            redis_client = Redis.from_url(settings.redis_url, decode_responses=True)
            resources.push_async_callback(redis_client.aclose)
            application.state.redis_client = redis_client
            await redis_client.ping()
            application.state.revenue_forecast = ForecastSnapshotService(RedisForecastSnapshotStore(redis_client))
            application.state.image_session_factory = async_sessionmaker(engine, expire_on_commit=False)
            application.state.result_cache = RedisResultCache(redis_client)
            application.state.rate_limiter = RedisRateLimiter(redis_client)

        yield

"""Đọc và chuẩn hóa cấu hình môi trường cho AI Service, không tạo network client."""

from functools import lru_cache
from typing import Annotated, Literal
from uuid import UUID

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


# Tập trung config giúp local, Docker và production dùng cùng tên biến mà không hard-code secret.
class Settings(BaseSettings):
    """Cấu hình runtime được đọc từ biến môi trường và file `.env` local."""

    app_name: str = "ai-service"
    port: int = 3009
    node_env: Literal["development", "test", "production"] = "development"
    ai_runtime_mode: Literal["memory", "service"] = "service"

    openai_api_key: SecretStr | None = None
    openai_model: str = "gpt-4.1-mini"
    openai_image_model: str = "gpt-image-2"
    openai_timeout_seconds: float = 20.0
    openai_image_timeout_seconds: float = 120.0
    openai_image_quality: Literal["low", "medium", "high"] = "medium"
    # Hồ sơ preview và final được cấu hình riêng để không phải sửa code khi điều chỉnh chi phí/latency.
    ai_image_preview_quality: Literal["low", "medium", "high"] = "low"
    # Preview lifestyle phải đủ chi tiết để seller đánh giá việc giữ nguyên sản phẩm; ảnh final vẫn tạo 1024x1024.
    ai_image_preview_size: Literal["256x256", "512x512", "1024x1024", "1536x1024", "1024x1536"] = "1024x1024"
    ai_image_preview_format: Literal["jpeg", "png", "webp"] = "jpeg"
    ai_image_preview_compression: int = 65
    ai_image_preview_max_dimension: int = 768
    ai_image_preview_input_fidelity: Literal["low", "high"] = "high"
    # Lifestyle cần đủ thời gian cho provider hoàn tất ảnh; timeout không phải SLA hiển thị cho seller.
    ai_image_preview_timeout_seconds: float = 120.0
    ai_image_final_quality: Literal["low", "medium", "high"] = "medium"
    ai_image_final_size: Literal["256x256", "512x512", "1024x1024", "1536x1024", "1024x1536"] = "1024x1024"
    ai_image_final_format: Literal["jpeg", "png", "webp"] = "jpeg"
    ai_image_final_compression: int = 85
    ai_image_final_max_dimension: int = 1024
    ai_image_final_input_fidelity: Literal["low", "high"] = "high"
    ai_image_final_timeout_seconds: float = 120.0
    openai_image_output_hosts: str = "oaidalleapiprodscus.blob.core.windows.net,cdn.openai.com"
    llm_provider: str = "openai"
    product_name_provider: Literal["openai"] = "openai"
    product_description_provider: Literal["openai"] = "openai"
    white_background_provider: Literal["rembg"] = "rembg"
    lifestyle_background_provider: Literal["openai"] = "openai"

    ai_max_images: int = 3
    ai_max_text_chars: int = 6000
    ai_cache_ttl_seconds: int = 600
    ai_rate_limit_requests: int = 5
    ai_rate_limit_window_seconds: int = 600

    media_public_cdn_url: str = ""
    redis_url: str | None = None

    required_permission: str = "seller.ai.product_content.generate"
    ai_image_optimization_enabled: bool = True
    ai_image_max_products_per_request: int = 10
    ai_image_rate_limit_requests: int = 3
    ai_image_rate_limit_window_seconds: int = 3600
    # Ngoại lệ do vận hành cấu hình theo user UUID, không nhận giới hạn do browser gửi.
    ai_image_rate_limit_overrides: dict[UUID, Annotated[int, Field(ge=1, le=100)]] = Field(default_factory=dict)
    ai_image_max_retry_attempts: int = 3
    ai_image_job_lease_seconds: int = 300
    ai_image_review_retention_days: int = 30
    ai_image_max_dimension: int = 2048
    ai_image_webp_quality: int = 88
    ai_image_worker_concurrency: int = 2
    ai_image_provider_max_concurrency: int = 2
    ai_image_outbox_poll_interval_ms: int = 250
    ai_image_kafka_poll_timeout_ms: int = 250
    ai_image_outbox_max_attempts: int = 8
    ai_image_lifestyle_max_dimension: int = 1536
    ai_image_lifestyle_jpeg_quality: int = 88
    ai_image_generated_max_bytes: int = 20_000_000
    ai_image_background_encryption_key: SecretStr | None = None
    database_url: str | None = None
    kafka_bootstrap_servers: str = "localhost:29092"
    kafka_image_optimization_topic: str = "ai.image-optimization.requested.v1"
    kafka_image_optimization_dlq_topic: str = "ai.image-optimization.dlq.v1"
    kafka_consumer_group: str = "ai-service.image-optimization-worker.v1"
    embedding_provider: str = "openai"
    embedding_model: str = "text-embedding-3-small"
    embedding_model_version: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536
    embedding_timeout_seconds: float = 30.0
    embedding_max_retry_attempts: int = 5
    # Chỉ giữ generated vector ngắn hạn để Kafka redelivery không gọi provider lại; không biến Redis thành vector store.
    embedding_result_cache_ttl_seconds: int = 600
    embedding_requested_topic: str = "recommendation.product-embedding.requested.v1"
    embedding_generated_topic: str = "recommendation.product-embedding.generated.v1"
    embedding_dlq_topic: str = "recommendation.product-embedding.dlq.v1"
    embedding_consumer_group: str = "ai-service.embedding-worker.v1"
    media_service_url: str = "http://localhost:3004"
    product_service_url: str = "http://localhost:3008"
    recommendation_service_url: str = "http://localhost:3006"
    internal_service_token: SecretStr | None = None
    ranking_model_path: str | None = None
    ranking_model_version: str = "ranking-lambdarank-v2"
    ranking_max_items: int = 300
    ranking_max_features: int = 64
    ranking_expected_features: int = 9
    search_reranker_model_path: str | None = None
    search_reranker_tokenizer_path: str | None = None
    search_reranker_model_version: str = Field(default="search-reranker-v1", min_length=1, max_length=80)
    search_reranker_max_items: int = Field(default=100, ge=1, le=100)
    search_reranker_max_product_chars: int = Field(default=2400, ge=100, le=10_000)
    search_reranker_max_sequence_length: int = Field(default=384, ge=64, le=512)
    search_reranker_intra_op_threads: int = Field(default=2, ge=1, le=8)
    search_query_embedding_timeout_seconds: float = Field(default=4.0, gt=0, le=10)
    search_query_embedding_cache_ttl_seconds: int = Field(default=600, ge=0, le=3600)
    # Ảnh catalog dùng PE-Core tự host; thiếu artifact chỉ tắt image indexing, không chặn text search.
    image_search_model_path: str | None = None
    image_search_model_version: str = "pe-core-s16-384-r255fa76e"
    image_search_dimensions: int = Field(default=512, ge=512, le=512)
    image_search_image_size: int = Field(default=384, ge=384, le=384)
    image_search_max_bytes: int = Field(default=8 * 1024 * 1024, ge=1, le=8 * 1024 * 1024)
    image_search_max_pixels: int = Field(default=20_000_000, ge=1_000_000, le=20_000_000)
    image_search_intra_op_threads: int = Field(default=2, ge=1, le=8)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Production luôn dùng quota cố định để biến môi trường cũ không thể vô tình nới giới hạn.
    @property
    def effective_ai_image_rate_limit(self) -> tuple[int, int]:
        """Trả về số lượt và cửa sổ quota hiệu lực cho image optimization."""

        if self.node_env == "production":
            return 2, 86_400
        return self.ai_image_rate_limit_requests, self.ai_image_rate_limit_window_seconds

    # Chọn quota theo identity Gateway đã xác thực và giữ cùng cửa sổ đếm cho mọi seller.
    # Chỉ production áp dụng ngoại lệ; thiếu hoặc sai UUID luôn dùng giới hạn mặc định.
    def image_rate_limit_for_owner(self, owner_id: str | None) -> tuple[int, int]:
        """Trả quota riêng của owner mà không xóa lịch sử lượt đã sử dụng."""

        limit, window = self.effective_ai_image_rate_limit
        if self.node_env != "production" or not owner_id:
            return limit, window
        try:
            owner_uuid = UUID(owner_id)
        except ValueError:
            return limit, window
        # Lookup chính xác UUID để ngoại lệ không lan sang tài khoản khác có cùng email hiển thị.
        return self.ai_image_rate_limit_overrides.get(owner_uuid, limit), window


# Cache object Settings để dependency dùng chung config nhưng không tạo client hay gọi mạng khi import.
@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Đọc settings một lần, không tạo client hoặc thực hiện network call."""

    return Settings()

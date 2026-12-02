"""Kiểm tra quota image optimization theo từng môi trường triển khai."""

from uuid import UUID

import pytest
from pydantic import ValidationError

from app.core.config.settings import Settings


# Production phải giữ đúng hai lượt trong cửa sổ 24 giờ dù env local còn giá trị cũ.
def test_production_uses_fixed_daily_image_optimization_quota() -> None:
    settings = Settings(
        node_env="production",
        ai_image_rate_limit_requests=99,
        ai_image_rate_limit_window_seconds=60,
    )

    assert settings.effective_ai_image_rate_limit == (2, 86_400)


# Development và test vẫn cho phép dùng quota cấu hình riêng để thuận tiện kiểm thử.
def test_non_production_uses_configured_image_optimization_quota() -> None:
    settings = Settings(
        node_env="development",
        ai_image_rate_limit_requests=3,
        ai_image_rate_limit_window_seconds=3600,
    )

    assert settings.effective_ai_image_rate_limit == (3, 3600)


# Ngoại lệ chỉ có hiệu lực cho đúng UUID, còn tài khoản khác và context sai giữ quota mặc định.
def test_owner_override_does_not_change_other_accounts() -> None:
    owner = UUID("11111111-1111-4111-8111-111111111111")
    settings = Settings(node_env="production", ai_image_rate_limit_overrides={owner: 10})

    assert settings.image_rate_limit_for_owner(str(owner)) == (10, 86_400)
    assert settings.image_rate_limit_for_owner("22222222-2222-4222-8222-222222222222") == (2, 86_400)
    assert settings.image_rate_limit_for_owner(None) == (2, 86_400)
    assert settings.image_rate_limit_for_owner("invalid") == (2, 86_400)


# Development giữ cấu hình local, không áp dụng ngoại lệ vận hành dành cho production.
def test_owner_override_is_production_only() -> None:
    owner = UUID("11111111-1111-4111-8111-111111111111")
    settings = Settings(node_env="test", ai_image_rate_limit_overrides={owner: 10})

    assert settings.image_rate_limit_for_owner(str(owner)) == (3, 3600)


# Chặn quota không hợp lệ khi khởi động để tránh vô tình mở giới hạn ngoài kiểm soát.
@pytest.mark.parametrize("limit", [0, -1, 101])
def test_invalid_owner_override_is_rejected(limit: int) -> None:
    with pytest.raises(ValidationError):
        Settings(ai_image_rate_limit_overrides={UUID("11111111-1111-4111-8111-111111111111"): limit})

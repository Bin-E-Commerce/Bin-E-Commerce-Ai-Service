"""Xác thực service token cho HTTP nội bộ, không dùng danh tính từ người dùng cuối."""

from hmac import compare_digest
from typing import Annotated

from fastapi import Depends, Header

from app.core.config import Settings, get_settings
from app.core.errors import AuthenticationError, ConfigurationError


# So sánh token ở dạng byte để mọi header sai, kể cả ký tự ngoài ASCII, đều bị từ chối.
def require_internal_token(
    settings: Annotated[Settings, Depends(get_settings)],
    token: Annotated[str | None, Header(alias="x-internal-service-token")] = None,
) -> None:
    expected = settings.internal_service_token.get_secret_value() if settings.internal_service_token else ""
    if not expected:
        raise ConfigurationError()
    if not token or not compare_digest(token.encode(), expected.encode()):
        raise AuthenticationError()

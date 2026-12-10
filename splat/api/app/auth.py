import secrets
from fastapi import Header, HTTPException, Query, status

from app.config import get_settings


def verify_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    api_key: str | None = Query(default=None),
) -> str:
    """Validate service-to-service API key from header (or query param for SSE/viewer)."""
    settings = get_settings()
    provided = x_api_key or api_key
    if not provided or not secrets.compare_digest(provided, settings.api_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
        )
    return provided

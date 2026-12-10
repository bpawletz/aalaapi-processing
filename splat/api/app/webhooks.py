import hashlib
import hmac
import json
import logging
from typing import Any
import httpx

from app.config import get_settings

logger = logging.getLogger(__name__)


def sign_payload(body: bytes, secret: str) -> str:
    digest = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


async def deliver_webhook(
    webhook_url: str | None,
    event_type: str,
    data: dict[str, Any],
    timeout_s: float = 10.0,
) -> bool:
    if not webhook_url:
        return False

    settings = get_settings()
    payload = {"event": event_type, "data": data}
    body = json.dumps(payload, default=str).encode("utf-8")
    signature = sign_payload(body, settings.webhook_secret)
    headers = {
        "Content-Type": "application/json",
        "X-Splat-Event": event_type,
        "X-Splat-Signature": signature,
    }

    try:
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            resp = await client.post(webhook_url, content=body, headers=headers)
            resp.raise_for_status()
        return True
    except Exception as exc:
        logger.warning("Webhook delivery to %s failed: %s", webhook_url, exc)
        return False

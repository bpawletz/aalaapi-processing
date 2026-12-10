import json
from typing import Any
from celery import Celery
import redis.asyncio as aioredis

from app.config import get_settings


def event_channel(task_id: str) -> str:
    return f"splat:task:{task_id}:events"


class TaskQueue:
    def __init__(self, redis_url: str) -> None:
        self.redis_url = redis_url
        self.celery = Celery("splat_api", broker=redis_url, backend=redis_url)

    def enqueue_splat_task(self, payload: dict[str, Any]) -> str:
        result = self.celery.send_task(
            "worker.tasks.run_splat_pipeline",
            kwargs={"payload": payload},
            queue="gpu",
        )
        return str(result.id)

    def revoke_task(self, celery_task_id: str) -> None:
        self.celery.control.revoke(celery_task_id, terminate=True, signal="SIGTERM")

    async def publish_event(self, task_id: str, event: dict[str, Any]) -> None:
        client = aioredis.from_url(self.redis_url, decode_responses=True)
        try:
            await client.publish(event_channel(task_id), json.dumps(event))
        finally:
            await client.aclose()


_queue_instance: TaskQueue | None = None


def get_queue() -> TaskQueue:
    global _queue_instance
    if _queue_instance is None:
        settings = get_settings()
        _queue_instance = TaskQueue(settings.redis_url)
    return _queue_instance

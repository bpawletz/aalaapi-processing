"""Optional Cloud GPU Idle Auto-Shutdown Watchdog (Issue bpawletz/Aalaapi-Sky#363).

When IDLE_SHUTDOWN_MINUTES > 0 on an ephemeral Vast.ai or RunPod GPU pod, this
lightweight daemon thread monitors active Celery tasks and stops the pod cleanly
after the worker remains idle past the configured timeout.
"""

from __future__ import annotations

import logging
import os
import subprocess
import threading
import time
from typing import Callable

logger = logging.getLogger("splat_worker.idle_watchdog")


def trigger_cloud_pod_shutdown(
    *,
    env: dict[str, str] | None = None,
    http_post: Callable | None = None,
    http_put: Callable | None = None,
) -> dict[str, object]:
    """Execute the configured cloud shutdown action (RunPod, Vast.ai, or custom command)."""
    cfg = env if env is not None else os.environ

    custom_cmd = str(cfg.get("IDLE_SHUTDOWN_CMD", "")).strip()
    if custom_cmd:
        logger.warning("[idle-watchdog] Executing IDLE_SHUTDOWN_CMD...")
        res = subprocess.run(custom_cmd, shell=True, check=False)
        return {"ok": res.returncode == 0, "provider": "custom_cmd", "returncode": res.returncode}

    runpod_key = str(cfg.get("RUNPOD_API_KEY", "")).strip()
    runpod_pod = str(cfg.get("RUNPOD_POD_ID", "")).strip()
    if runpod_key and runpod_pod:
        url = f"https://api.runpod.io/graphql?api_key={runpod_key}"
        payload = {
            "query": "mutation StopPod($input: PodStopInput!) { podStop(input: $input) { id desiredStatus } }",
            "variables": {"input": {"podId": runpod_pod}},
        }
        if http_post is not None:
            post_fn = http_post
        else:
            import httpx
            post_fn = httpx.post
        resp = post_fn(url, json=payload, headers={"Authorization": f"Bearer {runpod_key}"}, timeout=15.0)
        ok = 200 <= getattr(resp, "status_code", 0) < 300
        logger.warning("[idle-watchdog] RunPod podStop(%s) -> HTTP %s", runpod_pod, getattr(resp, "status_code", 0))
        return {"ok": ok, "provider": "runpod", "pod_id": runpod_pod, "status_code": getattr(resp, "status_code", 0)}

    vast_key = str(cfg.get("VAST_API_KEY", "")).strip()
    vast_id = str(cfg.get("VAST_INSTANCE_ID", "") or cfg.get("VAST_CONTAINERLABEL", "")).strip()
    if vast_key and vast_id:
        url = f"https://console.vast.ai/api/v0/instances/{vast_id}/"
        if http_put is not None:
            put_fn = http_put
        else:
            import httpx
            put_fn = httpx.put
        resp = put_fn(url, json={"state": "stopped"}, headers={"Authorization": f"Bearer {vast_key}"}, timeout=15.0)
        ok = 200 <= getattr(resp, "status_code", 0) < 300
        logger.warning("[idle-watchdog] Vast.ai stop(%s) -> HTTP %s", vast_id, getattr(resp, "status_code", 0))
        return {"ok": ok, "provider": "vastai", "instance_id": vast_id, "status_code": getattr(resp, "status_code", 0)}

    logger.info("[idle-watchdog] Idle timeout reached but no RUNPOD/VAST/IDLE_SHUTDOWN_CMD configured.")
    return {"ok": False, "provider": "none", "reason": "no_shutdown_target_configured"}


class IdleShutdownWatchdog:
    """Tracks active jobs and triggers cloud pod shutdown after idle_minutes of inactivity."""

    def __init__(
        self,
        idle_minutes: float | None = None,
        check_interval_seconds: float = 30.0,
        shutdown_fn: Callable[[], dict[str, object]] | None = None,
    ) -> None:
        raw_mins = idle_minutes if idle_minutes is not None else float(os.getenv("IDLE_SHUTDOWN_MINUTES", "0") or "0")
        self.idle_seconds = max(0.0, float(raw_mins) * 60.0)
        self.check_interval_seconds = max(0.1, float(check_interval_seconds))
        self.shutdown_fn = shutdown_fn or trigger_cloud_pod_shutdown
        self._lock = threading.Lock()
        self._active_tasks = 0
        self._last_activity = time.monotonic()
        self._triggered = False
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def mark_task_started(self) -> None:
        with self._lock:
            self._active_tasks += 1
            self._last_activity = time.monotonic()

    def mark_task_finished(self) -> None:
        with self._lock:
            self._active_tasks = max(0, self._active_tasks - 1)
            self._last_activity = time.monotonic()

    def check_once(self, now: float | None = None) -> bool:
        if self.idle_seconds <= 0:
            return False
        current = now if now is not None else time.monotonic()
        with self._lock:
            if self._triggered or self._active_tasks > 0:
                return False
            elapsed = current - self._last_activity
            if elapsed < self.idle_seconds:
                return False
            self._triggered = True
        try:
            self.shutdown_fn()
        except Exception as exc:  # pragma: no cover
            logger.exception("[idle-watchdog] Shutdown hook raised error: %s", exc)
        return True

    def start(self) -> None:
        if self.idle_seconds <= 0 or self._thread is not None:
            return

        def _loop() -> None:
            logger.info("[idle-watchdog] Active (timeout=%.1f min)", self.idle_seconds / 60.0)
            while not self._stop_event.wait(self.check_interval_seconds):
                if self.check_once():
                    break

        self._thread = threading.Thread(target=_loop, name="splat-idle-watchdog", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()

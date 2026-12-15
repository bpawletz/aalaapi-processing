from types import SimpleNamespace
import time

from worker.idle_watchdog import IdleShutdownWatchdog, trigger_cloud_pod_shutdown


def test_watchdog_triggers_only_when_idle_and_no_active_tasks():
    triggered = []
    wd = IdleShutdownWatchdog(idle_minutes=0.05, shutdown_fn=lambda: triggered.append(True) or {"ok": True})
    t0 = time.monotonic()
    wd._last_activity = t0

    # Active task prevents shutdown even after timeout
    wd.mark_task_started()
    assert wd.check_once(now=t0 + 60.0) is False
    assert len(triggered) == 0

    # Finishing task resets activity timer
    wd.mark_task_finished()
    t1 = wd._last_activity
    assert wd.check_once(now=t1 + 1.0) is False
    assert wd.check_once(now=t1 + 5.0) is True
    assert len(triggered) == 1
    # Must not trigger twice
    assert wd.check_once(now=t1 + 10.0) is False


def test_trigger_cloud_pod_shutdown_runpod_and_vastai():
    calls = []

    def fake_post(url, json=None, headers=None, timeout=None):
        calls.append(("POST", url, json))
        return SimpleNamespace(status_code=200)

    def fake_put(url, json=None, headers=None, timeout=None):
        calls.append(("PUT", url, json))
        return SimpleNamespace(status_code=200)

    rp = trigger_cloud_pod_shutdown(
        env={"RUNPOD_API_KEY": "rp_test", "RUNPOD_POD_ID": "pod123"},
        http_post=fake_post,
    )
    assert rp["ok"] is True
    assert rp["provider"] == "runpod"
    assert calls[0][0] == "POST"
    assert "podStop" in calls[0][2]["query"]

    va = trigger_cloud_pod_shutdown(
        env={"VAST_API_KEY": "vast_test", "VAST_INSTANCE_ID": "998877"},
        http_put=fake_put,
    )
    assert va["ok"] is True
    assert va["provider"] == "vastai"
    assert calls[1][0] == "PUT"
    assert calls[1][2] == {"state": "stopped"}

# FORK-FILE long-job-completion-wake
"""A background job wakes its conversation when it ends, however long it ran and whatever starts right after it."""

from __future__ import annotations

import asyncio
import logging
import time

import pytest

import terminal_backends.process_registry as registry_module
from gateway.run_notifications import GatewayNotificationsMixin
from terminal_backends.process_registry import FINISHED_TTL_SECONDS, MAX_PROCESSES, ProcessRegistry, ProcessSession


class _Runner(GatewayNotificationsMixin):
    """The real watcher; what it hands to delivery is recorded."""

    def __init__(self):
        self.delivered: list[str] = []

    def _load_background_notifications_mode(self):
        return "off"  # only the agent's own notice counts here, never the plain chat message

    async def _launching_turn_active(self, platform_name, watcher):
        return False

    async def _enqueue_process_completion_notification(self, synth_text, evt):
        self.delivered.append(evt["session_id"])
        return True


@pytest.fixture
def registry(monkeypatch):
    registry = ProcessRegistry()
    monkeypatch.setattr(registry_module, "process_registry", registry)
    monkeypatch.setattr(registry, "_write_checkpoint", lambda: None)
    return registry


def _job(registry, sid="proc_job", *, ran=0.0, **fields):
    job = ProcessSession(id=sid, command="job", task_id="t", started_at=time.time() - ran,
                         notify_on_complete=True, **fields)
    registry._running[job.id] = job
    return job


def _start_another(registry, sid="proc_next"):
    registry._track_started(ProcessSession(id=sid, command="next", task_id="t", started_at=time.time()),
                            lambda _session: None, "test-reader")


def _watch(registry, job, between_polls):
    """Watch *job*, and run *between_polls* once, after a poll that saw it running."""
    runner, seen = _Runner(), asyncio.Event()
    get = registry.get

    def polled(session_id):
        seen.set()
        return get(session_id)

    async def main():
        registry.get = polled
        watcher = asyncio.create_task(runner._watch_process(
            {"session_id": job.id, "check_interval": 0, "notify_on_complete": True, "platform": "local", "chat_id": "c"}))
        await seen.wait()
        registry.get = get
        between_polls()
        await asyncio.wait_for(watcher, 10)

    asyncio.run(main())
    return runner.delivered


@pytest.mark.parametrize("ran", [FINISHED_TTL_SECONDS - 100, FINISHED_TTL_SECONDS + 1])
def test_a_job_that_starts_right_after_the_end_does_not_cost_the_wake(registry, ran):
    job = _job(registry, ran=ran)

    def end_and_start_another():
        registry._finish_exited(job, 0)
        _start_another(registry)

    assert _watch(registry, job, end_and_start_another) == [job.id]


def test_a_finished_job_is_kept_for_the_retention_time_after_its_end(registry):
    job = _job(registry, ran=FINISHED_TTL_SECONDS + 1)
    registry._finish_exited(job, 0)
    _start_another(registry, "proc_soon")
    assert registry.get(job.id) is job

    job.exited_at -= FINISHED_TTL_SECONDS + 1
    _start_another(registry, "proc_later")
    assert registry.get(job.id) is None


@pytest.mark.parametrize("read", [False, True])
def test_a_job_dropped_for_capacity_is_delivered_unless_its_result_was_read(registry, read):
    job = _job(registry, ran=60)

    def end_and_fill_the_registry():
        registry._finish_exited(job, 0)
        if read:
            assert registry.read_log(job.id)["status"] == "exited"
        for i in range(MAX_PROCESSES):
            _start_another(registry, f"proc_other_{i}")
        assert registry.get(job.id) is None

    assert _watch(registry, job, end_and_fill_the_registry) == ([] if read else [job.id])


def test_a_recovered_job_with_no_collected_exit_is_named_in_a_warning_and_not_reported_as_finished(
        registry, monkeypatch, caplog):
    job = _job(registry, ran=60, pid=4242, detached=True, pid_scope="host")
    fate = ["running"]
    monkeypatch.setattr(registry, "_detached_host_fate", lambda *_args: fate[0])

    with caplog.at_level(logging.WARNING, logger="gateway.run"):
        assert _watch(registry, job, lambda: fate.__setitem__(0, "gone")) == []
    assert [r.levelname for r in caplog.records if job.id in r.getMessage()] == ["WARNING"]

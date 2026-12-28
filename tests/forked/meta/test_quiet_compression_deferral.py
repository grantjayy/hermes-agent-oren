# FORK-FILE quiet-compression-deferral
import asyncio
from unittest.mock import MagicMock

import pytest

from agent.compaction.persistence.locks import CompressionCommitFence
from gateway import run
from tests.gateway.test_session_hygiene_turnhold_adoption import (
    _build_runner, _CaptureAdapter, _drain_deferred, _make_event,
)


@pytest.mark.asyncio
async def test_deferral_is_logged_not_sent(caplog: pytest.LogCaptureFixture) -> None:
    adapter = _CaptureAdapter()
    runner = _build_runner(run, adapter, MagicMock())
    source = _make_event().source
    entry = runner.session_store.get_or_create_session(source)
    future = asyncio.get_running_loop().create_future()
    attempt = runner._HygieneAttempt(MagicMock(), {}, CompressionCommitFence(), future)
    try:
        with caplog.at_level("INFO", logger="gateway.run"), pytest.raises(run.HygieneTurnHoldExceeded):
            await runner._hmwa_hygiene_on_turn_hold(
                attempt, None, entry, entry.session_key, source, run.HygieneTurnHoldExceeded()
            )
    finally:
        future.set_result(None)
        await _drain_deferred(runner)
    assert "proceeding without compression" in caplog.text
    assert not adapter.sent
    await runner._hmwa_hygiene_notify(source, {}, "Compression failed", "failure")
    assert [item["content"] for item in adapter.sent] == ["Compression failed"]

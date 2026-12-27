# FORK-FILE gateway-short-lock-turns
"""A gateway start shortens the interpreter's lock turns before its background work begins."""

from __future__ import annotations

import asyncio
import sys

import pytest

from gateway import run_bootstrap
from hermes_cli import mcp_startup


class _Started(Exception):
    """Stops the start right after the process setup."""


@pytest.fixture(autouse=True)
def _default_interval():
    before = sys.getswitchinterval()
    sys.setswitchinterval(0.005)
    yield
    sys.setswitchinterval(before)


def test_a_gateway_start_shortens_the_lock_turns_and_discovery_keeps_them(monkeypatch):
    def stop():
        raise _Started

    monkeypatch.setattr(run_bootstrap, "_refuse_profile_run_elsewhere", lambda: None)
    monkeypatch.setattr(run_bootstrap, "_start_gateway_own_process_env", stop)
    with pytest.raises(_Started):
        asyncio.run(run_bootstrap.start_gateway())
    assert sys.getswitchinterval() == pytest.approx(0.0005)
    with mcp_startup._discovery_gil_budget():
        pass
    assert sys.getswitchinterval() == pytest.approx(0.0005)

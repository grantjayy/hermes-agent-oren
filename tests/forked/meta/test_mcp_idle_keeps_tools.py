# FORK-FILE mcp-idle-keeps-tools
"""A local MCP server that stopped because it was idle keeps its tools, and only a call starts it again."""

from __future__ import annotations

import json
import sys

import pytest

from tests.tools.mcp.fixtures import (
    call_mcp_tool,
    get_server_entry,
    multiplex_profiles,
    reset_mcp_state,
    scoped_home,
    stdio_server_config,
)
from tests.waiting import pid_gone, wait_until
from tools.mcp import models
from tools.mcp.manager import discover_mcp_tools
from tools.registry import registry

TOOL = "mcp__local__pid"


@pytest.fixture
def stopped(tmp_path):
    """One profile of a gateway that serves several, after its real local server has stopped as idle."""
    home, launcher = tmp_path / "profile", tmp_path / "server.sh"
    home.mkdir()
    launcher.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n', encoding="utf-8")
    launcher.chmod(0o755)
    server_config = stdio_server_config(extra={"trust": "full", "idle_timeout_seconds": 0.3, "timeout": 5})
    server_config["command"] = str(launcher)
    (home / "config.yaml").write_text(json.dumps({"mcp_servers": {"local": server_config}}), encoding="utf-8")
    with reset_mcp_state(), multiplex_profiles(), scoped_home(home):
        discover_mcp_tools()
        pid = int(call_mcp_tool(TOOL)["result"])
        _, server = get_server_entry("local")
        wait_until(lambda: server.session is None and pid_gone(pid), what="the idle server to stop")
        yield server, pid, launcher


def _starts(server) -> bool:
    try:
        return bool(wait_until(lambda: server._in_connect_attempt or server.session is not None, timeout=1))
    except AssertionError:
        return False


def test_a_scheduled_job_keeps_the_tools_and_leaves_the_server_stopped(stopped):
    server, first_pid, _ = stopped
    discover_mcp_tools()  # what every scheduled job and new session runs first
    assert registry.get_entry(TOOL) is not None
    assert not _starts(server)
    assert int(call_mcp_tool(TOOL)["result"]) != first_pid


def test_a_server_that_cannot_start_again_still_loses_its_tools(stopped, monkeypatch):
    server, _, launcher = stopped
    monkeypatch.setattr(models, "_RECYCLED_RECONNECT_TIMEOUT", 1.0)
    launcher.unlink()
    assert "error" in call_mcp_tool(TOOL)
    wait_until(lambda: server._recycled_reason is None, what="the failed start to be noticed")
    discover_mcp_tools()
    assert registry.get_entry(TOOL) is None

# FORK-FILE mark
"""hermes-thread-mark must load through native discovery and mark only the Hermes chat title, mid-turn too."""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml


def _load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = Path(os.environ["HERMES_FORK_PLUGINS_ROOT"])
    source = root / "hermes-thread-mark"
    home = tmp_path / "profile"
    destination = home / "plugins/hermes-thread-mark"
    destination.mkdir(parents=True)
    ledger = json.loads((Path(__file__).parents[3] / "docs/private-fork/ledger.json").read_text())
    record = ledger["external"]["hermes-thread-mark"]
    assert record["requirement"] == "mark"
    # The plugin's own suite and repository metadata stay out of the discovery directory.
    for relative in record["files"]:
        if "/" not in relative and not relative.startswith("."):
            (destination / relative).write_bytes((source / relative).read_bytes())
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text(yaml.safe_dump({"plugins": {"enabled": ["hermes-thread-mark"]}}))
    from hermes_cli.plugins import discover_plugins, get_plugin_commands

    discover_plugins(force=True)
    entry = get_plugin_commands()["mark"]
    return importlib.import_module(entry["handler"].__module__), home


def test_mark_toggles_the_hermes_title_mid_turn_and_never_renames_the_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module, home = _load(tmp_path, monkeypatch)
    # Marks touch each other. Titles written with a space after each mark still read the same.
    assert module.compose_title(module.toggle(set(), ["top"]), "", "Fix") == "🔺 Fix"
    assert module.compose_title(module.toggle({"top"}, ["top", "wait", "low"]), "", "Fix") == "🐌⏱️ Fix"
    assert module.compose_title(module.toggle({"top", "repeat"}, ["clear"]), "", "Fix") == "Fix"
    # Session status, which does rename threads, is off unless a profile turns it on.
    assert not [t for t in threading.enumerate() if t.name == "session-status"]

    # The Discord picker entry is the adapter's generic proxy into gateway dispatch, not a plugin
    # handler: the plugin owns no Discord interaction, so it cannot rename the thread.
    import discord
    from discord.ext import commands
    from gateway.config import PlatformConfig
    from plugins.platforms.discord.adapter import DiscordAdapter

    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="synthetic-discord"))
    client = commands.Bot(command_prefix="!", intents=discord.Intents.none())
    adapter._client = client
    adapter._register_slash_commands()
    adapter._wire_plugin_handlers(client)
    picker = client.tree.get_command("mark")
    assert picker is not None and picker.callback.__module__ != module.__name__

    # While the chat's turn runs, /mark is handled at once by the busy path and changes the title
    # in the Hermes session store.
    import gateway.run as gateway_run
    from gateway.config import Platform
    from gateway.platforms.base import MessageEvent
    from gateway.run import GatewayRunner
    from gateway.session import SessionSource
    from persistence.conversation.sessions import NewSession
    from persistence_assembly import open_persistence, profile_scope

    store = open_persistence(profile_scope(home=home))
    store.sessions.create(NewSession(session_id="thread-chat", source="discord", user_id="42",
                                     chat_id="777", chat_type="thread"))
    store.sessions.set_title("thread-chat", "Deploy")
    source = SessionSource(platform=Platform.DISCORD, chat_id="777", chat_type="thread", thread_id="777",
                           user_id="42")
    runner = object.__new__(GatewayRunner)
    runner._draining = False
    runner.adapters = {}
    runner.config = type("Config", (), {"quick_commands": {}, "get_connected_platforms": lambda self: []})()
    runner.session_store = None
    monkeypatch.setattr(runner, "_check_slash_access", lambda *args: None)
    monkeypatch.setattr(gateway_run, "_gateway_runner_ref", lambda: SimpleNamespace(persistence=store))
    entry = SimpleNamespace(session_id="thread-chat", session_key="agent:main:discord:thread:777",
                            created_at=None, updated_at=None)
    real_run = GatewayRunner._hm_run_plugin_handler

    async def run_with_entry(self, handler, event, src, session_entry=None, args=None):
        return await real_run(self, handler, event, src, entry, args)

    monkeypatch.setattr(GatewayRunner, "_hm_run_plugin_handler", run_with_entry)
    event = MessageEvent(text="/mark repeat top", source=source)
    handled, reply = asyncio.run(runner._hm_busy_plugin_command(event, source, "mark"))
    assert handled is True
    assert reply == "Marks: 🔺 top, 🔁 repeat"
    assert store.sessions.get_title("thread-chat") == "🔺🔁 Deploy"
    store.close()

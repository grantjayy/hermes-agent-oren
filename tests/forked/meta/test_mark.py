# FORK-FILE mark
"""hermes-thread-mark must mark only the Hermes title through normal command dispatch."""

from __future__ import annotations

import asyncio
import importlib
import json
import os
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
    return entry


def test_mark_targets_only_the_session_title(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    entry = _load(tmp_path, monkeypatch)
    assert entry["busy_policy"] == "dispatch"
    module = importlib.import_module(entry["handler"].__module__)
    assert module.apply_args("Fix", ["top"]) == "🔺 Fix"
    assert module.apply_args("🔺 Fix", ["top", "wait", "low"]) == "🐌 ⏱️ Fix"
    assert module.apply_args("🔺 🔁 Fix", ["clear"]) == "Fix"

    import discord
    from discord.ext import commands
    from gateway.config import PlatformConfig
    from plugins.platforms.discord.adapter import DiscordAdapter

    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="synthetic-discord"))
    client = commands.Bot(command_prefix="!", intents=discord.Intents.none())
    adapter._client = client
    adapter._register_slash_commands()
    registered = client.tree.get_command("mark")
    assert isinstance(registered, discord.app_commands.Command)
    callback = registered.callback
    payload = registered.to_dict(client.tree)
    adapter._wire_plugin_handlers(client)
    command = client.tree.get_command("mark")
    assert isinstance(command, discord.app_commands.Command)
    assert command.callback is callback
    assert command.to_dict(client.tree) == payload
    assert [c.name for c in client.tree.get_commands()].count("mark") == 1

    import gateway.run as gateway_run
    from gateway.config import Platform
    from gateway.platforms.base import MessageEvent
    from gateway.session import SessionSource
    from hermes_cli.plugin_command_dispatch import invoke_plugin_command
    from persistence.conversation.sessions import NewSession
    from persistence.core.identity import SessionId
    from persistence_assembly import open_persistence, profile_scope

    store = open_persistence(profile_scope(home=tmp_path / "profile"))
    runner = SimpleNamespace(persistence=store)
    monkeypatch.setattr(gateway_run, "_gateway_runner_ref", lambda: runner)
    source = SessionSource(platform=Platform.DISCORD, chat_id="1", thread_id="1", chat_type="thread", user_id="42")
    edits = []

    class Thread(discord.Thread):
        __slots__ = ()

        def __init__(self):
            self.id, self.name = 1, "Deploy"

        async def edit(self, **kwargs):
            edits.append(kwargs)
            return self

    async def allow(*_args):
        return True

    async def dispatch(event):
        assert event.text == "/mark top"
        await invoke_plugin_command(entry["handler"], event.text.split()[1], source=event.source,
                                    session_id="chat", session_key="key", platform="discord")

    monkeypatch.setattr(adapter, "_check_slash_authorization", allow)
    monkeypatch.setattr(adapter, "_build_slash_event", lambda _i, text: MessageEvent(text=text, source=source))
    monkeypatch.setattr(adapter, "handle_message", dispatch)
    thread = Thread()
    interaction = SimpleNamespace(
        channel=thread,
        response=SimpleNamespace(defer=lambda **_kw: asyncio.sleep(0)),
        delete_original_response=lambda: asyncio.sleep(0),
    )
    try:
        store.sessions.create(NewSession(
            session_id=SessionId("chat"), source="discord", user_id="42", chat_id="1", chat_type="thread",
        ))
        store.sessions.set_title("chat", "Build")
        asyncio.run(command.callback(interaction, args="top"))
        assert store.sessions.get_title("chat") == "🔺 Build"
        assert thread.name == "Deploy" and not edits
        asyncio.run(invoke_plugin_command(entry["handler"], "clear", source=None, session_id="chat",
                                          session_key="key", platform="local"))
        assert store.sessions.get_title("chat") == "Build"
    finally:
        store.close()

# FORK-FILE kanban-auto-subscribe-delivery-mode
"""New chat auto-subscriptions follow the originating profile's ``kanban.auto_subscribe_delivery_mode``.

Both creators run as a routed gateway would run them: ``kanban_create`` inside the routed profile's
turn scope with the turn's session variables, and ``/kanban create`` through the idle slash dispatch,
which binds the source's profile. The launch profile holds a different value, so a read from the
wrong home fails. Rows land in a real SQLite board, and the real notifier delivers them through
recording transports for the routed Discord and Slack chats.
"""

import asyncio
import json
import logging
import re
from pathlib import Path

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.kanban_watchers_notifier import _KanbanNotification, _notifier_collect
from gateway.profile_routing import parse_profile_routes
from gateway.run import GatewayRunner
from gateway.session import SessionContext, SessionSource, build_session_key
from hermes_cli import kanban_db as kb, kanban_db_connect as kbc, kanban_db_notify as kbn

PROFILE = "yuki"
# The launch (default) profile's own value. Every expectation below differs from it.
LAUNCH_MODE = "notify"
# Factories, not shared instances: inbound routing pins a per-home identity onto the source.
SOURCES = {
    "discord": lambda: SessionSource(platform=Platform.DISCORD, chat_id="post", chat_type="thread",
                                     thread_id="post", user_id="creator", scope_id="guild", guild_id="guild",
                                     parent_chat_id="parent", profile=PROFILE),
    "slack": lambda: SessionSource(platform=Platform.SLACK, chat_id="C1", chat_type="group",
                                   thread_id="1720000000.000100", user_id="U1", scope_id="T1", profile=PROFILE),
}
ROUTES = [
    dict(platform="discord", guild_id="guild", chat_id="parent", profile=PROFILE),
    dict(platform="slack", chat_id="C1", profile=PROFILE),
]
CREATORS = ("tool", "slash")
PLATFORMS = tuple(SOURCES)


class RecordingTransport:
    """A connected bot: records pings, uploads and wake injections instead of reaching a network."""

    def __init__(self):
        self.sent, self.uploads, self.handled = [], [], []

    async def send(self, chat_id, text, **kwargs):
        self.sent.append((chat_id, text))

    async def send_document(self, *, chat_id, file_path, metadata=None):
        self.uploads.append((chat_id, file_path))

    def extract_local_files(self, text):
        return [], text

    async def handle_message(self, event):
        self.handled.append(event)
        event._gateway_accepted = True


@pytest.fixture
def gateway(tmp_path, monkeypatch):
    from agent.secret_scope import set_multiplex_active

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    root = tmp_path / ".hermes"
    (root / "profiles" / PROFILE).mkdir(parents=True)
    (root / "config.yaml").write_text(f"kanban:\n  auto_subscribe_delivery_mode: {LAUNCH_MODE}\n")
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "kanban.db"))
    for name in ("HERMES_KANBAN_TASK", "HERMES_SESSION_KEY", "HERMES_SESSION_ID",
                 "HERMES_SESSION_PLATFORM", "HERMES_SESSION_CHAT_ID"):
        monkeypatch.delenv(name, raising=False)
    runner = GatewayRunner.__new__(GatewayRunner)
    runner.adapters = {Platform.DISCORD: RecordingTransport(), Platform.SLACK: RecordingTransport()}
    runner._profile_adapters = {PROFILE: {}}
    runner._primary_profile_name = "default"
    runner._kanban_notifier_profile = "default"
    runner._kanban_dispatcher_lock_handle = object()
    runner.config = GatewayConfig(multiplex_profiles=True, profile_routes=parse_profile_routes(ROUTES))
    set_multiplex_active(True)
    try:
        yield runner
    finally:
        set_multiplex_active(False)


def _profile_home() -> Path:
    return Path.home() / ".hermes" / "profiles" / PROFILE


def _configure(kanban_yaml: str) -> None:
    (_profile_home() / "config.yaml").write_text(f"kanban:\n{kanban_yaml}" if kanban_yaml else "{}\n")


def _create_with_tool(runner, platform, title, **args):
    from tools import kanban_tools  # registers the real handler
    from tools.registry import registry

    source = SOURCES[platform]()
    context = SessionContext(source=source, connected_platforms=[], home_channels={}, session_key="origin")
    # The agent turn binds the routed profile's scope and the source's session variables.
    with runner._profile_scope_for_source(source):
        tokens = runner._set_session_env(context)
        try:
            result = json.loads(registry.dispatch("kanban_create", {"title": title, "assignee": "peer", **args}))
        finally:
            runner._clear_session_env(tokens)
    assert result["ok"], result
    return result["task_id"], result["subscribed"]


def _create_with_slash(runner, platform, title, flags=""):
    from gateway.platforms.event import MessageEvent

    source = SOURCES[platform]()
    event = MessageEvent(text=f'/kanban create "{title}" --assignee peer {flags}'.strip(), source=source)
    handled, reply = asyncio.run(runner._hm_dispatch_canonical_command(event, source, "origin", "kanban"))
    assert handled, reply
    created = re.search(r"Created\s+(t_[0-9a-f]+)\b", reply)
    assert created, reply
    return created.group(1), "subscribed" in reply.lower()


def _create(runner, creator, platform, title, *, idempotency_key=None, parent=None):
    if creator == "tool":
        args = {"idempotency_key": idempotency_key} if idempotency_key else {}
        if parent:
            args["parents"] = [parent]
        return _create_with_tool(runner, platform, title, **args)
    flags = " ".join(filter(None, (
        f"--idempotency-key {idempotency_key}" if idempotency_key else "",
        f"--parent {parent}" if parent else "")))
    return _create_with_slash(runner, platform, title, flags)


def _subs(task_id):
    with kbc.connect() as conn:
        return kbn.list_notify_subs(conn, task_id)


@pytest.mark.parametrize("creator", CREATORS)
@pytest.mark.parametrize("platform", PLATFORMS)
@pytest.mark.parametrize("kanban_yaml, expected, warns", [
    ("", "notify+wake", False),
    ("  auto_subscribe_delivery_mode: notify\n", "notify", False),
    ("  auto_subscribe_delivery_mode: notify+wake\n", "notify+wake", False),
    ("  auto_subscribe_delivery_mode: wake\n", "wake", False),
    ("  auto_subscribe_delivery_mode: Wake\n", "notify+wake", True),
    ("  auto_subscribe_delivery_mode: [wake]\n", "notify+wake", True),
])
def test_new_chat_subscription_uses_the_routed_profile_mode(
        gateway, caplog, creator, platform, kanban_yaml, expected, warns):
    _configure(kanban_yaml)
    with caplog.at_level(logging.WARNING):
        task, subscribed = _create(gateway, creator, platform, f"{creator}-{platform}")
    assert subscribed
    (sub,) = _subs(task)
    source = SOURCES[platform]()
    assert (sub["platform"], sub["chat_id"], sub["thread_id"]) == (
        source.platform.value, source.chat_id, source.thread_id)
    assert sub["notifier_profile"] == PROFILE
    assert sub["delivery_mode"] == expected
    assert ("kanban.auto_subscribe_delivery_mode" in caplog.text) is warns


def _complete_with_artifact(task_id, tmp_path):
    report = tmp_path / f"{task_id}-report.txt"
    report.write_text("report\n")
    with kbc.connect() as conn:
        assert kb.complete_task(conn, task_id, summary="finished", metadata={"artifacts": [str(report)]})


def _deliver(runner):
    rows = _notifier_collect(runner, kb, notifier_profile="default", gc_due=False, gc_retention_days=30)

    async def run():
        for row in rows:
            await _KanbanNotification(runner, row, platform_cls=Platform, sub_fail_counts={}).deliver()
    asyncio.run(run())
    return rows


@pytest.mark.parametrize("creator", CREATORS)
@pytest.mark.parametrize("platform", PLATFORMS)
@pytest.mark.parametrize("mode, pinged, woken", [
    ("notify", True, False),
    ("notify+wake", True, True),
    ("wake", False, True),
])
def test_the_configured_mode_drives_the_notifier_for_the_creator_chat(
        gateway, tmp_path, creator, platform, mode, pinged, woken):
    _configure(f"  auto_subscribe_delivery_mode: {mode}\n")
    task, _ = _create(gateway, creator, platform, f"deliver-{creator}-{platform}")
    _complete_with_artifact(task, tmp_path)

    assert len(_deliver(gateway)) == 1
    source = SOURCES[platform]()
    transport = gateway.adapters[source.platform]
    other = next(a for p, a in gateway.adapters.items() if p is not source.platform)
    assert other.sent == other.uploads == other.handled == []
    # The passive ping and the automatic upload travel together; wake mode sends neither.
    assert bool(transport.sent) is pinged and bool(transport.uploads) is pinged
    assert [chat for chat, _ in transport.sent + transport.uploads] == [source.chat_id] * (2 * pinged)
    assert len(transport.handled) == int(woken)
    if woken:
        wake = transport.handled[0].source
        assert wake.profile == PROFILE
        assert build_session_key(wake) == build_session_key(source)
    with kbc.connect() as conn:
        (sub,) = kbn.list_notify_subs(conn, task)
        assert not kbn.unseen_events_for_sub(conn, task_id=task, platform=sub["platform"], chat_id=sub["chat_id"],
                                             thread_id=sub["thread_id"], kinds=["completed"])[1]


@pytest.mark.parametrize("creator", CREATORS)
@pytest.mark.parametrize("platform", PLATFORMS)
def test_opt_out_still_wins_over_the_mode(gateway, creator, platform):
    _configure("  auto_subscribe_on_create: false\n  auto_subscribe_delivery_mode: wake\n")
    task, subscribed = _create(gateway, creator, platform, f"opt-out-{creator}-{platform}")
    assert not subscribed
    assert _subs(task) == []


@pytest.mark.parametrize("platform", PLATFORMS)
def test_tool_create_keeps_the_default_wake_when_the_config_is_unreadable(gateway, caplog, platform):
    # A storage error, not malformed YAML: the config path is a symlink loop, so every read raises OSError.
    config = _profile_home() / "config.yaml"
    config.symlink_to(config.name)
    with caplog.at_level(logging.WARNING):
        task, subscribed = _create(gateway, "tool", platform, f"unreadable-{platform}")
    assert subscribed
    (sub,) = _subs(task)
    source = SOURCES[platform]()
    assert (sub["platform"], sub["chat_id"], sub["thread_id"], sub["notifier_profile"], sub["delivery_mode"]) == (
        source.platform.value, source.chat_id, source.thread_id, PROFILE, "notify+wake")
    assert "unreadable config" in caplog.text


@pytest.mark.parametrize("creator", CREATORS)
@pytest.mark.parametrize("platform", PLATFORMS)
def test_retries_and_inherited_rows_keep_their_policy(gateway, creator, platform):
    _configure("  auto_subscribe_delivery_mode: wake\n")
    source = SOURCES[platform]()
    key = f"retry-{creator}-{platform}"
    task, _ = _create(gateway, creator, platform, key, idempotency_key=key)
    assert [sub["delivery_mode"] for sub in _subs(task)] == ["wake"]
    with kbc.connect() as conn:
        kbn.add_notify_sub(conn, task_id=task, platform=source.platform.value, chat_id=source.chat_id,
                           thread_id=source.thread_id, delivery_mode="notify")
    again, subscribed = _create(gateway, creator, platform, key, idempotency_key=key)
    assert (again, subscribed) == (task, True)
    assert [sub["delivery_mode"] for sub in _subs(task)] == ["notify"]

    # A child inherits its parent's passive row for the same chat; auto-subscribe keeps it passive.
    child, subscribed = _create(gateway, creator, platform, f"child-{key}", parent=task)
    assert subscribed
    assert [sub["delivery_mode"] for sub in _subs(child)] == ["notify"]


def test_tui_and_channel_less_tool_calls_are_unchanged(gateway, monkeypatch):
    from tools import kanban_tools  # registers the real handler
    from tools.registry import registry

    _configure("  auto_subscribe_delivery_mode: wake\n")

    def create(title):
        from gateway.run import _profile_runtime_scope

        with _profile_runtime_scope(_profile_home()):
            return json.loads(registry.dispatch("kanban_create", {"title": title, "assignee": "peer"}))

    channel_less = create("cli")
    assert channel_less["ok"] and channel_less["subscribed"] is False
    assert _subs(channel_less["task_id"]) == []

    monkeypatch.setenv("HERMES_SESSION_KEY", "tui-origin")
    tui = create("tui")
    assert tui["ok"] and tui["subscribed"] is True
    (sub,) = _subs(tui["task_id"])
    assert (sub["platform"], sub["chat_id"], sub["delivery_mode"]) == ("tui", "tui-origin", "notify")

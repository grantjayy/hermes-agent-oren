# FORK-FILE honcho
"""Native discovery and both dispatch consumers against real SDK serialization."""

from collections.abc import Iterator
import hashlib
import json
import os
from pathlib import Path
import shutil
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit
from importlib.metadata import version

import httpx
import pytest

from agent.agent_init import _init_memory
from agent.inline_tool_executors import InlineToolContext, resolve_invoke_tool_executor
from agent.memory_manager import MemoryManager
from agent.memory_provider import MemoryProvider
from agent.secret_scope import reset_secret_scope, set_secret_scope
from agent.tool_executor import _ToolCallRef, _resolve_sequential_dispatch
from agent.turn_context import _memory_turn_start_and_prefetch
from gateway.platforms.base import MessageEvent
from gateway.session import SessionEntry, SessionSource, SessionStore
from plugins.memory import load_memory_provider
from run_agent import AIAgent


def completeness(recalled: str) -> dict[str, object]:
    value = json.loads(recalled.rsplit("\nMemory completeness\n", 1)[1])
    assert set(value) == {"status", "query_source", "sections"}
    assert set(value["sections"]) == {"recent", "facts", "peer"}
    return value


class Agent:
    def __init__(self) -> None:
        self.session_id = "conversation"
        self.enabled_toolsets = ["memory"]
        self.disabled_toolsets: list[str] = []
        self.tools: list[dict[str, object]] = []
        self.valid_tool_names: set[str] = set()
        self._session_db = None
        # Native agents set this in _init_agent_state (agent/agent_init.py) and
        # _memory_provider_init_kwargs reads it; falsy means no ``cwd`` kwarg, which is
        # exactly what a real agent carries with no session cwd.
        self.session_cwd = None
        self._memory_manager: MemoryManager | None = None
        self._context_engine_tool_names: set[str] = set()
        self._user_turn_count = 1
        self._user_name = ""
        self._chat_type = ""

    def __getattr__(self, name: str) -> str:
        if name.startswith("_") and name in {
            "_user_id",
            "_user_id_alt",
            "_gateway_session_key",
            "_chat_id",
            "_chat_name",
            "_thread_id",
            "_platform_user_id",
            "_gateway_user_id",
            "_gateway_chat_id",
            "_gateway_chat_name",
            "_gateway_user_name",
            "_gateway_platform",
        }:
            return ""
        raise AttributeError(name)

    def _emit_startup_warning(self, message: str) -> None:
        raise AssertionError(message)

    def _emit_warning(self, message: str) -> None:
        raise AssertionError(message)

    def _emit_status(self, message: str) -> None:
        return None

    def _should_emit_quiet_tool_messages(self) -> bool:
        return False


def dispatch(
    agent: Agent, name: str, args: dict[str, object], sequential: bool
) -> dict[str, object]:
    if sequential:
        result = _resolve_sequential_dispatch(
            agent, _ToolCallRef(name, args, "task", "call", []), []
        ).execute(args)
    else:
        executor = resolve_invoke_tool_executor(agent, name)
        assert executor is not None, "native concurrent consumer missing"
        result = executor(
            agent,
            args,
            InlineToolContext(
                effective_task_id="task", tool_call_id="call", messages=[]
            ),
        )
    value: object = json.loads(result)
    assert isinstance(value, dict)
    return value


class AccountedProvider(MemoryProvider):
    """External provider whose prefetch is self-bounded and receipt-terminated.

    Same payload SHAPE the honcho assembly delivers, under a name the host has never heard
    of: the external-memory-prefetch lane rule must hold for any external memory provider,
    never for a name.
    """

    def __init__(self, payload: str) -> None:
        self.payload = payload
        self.queries: list[str] = []

    @property
    def name(self) -> str:
        return "accounted-fixture"

    def is_available(self) -> bool:
        return True

    def initialize(self, session_id: str, **kwargs: object) -> None:
        return None

    def get_tool_schemas(self) -> list[dict[str, object]]:
        return []

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        self.queries.append(query)
        return self.payload


RECEIPT = json.dumps({"status": "partial", "query_source": "shaped", "sections": {}})


def accounted_payload(size: int) -> str:
    """A recall body plus the terminal completeness envelope, padded to exactly ``size``."""
    tail = "\n\nMemory completeness\n" + RECEIPT
    return ("recalled project constraint " * (size // 28 + 1))[: size - len(tail)] + tail


def lane_prefetch(
    home: Path, monkeypatch: pytest.MonkeyPatch, config_text: str, payload: str
) -> str:
    """Run the real external-memory-prefetch lane: a real MemoryProvider registered on a real
    MemoryManager, resolving a real profile config through the native loader."""
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text(config_text)
    provider = AccountedProvider(payload)
    manager = MemoryManager()
    manager.add_provider(provider)
    try:
        delivered = manager.prefetch_all("recall the project constraints", session_id="lane")
    finally:
        manager.shutdown_all()
    assert provider.queries == ["recall the project constraints"]
    return delivered


NO_HOOK_OPINION = "memory:\n  provider: fixture\n"
SPILL_MARK = "accounted-fixture memory prefetch output truncated"


def test_unconfigured_deployment_keeps_the_accounted_recall_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no configured hook cap, recall inside its accounted ceiling arrives with its receipt."""
    payload = accounted_payload(17_000)
    delivered = lane_prefetch(tmp_path / "default", monkeypatch, NO_HOOK_OPINION, payload)
    assert delivered == payload
    assert delivered.endswith(RECEIPT)


def test_unconfigured_deployment_still_spills_above_the_accounted_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The limit is raised to the accounted ceiling, never removed: 18001 characters spill."""
    payload = accounted_payload(19_000)
    delivered = lane_prefetch(tmp_path / "runaway", monkeypatch, NO_HOOK_OPINION, payload)
    assert SPILL_MARK in delivered
    assert len(delivered) < len(payload)

    edge = lane_prefetch(tmp_path / "edge", monkeypatch, NO_HOOK_OPINION, accounted_payload(18_001))
    assert SPILL_MARK in edge
    assert lane_prefetch(
        tmp_path / "at-bound", monkeypatch, NO_HOOK_OPINION, accounted_payload(18_000)
    ) == accounted_payload(18_000)


@pytest.mark.parametrize("cap", [4000, 10000, 17500])
def test_an_explicitly_configured_lower_hook_cap_is_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cap: int
) -> None:
    """An operator who configured a cap owns it: one BELOW the generic default, one equal to it,
    and one below the accounted ceiling all bound this lane exactly as written.

    Each payload is 500 characters over its own cap, and the control below runs the SAME payload
    on a deployment that configured nothing — so the difference is provably the explicit setting
    and not the size.
    """
    payload = accounted_payload(cap + 500)
    delivered = lane_prefetch(
        tmp_path / f"explicit-{cap}", monkeypatch,
        f"memory:\n  provider: fixture\nhooks:\n  output_spill:\n    max_chars: {cap}\n",
        payload,
    )
    assert SPILL_MARK in delivered, "an explicitly configured cap must still bound this lane"
    assert len(delivered) < len(payload)

    control = lane_prefetch(tmp_path / f"control-{cap}", monkeypatch, NO_HOOK_OPINION, payload)
    assert control == payload, "unconfigured, the same payload is inside the accounted ceiling"


def test_an_explicitly_configured_higher_hook_cap_is_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = accounted_payload(19_000)
    delivered = lane_prefetch(
        tmp_path / "raised", monkeypatch,
        "memory:\n  provider: fixture\nhooks:\n  output_spill:\n    max_chars: 25000\n",
        payload,
    )
    assert delivered == payload


def test_every_other_configured_spill_setting_is_carried_through_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`enabled`, `directory`, `preview_head` and `preview_tail` reach this lane exactly as
    configured; only `max_chars` is ever reconsidered, and only when unconfigured."""
    payload = accounted_payload(17_000)
    spill_dir = tmp_path / "shaped" / "spill-root"
    delivered = lane_prefetch(
        tmp_path / "shaped", monkeypatch,
        "memory:\n  provider: fixture\nhooks:\n  output_spill:\n    max_chars: 4000\n"
        "    preview_head: 7\n    preview_tail: 0\n    directory: " + str(spill_dir) + "\n",
        payload,
    )
    assert SPILL_MARK in delivered
    lines = delivered.splitlines()
    assert "--- head ---" in lines
    assert lines[lines.index("--- head ---") + 1] == payload[:7]
    assert "--- tail ---" not in lines, "preview_tail: 0 must stay 0"
    assert str(spill_dir) in delivered, "the configured spill directory must be the one used"
    assert any(spill_dir.rglob("*.txt")), "the full payload belongs under the configured directory"

    disabled = lane_prefetch(
        tmp_path / "disabled", monkeypatch,
        "memory:\n  provider: fixture\nhooks:\n  output_spill:\n    enabled: false\n",
        accounted_payload(25_000),
    )
    assert disabled == accounted_payload(25_000), "enabled: false is never overridden"


def test_generic_hook_output_spill_keeps_the_native_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every other hook lane is untouched: the shared section still resolves to the native cap."""
    from agent.hook_output_spill import DEFAULT_MAX_CHARS, get_spill_config, spill_if_oversized

    home = tmp_path / "hermes"
    home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text(NO_HOOK_OPINION)
    config = get_spill_config()
    assert config["max_chars"] == DEFAULT_MAX_CHARS
    assert config["enabled"] is True
    hook_context = "x" * (DEFAULT_MAX_CHARS + 1)
    delivered = spill_if_oversized(hook_context, session_id="lane", source="hook", config=config)
    assert "[hook truncated" in delivered and "full content saved to" in delivered
    assert len(delivered) < len(hook_context)

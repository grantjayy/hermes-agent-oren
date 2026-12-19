# FORK-FILE model-router
"""The model router plugin through native plugin discovery, the real inbound hook, the native alias switch
pipeline, the real session store, native restart rehydration and the turn's real runtime resolution.
Only the TypeSafe Jev call (``jev.classify``) is stubbed; the alias provider is a named custom
endpoint resolved by real code, and only the default and channel (openrouter) providers are faked."""

from __future__ import annotations

import asyncio
import copy
from functools import partial
import json
import logging
import os
from pathlib import Path
import shutil
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
import yaml

from gateway.config import ChannelOverride, GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource, SessionStore

PLUGIN, SHORTCUT = "hermes-model-router", "hermes-model-shortcut"
JEV_KEY = "k-jev-test"
BASE_CONFIG = {
    "plugins": {"enabled": [PLUGIN]},
    "model": {"default": "default-model", "provider": "custom", "base_url": "https://default.invalid/v1",
              "api_key": "k-default"},
    "custom_providers": [{"name": "pool", "base_url": "https://pool.invalid/v1", "api_key": "k-pool"}],
    "model_aliases": {
        "quick": {"model": "quick-model", "provider": "custom:pool", "reasoning_effort": "low"},
        "deep": {"model": "deep-model", "provider": "custom:pool", "reasoning_effort": "high"},
        "deeper": {"model": "deeper-model", "provider": "custom:pool", "reasoning_effort": "medium"},
        "alpha": {"model": "alpha-model", "provider": "custom:pool", "reasoning_effort": "high"},
    },
}
ROUTER = {"enabled": True, "tiers": {"easy": "quick", "hard": "deep"}}
AUTHORIZED = "100000000000000001"
CHANNEL = "chan-with-provider-override"


def _config(router: dict | None = ROUTER, enabled: tuple[str, ...] = (PLUGIN,)) -> dict:
    config = copy.deepcopy(BASE_CONFIG)
    config["plugins"]["enabled"] = list(enabled)
    if router is not None:
        config["plugins"]["entries"] = {PLUGIN: {"settings": copy.deepcopy(router)}}
    return config


def _source(thread: str, user: str = AUTHORIZED, *, new_thread: bool = True, bot: bool = False) -> SessionSource:
    return SessionSource(
        platform=Platform.DISCORD, chat_id=thread, thread_id=thread, parent_chat_id=CHANNEL,
        chat_type="thread", user_id=user, user_name="alice", auto_thread_created=new_thread, is_bot=bot,
    )


class _Jev:
    """Stand-in for the TypeSafe HTTP call: records every question, answers ``answer``."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.answer: tuple[str, float] | Exception = ("hard", 0.9)
        self.while_asking = lambda: None

    def __call__(self, text: str, *, key: str, model: str, timeout: float) -> tuple[str, float]:
        self.calls.append({"text": text, "key": key, "model": model, "timeout": timeout})
        self.while_asking()
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


@pytest.fixture
def gateway(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from hermes_cli import config as config_mod
    from hermes_cli import plugins as plugins_mod
    import hermes_state

    root = Path(os.environ["HERMES_FORK_PLUGINS_ROOT"]).resolve()
    home = tmp_path / "hermes"
    for plugin, names in ((PLUGIN, ("__init__.py", "jev.py", "plugin.yaml", "requirements.txt", "README.md")),
                          (SHORTCUT, ("__init__.py", "plugin.yaml", "requirements.txt", "README.md"))):
        target = home / "plugins" / plugin
        target.mkdir(parents=True)
        for name in names:
            shutil.copyfile(root / plugin / name, target / name)
    (home / ".env").write_text(f"TYPESAFE_AI_JEV_KEY={JEV_KEY}\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("DISCORD_ALLOWED_USERS", AUTHORIZED)
    monkeypatch.setattr(hermes_state, "SessionDB", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no db")))
    jev = _Jev()
    real: dict = {}

    def write_config(config: dict) -> None:
        (home / "config.yaml").write_text(yaml.safe_dump(config))
        monkeypatch.setattr(config_mod, "_LOAD_CONFIG_CACHE", {})
        monkeypatch.setattr(config_mod, "_RAW_CONFIG_CACHE", {})

    def load(config: dict) -> None:
        write_config(config)
        plugins_mod._reset_plugin_managers_for_tests()
        plugins_mod.discover_plugins(force=True)
        module = plugins_mod.get_plugin_manager()._plugins[PLUGIN].module
        real.setdefault("jev", module.jev)
        real.setdefault("classify", module.jev.classify)
        monkeypatch.setattr(module.jev, "classify", jev)

    def make_runner(store: SessionStore):
        from gateway.run import GatewayRunner

        runner = object.__new__(GatewayRunner)
        platform = PlatformConfig(enabled=True, channel_overrides={CHANNEL: ChannelOverride(provider="openrouter")})
        runner.config = GatewayConfig(platforms={Platform.DISCORD: platform})
        runner.session_store = store
        runner.pairing_store = SimpleNamespace(is_approved=lambda *a, **k: False)
        adapter = SimpleNamespace(send=AsyncMock())
        runner.adapters = {Platform.DISCORD: adapter}
        runner._delivery_adapter_for = lambda source: adapter
        runner._session_model_overrides = {}
        return runner, adapter

    def make_store() -> SessionStore:
        return SessionStore(sessions_dir=home / "sessions", config=GatewayConfig())

    load(_config())
    yield SimpleNamespace(load=load, write_config=write_config, make_runner=make_runner,
                          make_store=make_store, home=home, jev=jev, jev_module=real["jev"],
                          real_classify=real["classify"])
    plugins_mod._reset_plugin_managers_for_tests()


def _runtime(provider: str, target_model: str | None = None, **kwargs: object) -> dict:
    """Real resolution for the alias's named custom provider; fakes for default/channel providers."""
    if provider.startswith("custom:"):
        return _REAL_RESOLVER(provider, target_model=target_model, **kwargs)
    return {"provider": provider, "api_key": f"k-{provider}", "base_url": f"https://{provider}.invalid/v1",
            "api_mode": "chat_completions"}


def _real_resolver():
    from gateway.run import _resolve_runtime_agent_kwargs_for_provider
    return _resolve_runtime_agent_kwargs_for_provider


_REAL_RESOLVER = _real_resolver()


async def _dispatch(runner, text: str, source: SessionSource, *, internal: bool = False):
    event = MessageEvent(text=text, message_id="m1", source=source, internal=internal)
    passed = await runner._hm_pre_gateway_dispatch_hook(event, source)
    # The notice is fire-and-forget; let it land before the adapter is inspected.
    await asyncio.gather(*(asyncio.all_tasks() - {asyncio.current_task()}))
    return passed


def _effective(runner, source: SessionSource, config: dict | None = None) -> tuple:
    """What the turn would run: the gateway's own session runtime + reasoning resolution."""
    with patch("gateway.run._resolve_runtime_agent_kwargs_for_provider", side_effect=_runtime), \
         patch("gateway.run._resolve_runtime_agent_kwargs", side_effect=lambda: _runtime("custom")):
        model, runtime = runner._resolve_session_agent_runtime(source=source, user_config=config or _config())
    reasoning = runner._resolve_session_reasoning_config(source=source, model=model)
    return model, runtime.get("base_url"), runtime.get("api_key"), reasoning


@pytest.mark.asyncio
async def test_bang_m_keeps_its_alias_when_both_plugins_run(gateway):
    gateway.load(_config(enabled=(PLUGIN, SHORTCUT)))
    runner, adapter = gateway.make_runner(gateway.make_store())
    thread = _source("t-both")

    rewritten = await _dispatch(runner, "!m alpha hi", thread)

    assert rewritten is not None and rewritten.text == "hi"
    assert _effective(runner, thread)[0] == "alpha-model"
    assert gateway.jev.calls == []
    # The shortcut sends one notice. The router must not send a second one.
    adapter.send.assert_awaited_once_with(
        thread.chat_id, "Router: alpha-model:high (!m)",
        metadata=runner._thread_metadata_for_source(thread),
    )

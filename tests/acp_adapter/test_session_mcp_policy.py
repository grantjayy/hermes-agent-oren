"""Editor MCP credentials are borrowed and tools are frozen per canonical owner."""
import concurrent.futures
from dataclasses import asdict
import json
from types import SimpleNamespace

import pytest

from gateway.session_policy import build_policy, bind_launch_key, policy_scope, restore_policy
from persistence.core.errors import AuthorityRefusal


def owner():
    return SimpleNamespace(instance_id='owned', epoch=1, profile_id='owned-profile')


def policy(authority, sid, spec, tmp_path):
    private = {}
    result = build_policy({'source': 'acp', 'cwd': str(tmp_path), 'model': 'local',
        'toolsets': [], 'editor': {'mcp_servers': [spec]}}, {}, private_secrets=private)
    return bind_launch_key(authority, sid, result, None, config_secrets=private)


def test_opposing_editors_freeze_tools_and_release_only_their_session(server_spec, tmp_path):
    from tools.registry import registry
    authority = owner()
    left = policy(authority, 'a', server_spec, tmp_path)
    other = json.loads(json.dumps(server_spec))
    other['env'][0]['value'] = 'PRIVATE_B'
    right = policy(authority, 'b', other, tmp_path)
    import threading
    ready = threading.Barrier(2)
    released = threading.Event()
    def run(p, marker):
        with policy_scope(p, authority=authority):
            names = [n for n in registry.get_all_tool_names() if n.startswith('mcp__')]
            assert len(names) == 1
            ready.wait(timeout=20)
            if marker == 'PRIVATE_B':
                assert released.wait(20)
            result = registry.dispatch(names[0], {})
            assert marker in result
        if marker == 'PRIVATE_A':
            released.set()
        return names
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        a = pool.submit(run, left, 'PRIVATE_A')
        b = pool.submit(run, right, 'PRIVATE_B')
        an, bn = a.result(40), b.result(40)
    assert an != bn
    assert not any(registry.get_entry(n) for n in an + bn)
    durable = json.dumps(asdict(left))
    assert 'PRIVATE_A' not in durable and str(tmp_path / 'owned_mcp.py') not in durable
# FORK-BEGIN provider-tool-deferral


def test_editor_mcp_refresh_keeps_named_memory_tools_deferred(server_spec, tmp_path, monkeypatch):
    """A gateway-owned ACP session refreshes its scoped MCP and provider tools together."""
    from dataclasses import replace

    from agent.turn_context import _refresh_mcp_tools_between_turns
    from tools.registry import registry

    config = {"tools": {"tool_search": {"enabled": "on", "defer": ["stub_memory_search"]}}}
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: config)
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: config)
    authority = owner()
    launch = policy(authority, "deferred-memory", server_spec, tmp_path)
    launch = replace(launch, toolsets=(*launch.toolsets, "memory"))
    agent = SimpleNamespace(
        tools=[], valid_tool_names=set(), enabled_toolsets=list(launch.toolsets),
        _memory_manager=SimpleNamespace(get_all_tool_schemas=lambda: [
            {"name": name, "description": name, "parameters": {"type": "object"}}
            for name in ("stub_memory_search", "stub_memory_note")
        ]),
    )
    with policy_scope(launch, authority=authority):
        (editor_tool,) = (name for name in registry.get_all_tool_names() if name.startswith("mcp__"))
        _refresh_mcp_tools_between_turns(agent)
        names = {tool["function"]["name"] for tool in agent.tools}
        assert {"stub_memory_note", "tool_search"} <= names
        assert names == agent.valid_tool_names
        assert "stub_memory_search" not in names
        listing = next(tool["function"]["description"] for tool in agent.tools
                       if tool["function"]["name"] == "tool_search")
        assert editor_tool in listing and "stub_memory_search" in listing
        assert [tool["function"]["name"] for tool in agent._deferred_post_build_tools] == ["stub_memory_search"]


# FORK-END provider-tool-deferral


def test_cold_editor_rebind_requires_exact_borrowed_config(server_spec, tmp_path):
    from gateway.session_local_mcp import attach_editor_mcp
    from tools.registry import registry
    original = policy(owner(), 'cold', server_spec, tmp_path)
    cold = restore_policy(json.loads(json.dumps(asdict(original))))
    authority = owner()
    with pytest.raises(AuthorityRefusal, match='launch_credentials_unavailable'):
        with policy_scope(cold, authority=authority):
            pass
    changed = json.loads(json.dumps(server_spec))
    changed['env'][0]['value'] = 'CHANGED_SECRET'
    with pytest.raises(AuthorityRefusal, match='acp_mcp_policy_conflict'):
        attach_editor_mcp(authority, cold, [changed])
    attach_editor_mcp(authority, cold, [server_spec])
    with policy_scope(cold, authority=authority):
        names = [n for n in registry.get_all_tool_names() if n.startswith('mcp__')]
        assert 'PRIVATE_A' in registry.dispatch(names[0], {})
    assert cold.toolsets == original.toolsets

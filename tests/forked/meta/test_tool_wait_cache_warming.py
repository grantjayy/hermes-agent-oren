# FORK-FILE tool-wait-cache-warming
"""A route whose own runtime places Anthropic cache markers (a subscription behind an external process) has no
price of its own. Its prompt cache is kept warm at the model's list price, like any other route's. A session that
ended its turn on its own background work stays warm until that work wakes it, on every route."""

import time
from collections import OrderedDict
from types import SimpleNamespace

import pytest

import agent.prompt_cache_lifecycle as pcw
from agent.prompt_cache_clock import attempt_facts, record_cache_response
from agent.prompt_cache_lifecycle import own_work
from agent.prompt_cache_lifecycle import warmer as warmer_module
from agent.prompt_cache_lifecycle.warmer import _Spent
from agent.usage_pricing import estimate_usage_cost, get_pricing_entry, normalize_usage
from providers import register_provider
from providers.base import ProviderProfile

ROUTE = "fork-runtime-cached"
URL = f"process://{ROUTE}"
MODEL = "claude-opus-5-6[1m]"
PREFIX = 200_000
KEY = "agent:main:local:dm:local-abc"


class _Profile(ProviderProfile):
    def get_usage_cost(self, model, usage):
        """Only a finished reply carries the runtime's own cost, like the real provider plugin."""
        from decimal import Decimal

        from agent.usage_pricing import CostResult

        amount = (usage.raw_usage or {}).get("native_cost")
        if amount is None:
            return CostResult(amount_usd=None, status="unknown", source="none", label="n/a")
        return CostResult(amount_usd=Decimal(str(amount)), status="estimated", source="provider_cost_api", label="x")


@pytest.fixture(autouse=True)
def route(monkeypatch):
    import providers

    monkeypatch.setattr(providers, "_REGISTRY", dict(providers._REGISTRY))
    monkeypatch.setattr(warmer_module, "_MISSED_ROUTES", OrderedDict())  # misses are remembered per process
    profile = _Profile(name=ROUTE, base_url=URL, auth_type="external_process", api_mode="chat_completions")
    profile.prompt_cache_spec = "anthropic_spec"
    register_provider(profile)


def _usage(read, write, cost=0.04):
    return {"prompt_tokens": read + write + 3, "completion_tokens": 1, "total_tokens": read + write + 4,
            "prompt_tokens_details": {"cached_tokens": read}, "cache_creation_input_tokens": write,
            "cache_creation": {"ephemeral_5m_input_tokens": write, "ephemeral_1h_input_tokens": 0},
            "native_cost": cost}


class _Client:
    """The plugin client's contract: it reports its output cap and refuses headers it does not know."""

    def __init__(self, read=PREFIX, write=0):
        self.calls, self.reply, self.cost = [], (read, write), 0.04
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    @staticmethod
    def effective_output_cap(*, max_tokens=None, **_):
        return max_tokens

    def _create(self, **kwargs):
        if set(kwargs.get("extra_headers") or {}) - {"traceparent"}:
            raise ValueError("extra_headers supports host traceparent metadata only")
        self.calls.append(kwargs)
        return SimpleNamespace(usage=_usage(*self.reply, self.cost), choices=[], id="claude-native")


def _agent(client, **over):
    fields = dict(
        api_mode="chat_completions", provider=ROUTE, base_url=URL, model=MODEL, api_key="", client=client,
        _use_prompt_caching=False, _cache_disabled=False, _interrupt_requested=False, _executing_tools=True,
        session_api_calls=3, session_id="s", _session_db=None, log_prefix="", platform="cli", _user_turn_count=1,
        _gateway_session_key=KEY,
        compression_enabled=True, context_compressor=SimpleNamespace(threshold_tokens=1000, last_prompt_tokens=PREFIX),
        **{f"session_{k}_tokens": 0 for k in
           ("prompt", "completion", "total", "input", "output", "cache_read", "cache_write", "reasoning")},
        session_estimated_cost_usd=0.0)
    return SimpleNamespace(**{**fields, **over})


REQUEST = {"model": MODEL, "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}],
           "extra_body": {"reasoning": {"enabled": True, "effort": "high"}}}


def _reply_arrives(agent):
    """What the turn loop does with a reply: fold it into the clock, then arm the warmer."""
    response = SimpleNamespace(usage=_usage(0, PREFIX), id="claude-native")
    agent._prompt_cache_attempt = attempt_facts(REQUEST)
    record_cache_response(agent, normalize_usage(response.usage, provider=ROUTE, api_mode=agent.api_mode),
                          model=MODEL, provider=ROUTE, base_url=URL, api_mode=agent.api_mode)
    warmer = pcw.get_prompt_cache_warmer(agent)
    return warmer, warmer.start(dict(REQUEST), response)


def _timer_fires(warmer):
    run = warmer._run
    run.timer.cancel()
    warmer._refresh(run)
    if warmer._run is not None and warmer._run.timer is not None:
        warmer._run.timer.cancel()


def test_a_running_tool_keeps_the_cache_warm():
    client = _Client()
    agent = _agent(client)
    warmer, refused = _reply_arrives(agent)
    assert refused is None
    # A five-minute entry is renewed before it expires.
    assert 200 < warmer._run.next_warm_at - time.time() < 290

    _timer_fires(warmer)

    (sent,) = client.calls
    assert sent["max_tokens"] == 1
    assert (sent["messages"], sent["extra_body"]) == (REQUEST["messages"], REQUEST["extra_body"])
    assert warmer.status["state"] == "scheduled", "a long tool needs the next keep-alive too"


def test_keep_alives_never_cost_more_than_the_rewrite_they_prevent():
    client = _Client()
    price = get_pricing_entry("claude-opus-5-6", provider="anthropic")
    read = float(price.cache_read_cost_per_million) * PREFIX / 1e6
    rewrite = float(price.cache_write_cost_per_million) * PREFIX / 1e6 - read
    client.cost = read
    agent = _agent(client)
    warmer, _ = _reply_arrives(agent)
    for _ in range(200):
        if warmer._run is None:
            break
        _timer_fires(warmer)
    assert warmer._run is None, "keep-alives must end"
    assert 1 < len(client.calls) <= rewrite / read


def _spends_its_idle_keep_alives(agent):
    """A long pause without a tool inside the turn, such as a compaction."""
    agent._executing_tools = False
    warmer, _ = _reply_arrives(agent)
    _fires_until_it_stops(warmer)


def test_a_tool_stays_warm_in_a_turn_that_has_spent_its_idle_keep_alives():
    client = _Client()
    agent = _agent(client)
    _spends_its_idle_keep_alives(agent)
    assert len(client.calls) == pcw.WARM_BUDGET

    warmer, refused = _reply_arrives(agent)
    assert refused is None
    agent._executing_tools = True
    for _ in range(pcw.WARM_BUDGET + 2):
        _timer_fires(warmer)
    assert len(client.calls) == 2 * pcw.WARM_BUDGET + 2

    agent._executing_tools = False
    warmer, _ = _reply_arrives(agent)
    warmer.end_turn()
    assert warmer._run is None, "the chat gets no more idle keep-alives than before"


def test_a_session_that_waits_on_its_own_work_stays_warm_after_the_idle_keep_alives_are_spent(work):
    client = _Client()
    agent = _agent(client, platform="oneshot")
    _spends_its_idle_keep_alives(agent)
    client.calls.clear()
    warmer = _turn_ends(agent)
    for _ in range(pcw.WARM_BUDGET):
        _timer_fires(warmer)
    work["runs"] = False
    _fires_until_it_stops(warmer)
    assert len(client.calls) == pcw.WARM_BUDGET


def test_a_chat_that_waits_on_its_own_work_is_compacted_only_after_the_wait(work, monkeypatch):
    """On an ordinary route a chat that has spent its idle keep-alives is compacted at the cache edge."""
    from tests.agent.prompt_cache_lifecycle import test_budget_and_caps as ordinary

    now = [1000.0]
    monkeypatch.setattr(warmer_module.time, "time", lambda: now[0])
    monkeypatch.setattr(warmer_module.threading, "Timer", ordinary._InertTimer)
    monkeypatch.setattr(warmer_module.PromptCacheWarmer, "_pricing", lambda self: ordinary._OPUS)
    mark = {"type": "ephemeral"}
    request = {"model": "claude-opus-4-7", "max_tokens": 8192, "stream": True,
               "system": [{"type": "text", "text": "sys", "cache_control": mark}],
               "messages": [{"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": mark}]}]}
    written = SimpleNamespace(usage=SimpleNamespace(
        input_tokens=50, output_tokens=30, cache_read_input_tokens=0, cache_creation_input_tokens=119_950,
        cache_creation=SimpleNamespace(ephemeral_5m_input_tokens=119_950, ephemeral_1h_input_tokens=0)))
    agent = ordinary._chat(_cache_ttl="5m", _gateway_session_key=KEY)
    warmer = pcw.get_prompt_cache_warmer(agent)

    def next_keep_alive_is_due():
        now[0] = warmer._run.next_warm_at
        ordinary._fire(warmer)

    assert ordinary._respond(agent, request, written) is None
    while warmer._run is not None:
        next_keep_alive_is_due()
    assert ordinary._respond(agent, request, written) is None  # the next tool round of the same turn
    warmer.end_turn()

    now[0] = warmer._spent.due_at + 10
    assert warmer.claim_edge() is None, "its keep-alives still cover this pause"
    next_keep_alive_is_due()
    assert len(agent._anthropic_client.calls) == pcw.WARM_BUDGET + 1
    work["runs"] = False
    next_keep_alive_is_due()
    assert len(agent._anthropic_client.calls) == pcw.WARM_BUDGET + 1
    assert warmer.claim_edge() == "compact"


@pytest.mark.parametrize("survived", [0, 3_000])
def test_a_keep_alive_that_finds_the_cache_gone_ends_that_wait_only(survived):
    client = _Client()
    agent = _agent(client)
    warmer, _ = _reply_arrives(agent)
    client.reply, client.cost = (survived, PREFIX - survived), 1.0

    _timer_fires(warmer)

    assert len(client.calls) == 1
    assert warmer._run is None, "one tool wait never pays for a second rewrite"
    _, refused = _reply_arrives(agent)
    assert refused is None, "the next tool wait of the same turn is kept warm again"
    warmer._run.timer.cancel()


@pytest.mark.parametrize("survived", [(0, 0), (3_000, 3_000), (0, 3_000), (3_000, 0)])
def test_two_missed_waits_in_a_row_end_keep_alives_for_the_session(survived):
    client = _Client()
    agent = _agent(client)
    for read in survived:
        warmer, _ = _reply_arrives(agent)
        client.reply = (read, PREFIX - read)
        _timer_fires(warmer)
    _, refused = _reply_arrives(agent)
    assert refused is not None
    assert len(client.calls) == 2


def test_a_keep_alive_stuck_in_the_client_queue_gives_up_before_the_cache_expires():
    client = _Client()
    warmer, _ = _reply_arrives(_agent(client))
    run = warmer._run
    left = run.refresh_deadline_at - time.time()
    run.timer.cancel()
    warmer._send(run)
    assert 0 < client.calls[0]["timeout"] <= left
    assert run.refresh_deadline_at < run.deadline_at


def test_a_hit_between_two_misses_keeps_the_session_warm():
    client = _Client()
    agent = _agent(client)
    for read in (3_000, PREFIX, 3_000):
        warmer, _ = _reply_arrives(agent)
        client.reply = (read, PREFIX - read)
        _timer_fires(warmer)
    _, refused = _reply_arrives(agent)
    assert refused is None
    warmer._run.timer.cancel()


def _fires_until_it_stops(warmer, most=40):
    for _ in range(most):
        if warmer._run is None:
            return
        _timer_fires(warmer)
    raise AssertionError("keep-alives never ended")


def _turn_ends(agent):
    agent._executing_tools = False
    warmer, refused = _reply_arrives(agent)
    assert refused is None
    warmer.end_turn()
    return warmer


@pytest.fixture
def work():
    """A wake source a plugin could register; ``work["runs"]`` is whether the session's work still runs."""
    state = {"runs": True}
    remove = own_work.register_wake_source(lambda key: key == KEY and state["runs"])
    yield state
    remove()


def test_an_idle_chat_gets_the_same_three_keep_alives_as_on_any_route():
    client = _Client()
    warmer = _turn_ends(_agent(client))
    _fires_until_it_stops(warmer)
    assert len(client.calls) == pcw.WARM_BUDGET


def test_a_machine_session_with_nothing_pending_stops_at_its_turn_end(work):
    client = _Client()
    work["runs"] = False
    warmer = _turn_ends(_agent(client, platform="oneshot"))
    assert warmer._run is None
    assert client.calls == []


@pytest.mark.parametrize("platform", ["oneshot", "cli"])
def test_a_session_that_waits_on_its_own_work_stays_warm_past_the_idle_budget(work, platform):
    client = _Client()
    warmer = _turn_ends(_agent(client, platform=platform))
    for _ in range(pcw.WARM_BUDGET + 2):
        _timer_fires(warmer)
    assert len(client.calls) == pcw.WARM_BUDGET + 2
    work["runs"] = False
    _timer_fires(warmer)
    assert warmer._run is None, "nothing will wake it any more"
    assert len(client.calls) == pcw.WARM_BUDGET + 2


def test_the_wait_ends_after_thirty_minutes_even_when_the_work_still_runs(work):
    client = _Client()
    warmer = _turn_ends(_agent(client, platform="oneshot"))
    assert 1790 < warmer._run.wait_until - time.time() <= 1800
    _timer_fires(warmer)
    warmer._run.wait_until = time.time() - 1
    _timer_fires(warmer)
    assert warmer._run is None
    assert len(client.calls) == 1


def test_a_background_process_counts_only_while_its_end_starts_a_turn(monkeypatch):
    from terminal_backends import process_registry as registry_module

    registry = registry_module.process_registry
    session = registry_module.ProcessSession(id="proc_own_work", command="ci", session_key=KEY, notify_on_complete=True)
    monkeypatch.setitem(registry._running, session.id, session)
    assert own_work.awaits_own_work(_agent(None))
    assert not own_work.awaits_own_work(_agent(None, _gateway_session_key=KEY + "2"))
    session.notify_on_complete = False
    assert not own_work.awaits_own_work(_agent(None)), "a dev server never wakes the session"


@pytest.mark.parametrize("status, waits", [("running", True), ("ready", True), ("blocked", False), ("done", False)])
def test_a_moving_card_on_any_board_counts(tmp_path, monkeypatch, status, waits):
    from hermes_cli import kanban_db, kanban_db_boards, kanban_db_connect, kanban_db_notify

    monkeypatch.setenv("HERMES_KANBAN_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_BOARD", raising=False)
    kanban_db_boards.create_board("side-board")
    conn = kanban_db_connect.connect(board="side-board")
    try:
        card = kanban_db.create_task(conn, title="review", assignee="worker")
        kanban_db_notify.add_notify_sub(conn, task_id=card, platform="local", chat_id="local-abc", chat_type="dm",
                                        delivery_mode="wake")
        conn.execute("UPDATE tasks SET status = ? WHERE id = ?", (status, card))
        conn.commit()
    finally:
        conn.close()
    assert own_work.awaits_own_work(_agent(None)) is waits
    assert not own_work.awaits_own_work(_agent(None, _gateway_session_key="agent:main:local:dm:local-abcd"))


@pytest.mark.parametrize("origin, waits", [("", True), ("api-session", False)])
def test_a_delegation_counts_only_when_its_result_starts_a_turn(monkeypatch, origin, waits):
    from agent.subagents import background

    monkeypatch.setattr(background, "list_async_delegations", lambda: [
        {"session_key": KEY, "status": "running", "origin_session_id": origin}])
    assert own_work.awaits_own_work(_agent(None)) is waits


@pytest.mark.parametrize("key, sub", [
    (KEY, {"platform": "local", "chat_id": "local-abc", "chat_type": "dm"}),
    ("agent:ops:slack:group:T1:C1:U1", {"platform": "slack", "chat_id": "C1", "chat_type": "group", "user_id": "U1",
                                       "notifier_profile": "ops", "delivery_metadata": {"scope_id": "T1"}}),
    ("agent:main:discord:thread:9:9", {"platform": "discord", "chat_id": "9", "thread_id": "9", "chat_type": "thread",
                                       "notifier_profile": "default"}),
])
def test_a_card_counts_for_the_one_session_its_wake_reaches(key, sub):
    assert own_work._wakes(sub, key)
    for other in (key + "0", key.replace("agent:", "agent:other-", 1)):
        assert not own_work._wakes(sub, other), other


def test_a_card_that_only_posts_a_notice_does_not_count(tmp_path, monkeypatch):
    from hermes_cli import kanban_db, kanban_db_connect, kanban_db_notify

    monkeypatch.setenv("HERMES_KANBAN_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_BOARD", raising=False)
    conn = kanban_db_connect.connect()
    try:
        card = kanban_db.create_task(conn, title="review", assignee="worker")
        kanban_db_notify.add_notify_sub(conn, task_id=card, platform="local", chat_id="local-abc", chat_type="dm",
                                        delivery_mode="notify")
        conn.execute("UPDATE tasks SET status = 'running' WHERE id = ?", (card,))
        conn.commit()
    finally:
        conn.close()
    assert not own_work.awaits_own_work(_agent(None))


def test_a_wait_that_finds_the_cache_gone_never_pays_for_a_second_rewrite(work):
    client = _Client(read=0, write=PREFIX)
    warmer = _turn_ends(_agent(client, platform="oneshot"))
    assert warmer.waits_on_own_work
    _timer_fires(warmer)
    assert warmer._run is None and not warmer.waits_on_own_work
    assert len(client.calls) == 1


def test_a_wait_on_an_ordinary_route_does_not_retry_a_miss(work, monkeypatch):
    from tests.agent.prompt_cache_lifecycle import test_budget_and_caps as ordinary

    monkeypatch.setattr(warmer_module.threading, "Timer", ordinary._InertTimer)
    monkeypatch.setattr(warmer_module.PromptCacheWarmer, "_pricing", lambda self: ordinary._OPUS)
    client = ordinary._Client()
    client.messages = SimpleNamespace(create=lambda **kw: client.calls.append(kw) or SimpleNamespace(
        usage=ordinary._Usage(50, 1, 0, 119_950), content=[], stop_reason="max_tokens"))
    agent = ordinary._chat(client=client, platform="oneshot", _gateway_session_key=KEY)
    warmer = pcw.get_prompt_cache_warmer(agent)
    assert ordinary._respond(agent) is None
    warmer.end_turn()
    ordinary._fire(warmer)
    assert warmer._run is None
    assert len(client.calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("reason, archived, ended", [
    ("ws_orphan_reap", False, False), ("ws_orphan_reap", True, True), ("cli_close", False, True)])
async def test_a_session_without_a_viewer_is_not_ended_during_the_wait(tmp_path, monkeypatch, reason, archived, ended):
    """Unless its user closed it, or archived it: then its results are notes and wake nothing."""
    from gateway import session_viewer_close
    from tests.fixtures.storage_read import session_row
    from tests.gateway import test_local_session_orphan_end as orphan
    from tests.waiting import async_wait_until

    armed = orphan._capture_timers(monkeypatch)
    authority, finalized = await orphan._owner(tmp_path, monkeypatch)
    sid = orphan._create(authority).session_id
    warmer = SimpleNamespace(waits_on_own_work=True)
    authority.runner._cached_agent_for = lambda route: SimpleNamespace(_prompt_cache_warmer=warmer)
    if archived:
        authority.persistence.state_meta.set("last-archive:" + sid, str(time.time_ns()))
    authority.pending_closes[sid] = session_viewer_close._PendingClose(reason)
    await session_viewer_close.settle_viewer_close(authority, sid)
    if not ended:
        assert session_row(authority.persistence, sid)["ended_at"] is None and finalized == []
        warmer.waits_on_own_work = False
        armed[-1][1]()
    await async_wait_until(lambda: finalized == [reason])
    assert session_row(authority.persistence, sid)["ended_at"] is not None


@pytest.mark.asyncio
async def test_a_viewer_back_while_the_archive_state_is_read_keeps_the_session_open(tmp_path, monkeypatch):
    from gateway import session_completion_notes, session_viewer_close
    from tests.fixtures.storage_read import session_row
    from tests.gateway import test_local_session_orphan_end as orphan

    orphan._capture_timers(monkeypatch)
    authority, finalized = await orphan._owner(tmp_path, monkeypatch)
    sid = orphan._create(authority).session_id
    warmer = SimpleNamespace(waits_on_own_work=True)
    authority.runner._cached_agent_for = lambda route: SimpleNamespace(_prompt_cache_warmer=warmer)
    authority.pending_closes[sid] = session_viewer_close._PendingClose("ws_orphan_reap")

    def viewer_returns_meanwhile(authority, session_id):
        authority.pending_closes.pop(session_id)  # what an attach does
        return True
    monkeypatch.setattr(session_completion_notes, "archive_notes", viewer_returns_meanwhile)
    await session_viewer_close.settle_viewer_close(authority, sid)
    assert session_row(authority.persistence, sid)["ended_at"] is None and finalized == []


def test_a_broken_source_never_reaches_the_turn():
    def broken(_key):
        raise RuntimeError("store gone")

    remove = own_work.register_wake_source(broken)
    try:
        assert not own_work.awaits_own_work(_agent(None))
    finally:
        remove()
        remove()


def test_a_chat_is_not_compacted_early_because_its_keep_alives_ended():
    agent = _agent(_Client(), _executing_tools=False)
    warmer, _ = _reply_arrives(agent)
    assert warmer.claim_edge(releasing=True) != "compact"
    window = agent._prompt_cache_clock
    from agent.prompt_cache_clock import context_witness

    warmer._clear_run()
    warmer._spent = _Spent(window.sent_at, 300.0, context_witness(agent))
    assert warmer.claim_edge() != "compact"


def test_the_price_a_user_sees_is_unchanged():
    assert get_pricing_entry(MODEL, provider=ROUTE, base_url=URL) is None
    usage = normalize_usage({k: v for k, v in _usage(10, 10).items() if k != "native_cost"}, provider=ROUTE)
    assert estimate_usage_cost(MODEL, usage, provider=ROUTE, base_url=URL).amount_usd is None


def test_an_undeclared_process_route_is_not_warmed():
    from providers import get_provider_profile

    get_provider_profile(ROUTE).prompt_cache_spec = None
    client = _Client()
    _, refused = _reply_arrives(_agent(client))
    assert refused is not None
    assert client.calls == []

# FORK-FILE tool-wait-cache-warming
"""A route whose own runtime places Anthropic cache markers (a subscription behind an external process) has no
price of its own. Its prompt cache is kept warm at the model's list price while a tool runs, and only then."""

import time
from collections import OrderedDict
from types import SimpleNamespace

import pytest

import agent.prompt_cache_lifecycle as pcw
from agent.prompt_cache_clock import attempt_facts, record_cache_response
from agent.prompt_cache_lifecycle import warmer as warmer_module
from agent.prompt_cache_lifecycle.warmer import _Spent
from agent.usage_pricing import estimate_usage_cost, get_pricing_entry, normalize_usage
from providers import register_provider
from providers.base import ProviderProfile

ROUTE = "fork-runtime-cached"
URL = f"process://{ROUTE}"
MODEL = "claude-opus-5-6[1m]"
PREFIX = 200_000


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


@pytest.mark.parametrize("waiting", ["idle", "reply"])
def test_nothing_is_sent_while_no_tool_runs(waiting):
    client = _Client()
    agent = _agent(client, _executing_tools=False)
    warmer, _ = _reply_arrives(agent)
    if waiting == "reply":
        warmer.start_in_flight(dict(REQUEST))
    if warmer._run is not None:
        _timer_fires(warmer)
    assert client.calls == []
    assert warmer._run is None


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

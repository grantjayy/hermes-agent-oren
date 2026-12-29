"""FORK completion-batch-steering: with ``display.steer_background_results`` on, the Kanban and background
process results queued behind a running gateway turn join that turn at its next tool boundary.

The real gateway runs a Desktop session up to its model call; the turn itself is a real ``AIAgent`` whose model
requests are scripted. It runs one tool, which waits while real producers queue results: Kanban wakes through
the notifier and process exits through the completion flush, into the real SQLite FIFO. The agent's own tool
batch finalizer takes them; the next model request shows what it took, and the claim's settlement decides them.
"""
import asyncio
import json
import re
import threading
from types import SimpleNamespace

import pytest

from tests.forked.meta.test_compaction_live_wake_inflight import live_agent
from tests.forked.meta.test_completion_wake_batches import _complete, _job, _notify, _subscribe, board
from tests.gateway.test_local_producer_admission import _Gateway
from tests.waiting import async_wait_until
from tools.registry import registry

_TOOL = 'steering_probe'
_tool_gates = {}


def _probe(args, **_kwargs):
    gate = _tool_gates.get('current')
    if gate is not None:
        gate.arrived.set()
        assert gate.release.wait(30), 'the test never released the tool'
    return 'probe finished'


registry.register(name=_TOOL, toolset='utility', handler=_probe, override=True, schema={
    'name': _TOOL, 'description': 'waits for the test', 'parameters': {'type': 'object', 'properties': {}}})


def _agent(model):
    from unittest.mock import MagicMock, patch
    from run_agent import AIAgent
    schema = {'type': 'function', 'function': {'name': _TOOL, 'description': 'waits for the test',
                                               'parameters': {'type': 'object', 'properties': {}}}}
    with (patch('tools.schemas.get_tool_definitions', return_value=[schema]),
          patch('tools.schemas.check_toolset_requirements', return_value={}),
          patch('agent.process_bootstrap.OpenAI')):
        agent = AIAgent(api_key='loopback-only', base_url='http://127.0.0.1:9/v1', model='steer-model',
                        provider='custom', quiet_mode=True, skip_context_files=True, skip_memory=True)
    agent.client = MagicMock()
    agent._disable_streaming = True
    agent._cached_system_prompt = 'Synthetic system prompt.'
    agent._use_prompt_caching = False
    agent.tool_delay = 0
    agent.compression_enabled = False
    agent.save_trajectories = False
    agent._interruptible_api_call = model
    return agent


def _reply(content=None, tool=False):
    from tests.agent.test_run_agent import _mock_response
    if tool:
        call = SimpleNamespace(id='call_1', type='function', function=SimpleNamespace(name=_TOOL, arguments='{}'))
        return _mock_response(content=None, finish_reason='tool_calls', tool_calls=[call])
    return _mock_response(content=content or 'done', finish_reason='stop')


async def _steering(tmp_path, monkeypatch, *, on=True, threshold=None, tool=True):
    """A Desktop session whose launched turn runs a real agent, held inside its one tool call (or, without
    *tool*, inside its one model request, which then answers with no tool call)."""
    from gateway.run import GatewayRunner
    from unittest.mock import patch
    g = _Gateway(tmp_path, monkeypatch)
    for _name, home in g.homes:
        config = json.loads((home / 'config.yaml').read_text())
        config['display'] = {'steer_background_results': on}
        (home / 'config.yaml').write_text(json.dumps(config))
    gate = SimpleNamespace(arrived=threading.Event(), release=threading.Event())
    _tool_gates['current'] = gate
    s = SimpleNamespace(g=g, gate=gate, requests=[], results={}, agents={}, turns=[])

    def model(api_kwargs):
        s.requests.append([dict(m) for m in api_kwargs['messages']])
        if not tool:
            gate.arrived.set()
            assert gate.release.wait(30), 'the test never released the model request'
        return _reply(tool=tool and len(s.requests) == 1)

    async def run_agent(runner, message, context_prompt, history, source, session_id, **kwargs):
        s.turns.append(message)
        if message != 'launch':
            return {'final_response': 'ack', 'messages': [], 'api_calls': 1, 'tools': [],
                    'history_offset': len(history), 'session_id': session_id}
        authority, sid = g.secondary, s.sid
        agent = _agent(model)
        if threshold is not None:
            agent.context_compressor.threshold_tokens = threshold(agent)
        s.agents['launch'] = agent

        def turn():
            authority.adopt_agent(sid, authority.executing[sid], agent)
            with (patch('tools.schemas.get_tool_definitions', return_value=agent.tools),
                  patch('tools.schemas.check_toolset_requirements', return_value={})):
                return agent.run_conversation(message)
        result = await asyncio.to_thread(turn)
        s.results['launch'] = result
        return {'final_response': result.get('final_response') or '', 'messages': [], 'api_calls': 2, 'tools': [],
                'history_offset': len(history), 'session_id': session_id}
    monkeypatch.setattr(GatewayRunner, '_run_agent', run_agent)
    await g.start()
    a = g.secondary
    viewer = g.connect(a)
    s.sid = g.create(a, viewer, 'desk', 'gui').session_id
    a.persistence.sessions.update_system_prompt(s.sid, 'Synthetic system prompt.')
    resumed = await viewer.dispatch({'id': 'resume', 'method': 'session.resume', 'params': {'session_id': s.sid}})
    assert 'result' in resumed, resumed
    started = await viewer.dispatch({'id': 'launch', 'method': 'prompt.submit',
                                     'params': {'session_id': s.sid, 'input_id': 'launch', 'text': 'launch'}})
    assert 'result' in started, started
    assert await asyncio.to_thread(gate.arrived.wait, 30), 'the launched turn never reached its hold'
    live = a.sessions[s.sid]
    s.a, s.viewer, s.live, s.source, s.route = a, viewer, live, live.source, live.route
    return s


async def _discord_steering(tmp_path, monkeypatch, *, on=True, shared=False):
    """A Discord DM whose running turn is a real agent, held inside its one tool call; the real ingress, drain and
    native FIFO rows (``native_text_v1``), as a messaging controller runs."""
    from unittest.mock import patch
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.platforms.event import MessageEvent
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.session_ingress_context import native_callback, register_transport_home
    from persistence_assembly import open_persistence, profile_scope
    from plugins.platforms.discord.adapter import DiscordAdapter
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setenv('DISCORD_ALLOWED_USERS', '42,43')
    (tmp_path / 'config.yaml').write_text(json.dumps({'display': {'steer_background_results': on}}))
    gate = SimpleNamespace(arrived=threading.Event(), release=threading.Event())
    _tool_gates['current'] = gate
    s = SimpleNamespace(gate=gate, requests=[], results={}, turns=[])

    def model(api_kwargs):
        s.requests.append([dict(m) for m in api_kwargs['messages']])
        return _reply(tool=len(s.requests) == 1)

    async def run_agent(runner, message, context_prompt, history, source, session_id, **kwargs):
        s.turns.append(message)
        if message != 'running turn':
            return {'final_response': 'ack', 'messages': [], 'api_calls': 1, 'tools': [],
                    'history_offset': len(history), 'session_id': session_id}
        authority = s.authority
        owner = authority.logical_owner(session_id)
        agent = _agent(model)

        def turn():
            authority.adopt_agent(owner, authority.executing[owner], agent)
            with (patch('tools.schemas.get_tool_definitions', return_value=agent.tools),
                  patch('tools.schemas.check_toolset_requirements', return_value={})):
                return agent.run_conversation(message)
        result = await asyncio.to_thread(turn)
        s.results['launch'] = result
        return {'final_response': result.get('final_response') or '', 'messages': [], 'api_calls': 2, 'tools': [],
                'history_offset': len(history), 'session_id': session_id}
    monkeypatch.setattr(GatewayRunner, '_run_agent', run_agent)
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / 'sessions', group_sessions_per_user=not shared))
    db = open_persistence(profile_scope(home=tmp_path))
    authority = s.authority = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id='steer',
                                                                 persistence=db)
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token='fixture-token', typing_indicator=False))
    sent = []

    async def send(*args, **kwargs):
        sent.append((args, kwargs))
        return SimpleNamespace(success=True, message_id=f'sent-{len(sent)}', error=None)
    adapter.send = send
    runner.adapters = {Platform.DISCORD: adapter}
    runner._wire_adapter_handlers(adapter)
    adapter.gateway_runner = runner
    register_transport_home(runner, None, tmp_path)
    chat = {'chat_id': '900', 'chat_type': 'group'} if shared else {'chat_id': '42', 'chat_type': 'dm'}
    source = adapter.build_source(user_id='42', **chat)
    if shared:  # another member spoke first: the route remembers that sender for the results it starts
        first = MessageEvent(text='earlier question', source=adapter.build_source(user_id='43', **chat),
                             message_id='earlier question')
        with native_callback(runner, first, tmp_path):
            await authority.admit_native(first)
        await async_wait_until(lambda: s.turns == ['earlier question'], timeout=30, what='the earlier turn')
        s.other = adapter.build_source(user_id='43', **chat)
    event = MessageEvent(text='running turn', source=source, message_id='running turn')
    with native_callback(runner, event, tmp_path):
        await authority.admit_native(event)
    assert await asyncio.to_thread(gate.arrived.wait, 30), 'the running turn never reached its tool'
    route = runner.session_store._generate_session_key(source)
    sid = runner.session_store.peek_session_id(route)
    owner = authority.logical_owner(sid)
    s.authority, s.a, s.runner, s.source, s.route, s.sid, s.owner, s.sent = (
        authority, authority, runner, source, route, sid, owner, sent)
    s.g = SimpleNamespace(runner=runner)
    return s


async def _card(s, n, body='all checks passed'):
    _complete(_subscribe(s.source, s.route), f'CARD_{n:02d}\n{body}')
    await _notify(s.g.runner)


async def _process(s, n, exit_code=0, output=None):
    text, evt = _job(s.g.runner, s.source, s.route, s.sid, f'proc_{n:02d}', output or f'JOB_{n:02d} output',
                     exit_code)
    assert await s.g.runner._enqueue_process_completion_notification(text, evt) is True


def _rows(s):
    return s.g.rows(s.a, s.sid)


def _automation(s):
    return [row for row in _rows(s) if row.principal_id.startswith('automation:')]


async def _queued(s, count):
    await async_wait_until(lambda: len([r for r in _automation(s) if r.status == 'queued']) == count
                           or sum(len((r.payload.get('local_automation_v1') or {}).get('batch') or ())
                                  for r in _automation(s) if r.status == 'queued') == count,
                           timeout=15, what=f'{count} queued results')


async def _finish(s):
    s.gate.release.set()
    await async_wait_until(lambda: 'launch' in s.results, timeout=30, what='the launched turn to end')


def _second_request_tail(s):
    assert len(s.requests) >= 2, s.requests
    return s.requests[1][-1]


@pytest.mark.asyncio
async def test_queued_results_join_the_running_turn_at_its_next_tool_boundary_and_never_run_again(
        tmp_path, monkeypatch, board):
    from gateway.internal_event_display import proves_internal
    s = await _steering(tmp_path, monkeypatch)
    try:
        await _card(s, 0)
        await _process(s, 1, exit_code=2)
        await _card(s, 2)
        await _queued(s, 3)
        [batch] = [r for r in _automation(s) if r.status == 'queued']
        await _finish(s)
        tail = _second_request_tail(s)
        assert tail['role'] == 'user'
        text = tail['content']
        assert text.startswith('[IMPORTANT: 3 background results arrived while you were working.')
        assert all(marker in text for marker in ('CARD_00', 'JOB_01', 'CARD_02'))
        assert 'continue your current work' in text and 'OUT-OF-BAND USER MESSAGE' not in text
        assert text.count('INTERNAL NOTIFICATION') == 1
        # The row came right after the tool result, as the agent's own turn carried it.
        assert s.requests[1][-2]['role'] == 'tool'
        await s.g.settled(s.a, s.sid, len(_rows(s)))
        assert s.turns == ['launch'], 'a taken result never runs again as its own turn'
        row = s.a.persistence.admissions.get(admission_id=batch.admission_id)
        assert (row.status, row.outcome) == ('terminal', 'steered')
        # Not person input: the turn is not marked as joined by a person.
        assert s.results['launch']['user_intervened'] is False
        [stored] = [m for m in s.results['launch']['messages'] if m.get('content') == text]
        assert stored['display_kind'] == 'internal_notification'
        assert stored['platform_message_id'] == batch.request_id
        assert proves_internal(stored), 'hide_internal_events recognises the row by its provenance'
    finally:
        s.gate.release.set()
        await s.g.stop()


@pytest.mark.asyncio
async def test_with_the_setting_off_results_wait_for_the_turn_to_end(tmp_path, monkeypatch, board):
    s = await _steering(tmp_path, monkeypatch, on=False)
    try:
        await _card(s, 0)
        await _queued(s, 1)
        await _finish(s)
        assert 'CARD_00' not in json.dumps(s.requests[1])
        await async_wait_until(lambda: len(s.turns) == 2, timeout=30, what='the queued result to run')
        assert 'CARD_00' in s.turns[1]
    finally:
        s.gate.release.set()
        await s.g.stop()


@pytest.mark.asyncio
async def test_a_result_queued_behind_a_person_prompt_waits_for_it(tmp_path, monkeypatch, board):
    s = await _steering(tmp_path, monkeypatch)
    try:
        prompt = await s.viewer.dispatch({'id': 'q', 'method': 'prompt.submit', 'params': {
            'session_id': s.sid, 'input_id': 'question', 'text': 'MY_QUESTION'}})
        assert 'result' in prompt, prompt
        await _card(s, 0)
        await _queued(s, 1)
        await _finish(s)
        assert 'CARD_00' not in json.dumps(s.requests[1])
        await async_wait_until(lambda: any('CARD_00' in t for t in s.turns), timeout=30, what='the result to run')
        assert sum('MY_QUESTION' in t for t in s.turns) == 1 and sum('CARD_00' in t for t in s.turns) == 1
        assert s.turns.index(next(t for t in s.turns if 'MY_QUESTION' in t)) <= s.turns.index(
            next(t for t in s.turns if 'CARD_00' in t))
    finally:
        s.gate.release.set()
        await s.g.stop()


@pytest.mark.asyncio
async def test_a_row_a_stop_holds_is_never_taken(tmp_path, monkeypatch, board):
    s = await _steering(tmp_path, monkeypatch)
    try:
        await _card(s, 0)
        await _queued(s, 1)
        [held] = [r for r in _automation(s) if r.status == 'queued']
        s.live.held_requests.add(held.request_id)
        await _finish(s)
        assert 'CARD_00' not in json.dumps(s.requests[1])
        await async_wait_until(lambda: [r.status for r in _rows(s) if r.principal_id != held.principal_id] == [
            'terminal'], timeout=30, what='the launched turn to settle')
        assert s.a.persistence.admissions.get(admission_id=held.admission_id).status == 'queued'
        assert s.turns == ['launch']
    finally:
        s.gate.release.set()
        await s.g.stop()


@pytest.mark.asyncio
async def test_a_turn_that_moved_on_before_the_decision_leaves_the_results_queued_once(tmp_path, monkeypatch,
                                                                                      board):
    from gateway import completion_steering
    monkeypatch.setattr(completion_steering._Ticket, 'accept', lambda self: False)
    s = await _steering(tmp_path, monkeypatch)
    try:
        await _card(s, 0)
        await _queued(s, 1)
        [batch] = [r for r in _automation(s) if r.status == 'queued']
        await _finish(s)
        assert 'CARD_00' not in json.dumps(s.requests[1])
        await async_wait_until(lambda: len(s.turns) == 2, timeout=30, what='the reverted result to run')
        assert 'CARD_00' in s.turns[1]
        await s.g.settled(s.a, s.sid, len(_rows(s)))
        row = s.a.persistence.admissions.get(admission_id=batch.admission_id)
        assert (row.status, row.outcome) == ('terminal', 'completed')
    finally:
        s.gate.release.set()
        await s.g.stop()


@pytest.mark.asyncio
async def test_a_tight_context_shows_actionable_results_first_and_holds_the_rest_for_reading(tmp_path, monkeypatch,
                                                                                            board):
    from gateway.session_authorities import owner_scope
    from gateway.session_context import scoped_current_session_id
    from tests.forked.meta.test_completion_wake_batches import _read
    from agent.model_metadata import CHARS_PER_TOKEN
    from tools.results import budget_for_context_window

    def threshold(agent):
        compressor = agent.context_compressor
        return 1800 + budget_for_context_window(compressor.context_length).turn_budget // CHARS_PER_TOKEN
    s = await _steering(tmp_path, monkeypatch, threshold=threshold)
    try:
        for n in range(4):
            await _card(s, n, 'evidence ' * 300)
        await _process(s, 9, exit_code=1, output='JOB_09 failed ' + 'trace ' * 40)
        await _queued(s, 5)
        await _finish(s)
        text = _second_request_tail(s)['content']
        assert 'JOB_09' in text, 'the failure is chosen first'
        assert 'held:' in text and 'are held for you to read' in text
        handles = [line.split()[1] for line in text.splitlines() if line.startswith('- held:')]
        assert handles
        with owner_scope(s.a), scoped_current_session_id(s.sid):
            bodies = [_read(handle, limit=3000)['output'] for handle in handles]
        assert all(body.startswith('CARD_') or 'CARD_' in body for body in bodies)
    finally:
        s.gate.release.set()
        await s.g.stop()



@pytest.mark.asyncio
async def test_a_messaging_route_takes_its_queued_results_into_the_running_turn(tmp_path, monkeypatch, board):
    s = await _discord_steering(tmp_path, monkeypatch)
    try:
        await _card(s, 0)
        await _process(s, 1)
        store = s.authority.persistence.admissions

        def queued():
            return [r for r in store.list(session_id=s.owner) if r.status == 'queued'
                    and r.principal_id.startswith('automation:')]
        await async_wait_until(lambda: queued() and len((queued()[0].payload['native_text_v1']['automation'].get(
            'batch')) or ()) == 2, timeout=15, what='the batch of two results')
        [batch] = queued()
        await _finish(s)
        text = _second_request_tail(s)['content']
        assert text.startswith('[IMPORTANT: 2 background results arrived while you were working.')
        assert 'CARD_00' in text and 'JOB_01' in text

        def settled():  # a transfer is terminal ``steering`` until the claim's settlement decides it
            row = store.get(admission_id=batch.admission_id)
            return row.outcome != 'steering' and row
        row = await async_wait_until(settled, timeout=30, what='the taken batch to settle')
        assert row.outcome == 'steered'
        assert s.turns == ['running turn']
        assert not any('CARD_00' in json.dumps(call, default=str) for call in s.sent), 'no chat post of a result'
    finally:
        s.gate.release.set()
        s.authority.persistence.close()


def test_a_setting_that_is_not_a_boolean_reads_as_off(tmp_path, caplog):
    from gateway.completion_steering import steering_enabled
    (tmp_path / 'config.yaml').write_text(json.dumps({'display': {'steer_background_results': 'yes'}}))
    assert steering_enabled(tmp_path) is False
    assert 'display.steer_background_results must be true or false' in caplog.text
    (tmp_path / 'config.yaml').write_text(json.dumps({'display': {'steer_background_results': True}}))
    assert steering_enabled(tmp_path) is True



@pytest.mark.asyncio
async def test_on_a_shared_route_another_senders_result_keeps_its_own_turn(tmp_path, monkeypatch, board):
    s = await _discord_steering(tmp_path, monkeypatch, shared=True)
    try:
        text, evt = _job(s.runner, s.other, s.route, s.sid, 'proc_other', 'JOB_OTHER output')
        assert await s.runner._enqueue_process_completion_notification(text, evt) is True
        store = s.authority.persistence.admissions

        def queued():
            return [r for r in store.list(session_id=s.owner) if r.status == 'queued'
                    and r.principal_id.startswith('automation:')]
        await async_wait_until(queued, timeout=15, what='the other sender\'s result')
        [row] = queued()
        assert row.payload['native_text_v1']['source']['user_id'] == '43'
        await _finish(s)
        assert 'JOB_OTHER' not in json.dumps(s.requests[1])
        await async_wait_until(lambda: store.get(admission_id=row.admission_id).outcome == 'completed', timeout=30,
                               what='the result to run as its own turn')
        assert len(s.turns) == 3 and s.turns[2].startswith('[IMPORTANT: 1 background results arrived')
    finally:
        s.gate.release.set()
        s.authority.persistence.close()



@pytest.mark.asyncio
async def test_a_turn_that_ends_before_a_tool_boundary_leaves_the_result_to_its_own_turn_once(tmp_path, monkeypatch,
                                                                                            board):
    s = await _steering(tmp_path, monkeypatch, tool=False)
    try:
        await _card(s, 0)
        await _queued(s, 1)
        [batch] = [r for r in _automation(s) if r.status == 'queued']
        await _finish(s)
        assert len(s.requests) == 1 and 'CARD_00' not in json.dumps(s.requests[0])
        await async_wait_until(lambda: s.a.persistence.admissions.get(admission_id=batch.admission_id).outcome
                               == 'completed', timeout=30, what='the result to run as its own turn')
        assert len(s.turns) == 2 and sum('CARD_00' in t for t in s.turns) == 1
    finally:
        s.gate.release.set()
        await s.g.stop()


@pytest.mark.asyncio
async def test_a_batch_over_the_room_left_delivers_only_its_index_and_read_handles(tmp_path, monkeypatch, board):
    from agent.model_metadata import CHARS_PER_TOKEN
    from gateway.session_authorities import owner_scope
    from gateway.session_context import scoped_current_session_id
    from tests.forked.meta.test_completion_wake_batches import _read
    from tools.results import budget_for_context_window

    def threshold(agent):
        compressor = agent.context_compressor
        return 700 + budget_for_context_window(compressor.context_length).turn_budget // CHARS_PER_TOKEN
    s = await _steering(tmp_path, monkeypatch, threshold=threshold)
    try:
        for n in range(3):
            await _card(s, n, 'evidence ' * 400)
        await _queued(s, 3)
        await _finish(s)
        text = _second_request_tail(s)['content']
        assert '3 background results arrived while you were working. 0 are in this message in full' in text
        assert 'evidence evidence' not in text
        handles = [line.split()[1] for line in text.splitlines() if line.startswith('- held:')]
        assert len(handles) == 3
        with owner_scope(s.a), scoped_current_session_id(s.sid):
            bodies = [_read(handle, limit=3000)['output'] for handle in handles]
        assert [re.search(r'CARD_\d\d', body)[0] for body in bodies] == ['CARD_00', 'CARD_01', 'CARD_02']
        await s.g.settled(s.a, s.sid, len(_rows(s)))
        assert s.turns == ['launch']
    finally:
        s.gate.release.set()
        await s.g.stop()



def _taken_row():
    """The row a running turn takes for one Kanban result, as ``gateway.completion_steering`` composes it."""
    from gateway.completion_steering import _message
    member = {'kind': 'kanban', 'actionable': False, 'label': 'Kanban task t_x completed', 'identity': 'id-1'}
    body = 'STEERED_RESULT card t_x completed, all checks passed'
    taken = [{'request_id': 'id-1', 'admission_id': 'adm-1', 'payload': {
        'text': body + '\n', 'local_automation_v1': {'batch': [{**member, 'span': [0, len(body)]}]}}}]
    return _message(taken, 5000)[0]


def _empty_reply():
    from tests.agent.test_run_agent import _mock_response
    return _mock_response(content='', finish_reason='stop')


@pytest.mark.asyncio
@pytest.mark.parametrize('on', [True, False])
async def test_an_empty_reply_after_taken_results_gets_the_recovery_of_one_after_a_tool(tmp_path, monkeypatch, board,
                                                                                        on):
    """The taken row is not the turn's input: an empty reply after it is retried as after the tool round, not
    taken for a notification turn's quiet "nothing to add" (setting off: the same turn without the row)."""
    s = await _steering(tmp_path, monkeypatch, on=on)
    try:
        later = []

        def model(api_kwargs):
            later.append([dict(m) for m in api_kwargs['messages']])
            return _empty_reply() if len(later) == 1 else _reply(content='FINAL_ANSWER')
        s.agents['launch']._interruptible_api_call = model
        await _card(s, 0)
        await _queued(s, 1)
        await _finish(s)
        result = s.results['launch']
        assert ('background results arrived while you were working' in str(later[0][-1].get('content'))) is on
        assert len(later) == 2 and result['final_response'] == 'FINAL_ANSWER'
        assert result.get('turn_exit_reason') != 'notification_no_reply'
        await s.g.settled(s.a, s.sid, len(_rows(s)))
        assert len(s.turns) == (1 if on else 2)
    finally:
        s.gate.release.set()
        await s.g.stop()


@pytest.mark.parametrize('steered', [True, False])
def test_compaction_after_taken_results_restates_the_persons_request(steered):
    """A compaction after the turn took results restates the person's request as the active one, as it does
    without them; the results row is never taken for the request."""
    from agent.compaction.context_compressor import ContextCompressor, _SUMMARY_END_MARKER, SUMMARY_PREFIX
    from agent.compaction.transcript_anchors import _ensure_compressed_has_user_turn
    from tests.forked.meta.test_compaction_live_wake_inflight import (
        HUMAN_ASK, _compress, _compressor, _text, _tool_pairs)
    row = _taken_row()
    assert row['display_metadata']['joined_running_turn'] is True
    messages = [{'role': 'system', 'content': 'You are Hermes.'},
                {'role': 'user', 'content': 'OLDER_ASK finished long ago'},
                {'role': 'assistant', 'content': 'That earlier work is finished.'},
                {'role': 'user', 'content': HUMAN_ASK}, *_tool_pairs(15),
                *([row] if steered else []), *_tool_pairs(25, start=15)]
    picked = ContextCompressor._find_inflight_user_task(messages)
    assert _text(picked) == HUMAN_ASK
    compressed = _compress(_compressor(), [dict(m) for m in messages])
    _ensure_compressed_has_user_turn(messages, compressed)
    idx = max(i for i, m in enumerate(compressed)
              if SUMMARY_PREFIX[:60] in _text(m) or _SUMMARY_END_MARKER in _text(m))
    after = _text(compressed[idx]).split(_SUMMARY_END_MARKER)[-1] + ''.join(
        _text(m) for m in compressed[idx + 1:] if m.get('role') == 'user')
    assert HUMAN_ASK in after and 'STEERED_RESULT' not in after


@pytest.mark.asyncio
async def test_taken_results_are_stored_before_the_next_model_request(tmp_path, monkeypatch, board):
    """A process that dies during the request that follows the take leaves the results in the transcript."""
    s = await _steering(tmp_path, monkeypatch)
    try:
        agent = s.agents['launch']
        stored, real = [], agent._flush_messages_to_session_db

        def flush(messages, conversation_history=None):
            stored.append(any('background results arrived while you were working' in str(m.get('content'))
                              for m in messages if isinstance(m, dict) and m.get('role') == 'user'))
            return real(messages, conversation_history)
        agent._flush_messages_to_session_db = flush
        at_request = []

        def model(api_kwargs):
            at_request.append(any(stored))
            return _reply(content='done')
        agent._interruptible_api_call = model
        await _card(s, 0)
        await _queued(s, 1)
        stored.clear()
        await _finish(s)
        assert at_request == [True], 'the row was written before the request that carries it'
    finally:
        s.gate.release.set()
        await s.g.stop()



@pytest.mark.parametrize('ask', ['person', 'wake'])
@pytest.mark.parametrize('taken', [True, False])
def test_every_compaction_after_taken_results_restates_the_turns_own_request(live_agent, taken, ask):
    """Through the agent's own compaction path (a real agent and store, the trigger of a 100k model), a turn that took
    results and then compacts three times restates its own request (a person's, or the wake it answers) after every
    handoff, as it does without the row, also when a compaction folds its summary into the results row."""
    from agent.compaction.context_compressor import _INFLIGHT_TASK_REPLAY_HEADER, _SUMMARY_END_MARKER, SUMMARY_PREFIX
    from agent.turn_iteration_prep import prepare_iteration
    from agent.compaction.turn.preflight_flow import TurnCompactionGuard
    from agent.compaction.turn.preflight_flow import compress_after_tool_results
    from persistence.conversation.messages import NewMessage
    from tests.forked.meta.test_compaction_live_wake_inflight import (
        HUMAN_ASK, LIVE_WAKE, _after_handoff, _over_the_threshold, _report_usage, _request, _stamped, _text, _wake)
    request, row = (HUMAN_ASK, {'role': 'user', 'content': HUMAN_ASK}) if ask == 'person' else (LIVE_WAKE, _wake(LIVE_WAKE))
    db, agent = live_agent
    history = _stamped([{'role': 'user', 'content': 'OLDER_ASK finished long ago'},
                        {'role': 'assistant', 'content': 'That earlier work is finished.'}])
    db.messages.compact('sid', [NewMessage.from_live(m) for m in history])
    agent._persist_user_message_idx = len(history)
    messages = [*history, *_stamped([row])]
    conversation_history, idx, folded = history, len(history), []
    guard = TurnCompactionGuard()
    for n in range(3):
        rounds = _over_the_threshold(agent, messages, start=200 + 400 * n, saves=(n == 0))
        if n == 0 and taken:
            rounds = [*rounds[:-2], *_stamped([_taken_row()]), *rounds[-2:]]
        _report_usage(agent, [*messages, *rounds[:-2]])
        verdict = compress_after_tool_results(
            agent, turn_compaction_guard=guard, messages=[*messages, *rounds], system_message='', user_message=request, active_system_prompt='',
            conversation_history=conversation_history, compression_attempts=0, max_compression_attempts=3,
            effective_task_id='sid', final_response=None, turn_exit_reason=None, current_turn_user_idx=idx)
        rows = verdict.messages
        at = max(i for i, m in enumerate(rows) if SUMMARY_PREFIX[:60] in _text(m) or _SUMMARY_END_MARKER in _text(m))
        folded.append('STEERED_RESULT' in _text(rows[at]))
        ready = prepare_iteration(agent, messages=rows, api_call_count=1, user_message=request,
                                  current_turn_user_idx=verdict.current_turn_user_idx)
        sent = _after_handoff(_request(agent, ready))
        assert _INFLIGHT_TASK_REPLAY_HEADER in sent, (n, sent[:400])
        assert sent.split(_INFLIGHT_TASK_REPLAY_HEADER, 1)[1].strip().startswith(request), (n, sent[:400])
        messages, conversation_history, idx = rows, verdict.conversation_history, verdict.current_turn_user_idx
    assert any(folded) is taken, 'the run reaches the layout where a summary folds into the results row'

# FORK-FILE gateway-human-turn-unarchive
"""New deliveries, not wakes or old history, return an archived conversation unread."""
import asyncio
from contextvars import copy_context
from unittest.mock import AsyncMock

import pytest

from cron.scheduler_delivery import _deliver_result
from gateway import session_cron
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.session_automation import admit_route_wake
from gateway.session_contract import SessionRef, Submission
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import SessionQuery, SessionWindow
from persistence_assembly import close_stores_under
from tests.fixtures.storage_read import transcript_rows
from tests.gateway.test_completion_fold import _discord_session
from tests.gateway.test_session_end_delegations import _local
from tests.gateway.test_unviewed_completion_notes import _compress, _restart
from tests.gateway.test_unviewed_completion_resumes_parent import _wake

pytestmark = pytest.mark.asyncio


def listed(store, sid):
    return next((entry for entry in store.sessions.list_sessions(SessionQuery(), SessionWindow(limit=50))
                 if entry.session.session_id == sid), None)


def archive(store, sid):
    store.sessions.set_read(sid, True)
    store.sessions.set_archived(sid, True)
    assert listed(store, sid) is None and store.sessions.get(sid).archived


def returned(store, sid):
    entry = listed(store, sid)
    assert entry and entry.unread
    for segment in store.lineage.lineage(sid):
        row = store.sessions.get(segment)
        assert not row.archived and not row.auto_archived and row.last_read_at == 0


async def discord(tmp_path, monkeypatch):
    authority, human, complete, queued = await _discord_session(tmp_path, monkeypatch)
    store = authority.persistence
    from gateway.platforms.base import SendResult
    monkeypatch.setattr(authority.runner.adapters[Platform.DISCORD], 'send',
                        AsyncMock(return_value=SendResult(success=True, message_id='reply')))
    first, = queued()
    root = first.target_session_id
    ref = SessionRef(authority.profile_id, root)
    claim = store.admissions.claim(epoch=authority.epoch, session_id=root)
    store.admissions.settle(epoch=authority.epoch, admission_id=claim.admission_id,
                            generation=claim.generation, outcome='completed')
    store.messages.append(root, NewMessage(role='user', content='earlier'))
    child = root + '-tip'
    store.lineage.publish_compression_child(root, CompressionChild(session_id=child, source='discord'),
                                            [NewMessage(role='user', content='summary')],
                                            require_compression_lease=False)
    route = authority.sessions[root].route
    assert authority.runner.session_store.advance_compression_session(route, root, child)
    return authority, ref, child, human, complete


@pytest.mark.parametrize('surface', ['local', 'discord'])
async def test_results_stay_notes_until_a_person_replies(tmp_path, monkeypatch, surface):
    if surface == 'discord':
        authority, ref, target, human, complete = await discord(tmp_path, monkeypatch)
        runner = authority.runner
    else:
        runner, authority, ref, actor = await _local(tmp_path, monkeypatch)
        target = ref.session_id

        async def complete(name):
            await _wake(runner, ref, authority.sessions[ref.session_id], target, 'process', name)

        async def human(text):
            await authority.submit(actor, Submission('person', ref, {'text': text}, 'queue'), resumes_hold=True)

    try:
        archive(authority.persistence, target)
        model = AsyncMock(return_value={'final_response': 'ack', 'messages': [], 'api_calls': 1, 'tools': []})
        monkeypatch.setattr(runner, '_run_agent', model)
        await complete('job_one')
        await authority._drain(ref)
        assert not model.await_count
        if surface == 'discord':
            runner.adapters[Platform.DISCORD].send.assert_not_awaited()
        returned(authority.persistence, target)
        if surface == 'local':
            runner, authority = await _restart(tmp_path, monkeypatch, authority)
            monkeypatch.setattr(runner, '_run_agent', model)
        store = authority.persistence
        store.sessions.set_read(target, True)
        await complete('job_two')
        await authority._drain(ref)
        assert not model.await_count
        notes = [r for r in transcript_rows(store, target) if (r.get('display_metadata') or {}).get('completion_note')]
        assert len(notes) == 2 and 'job_one' in notes[0]['content'] and 'job_two' in notes[1]['content']
        archive(store, target)
        await complete('job_two')
        await authority._drain(ref)
        assert store.sessions.get(target).archived
        await human('resume work')
        await authority._drain(ref)
        assert not store.sessions.get(target).archived and model.await_count == 1
        await complete('job_three')
        await authority._drain(ref)
        assert model.await_count == 2
    finally:
        close_stores_under(tmp_path)


@pytest.mark.parametrize('surface', ['local', 'discord'])
@pytest.mark.parametrize('answer', ['[SILENT]', 'NO_REPLY', '   ', 'report ready'])
async def test_only_a_final_reply_returns_the_chat(tmp_path, monkeypatch, surface, answer):
    if surface == 'discord':
        authority, ref, target, _, _ = await discord(tmp_path, monkeypatch)
        runner = authority.runner
    else:
        runner, authority, ref, _ = await _local(tmp_path, monkeypatch)
        target = ref.session_id
    try:
        store, live = authority.persistence, authority.sessions[ref.session_id]
        adapter = runner._adapter_for_source(live.source)
        archive(store, target)
        observed = []
        if surface == 'discord':
            adapter.send.reset_mock()

        async def model(**kwargs):
            observed.append(store.sessions.get(target).archived)
            return {'final_response': answer, 'messages': [], 'api_calls': 1, 'tools': [], 'session_id': target}

        monkeypatch.setattr(runner, '_run_agent', model)
        async def wake():
            assert await admit_route_wake(runner, adapter, live.source, 'check for changes', 'plugin', request_id='wake')
            await authority._drain(ref)

        await wake()
        assert observed == [True]
        if surface == 'discord' and answer in ('[SILENT]', 'NO_REPLY'):
            adapter.send.assert_not_awaited()
        if answer == 'report ready':
            returned(store, target)
            archive(store, target)
            await wake()
            assert observed == [True]
            if surface == 'discord':
                assert adapter.send.await_count == 1
        assert store.sessions.get(target).archived
    finally:
        close_stores_under(tmp_path)


@pytest.mark.parametrize('surface', ['local', 'discord'])
@pytest.mark.parametrize('failure', ['raises', 'error', 'answer'])
async def test_a_failure_reply_returns_the_chat(tmp_path, monkeypatch, surface, failure):
    from gateway.run_turn_runner import TurnRunner

    if surface == 'discord':
        authority, ref, target, *_ = await discord(tmp_path, monkeypatch)
        runner = authority.runner
    else:
        runner, authority, ref, _ = await _local(tmp_path, monkeypatch)
        target = ref.session_id
    store, live = authority.persistence, authority.sessions[ref.session_id]
    frames = []
    live.event_stream.observers.add(frames.append)
    try:
        # Keep TurnRunner.run_sync: it records the raw receipt before the gateway shapes the reply.
        def fail(turn):
            if failure == 'raises':
                raise RuntimeError('fixture provider unavailable')
            return {'final_response': 'Request refused.' if failure == 'answer' else '',
                    'messages': [], 'api_calls': 1, 'tools': [], 'failed': True, 'completed': False,
                    'error': 'fixture provider unavailable', 'session_id': target}

        monkeypatch.setattr(TurnRunner, '_run_sync_scoped', fail)
        archive(store, target)
        adapter = runner._adapter_for_source(live.source)
        assert await admit_route_wake(runner, adapter, live.source, 'check', 'plugin', request_id='wake')
        await authority._drain(ref)
        reply, = [f['params']['payload'] for f in frames if f['params']['type'] == 'message.complete']
        assert reply['status'] == 'error' and reply['text'].strip()
        if surface == 'discord':
            assert any(reply['text'].splitlines()[0] in (call.kwargs.get('content') or call.args[1])
                       for call in adapter.send.await_args_list)
        if failure != 'answer':
            receipt = store.admissions.settled_result(admission_id=reply['admission_id'])
            assert not receipt.result['result']['final_response']
        returned(store, target)
    finally:
        live.event_stream.observers.discard(frames.append)
        close_stores_under(tmp_path)


@pytest.mark.parametrize('surface', ['local', 'discord'])
@pytest.mark.parametrize('order', ['after', 'before', 'cancelled', 'queued_before', 'result_ahead'])
async def test_only_a_post_archive_message_accepted_resumes_work(tmp_path, monkeypatch, surface, order):
    from gateway.run_turn_runner import TurnRunner

    if surface == 'discord':
        authority, ref, target, human, complete = await discord(tmp_path, monkeypatch)
        runner = authority.runner
    else:
        runner, authority, ref, actor = await _local(tmp_path, monkeypatch)
        target = ref.session_id

        async def human(text):
            await authority.submit(actor, Submission(text, ref, {'text': text}, 'queue'), resumes_hold=True)

        async def complete(name):
            await _wake(runner, ref, authority.sessions[ref.session_id], target, 'process', name)

    store, turns = authority.persistence, []
    loop = asyncio.get_running_loop()
    try:
        async def during_answer():
            if order == 'before':
                await human('second')
            archive(store, target)
            if order == 'result_ahead':
                await complete('already_waiting')
            if order != 'before':
                await human('second')
            if order == 'cancelled':
                pending, = [r for r in store.admissions.list(session_id=ref.session_id) if r.status == 'queued']
                store.admissions.cancel(epoch=authority.epoch, admission_id=pending.admission_id)

        def answer(turn):
            turns.append(turn._ctx.message)
            if len(turns) == 1 and order != 'queued_before':
                asyncio.run_coroutine_threadsafe(during_answer(), loop).result()
            return {'final_response': 'answer', 'messages': [], 'api_calls': 1, 'tools': [], 'session_id': target}

        monkeypatch.setattr(TurnRunner, '_run_sync_scoped', answer)
        await human('first')
        if order == 'queued_before':
            archive(store, target)
        await authority._drain(ref)
        expected = 1 if order in ('cancelled', 'queued_before') else 2
        if order == 'result_ahead':  # the app may coalesce a result with a queued prompt
            assert len(turns) in (2, 3) and any('second' in turn for turn in turns), turns
            assert not any((r.get('display_metadata') or {}).get('completion_note')
                           for r in transcript_rows(store, target)), turns
            expected = len(turns)
        assert len(turns) == expected
        assert not store.sessions.get(target).archived
        await complete('later_job')
        await authority._drain(ref)
        if order in ('after', 'cancelled', 'result_ahead'):
            assert len(turns) == expected + 1
            assert not any((r.get('display_metadata') or {}).get('completion_note')
                           for r in transcript_rows(store, target))
        else:
            assert len(turns) == expected
            assert any('later_job' in r['content'] for r in transcript_rows(store, target))
    finally:
        close_stores_under(tmp_path)


@pytest.mark.usefixtures('authority_cwd_in_tmp')
@pytest.mark.parametrize('path', ['steer', 'interrupt', 'priority-steer', 'priority-interrupt', '/steer',
                                  'session.steer', 'session.redirect', 'latched', 'prompt.steer_queued'])
@pytest.mark.parametrize('order', ['after', 'before', 'wake', 'never'])
async def test_joined_text_counts_when_accepted(tmp_path, monkeypatch, path, order):
    from gateway.platforms.event import MessageEvent
    from gateway.session_controls import AuthorityConnection
    from gateway.session_ingress_context import native_callback
    from tests.waiting import DEFAULT_TIMEOUT, async_wait_until

    # Real adapter callbacks originate outside the drain; a priority follow-up can inherit its context.
    inbound = copy_context()
    native = path in ('steer', 'interrupt', '/steer', 'priority-steer', 'priority-interrupt')
    if native:
        authority, ref, target, human, complete = await discord(tmp_path, monkeypatch)
        runner = authority.runner
        runner._busy_input_mode = 'interrupt' if path.endswith('interrupt') else 'steer'
    else:
        runner, authority, ref, actor = await _local(tmp_path, monkeypatch)
        target = ref.session_id
        conn = AuthorityConnection(authority, object(), {
            'provider': 'local', 'user_id': actor.subject, 'profile_id': authority.profile_id,
            'instance_id': authority.instance_id, 'capabilities': actor.capabilities | {'session:control'}})

        async def rpc(method, **params):
            reply = await conn.dispatch({'id': method, 'method': method, 'params': {'session_id': target, **params}})
            assert 'result' in reply, reply
            return reply['result']

        async def human(text):
            return await rpc('prompt.submit', input_id=text, text=text)

        async def complete(name):
            await _wake(runner, ref, live, target, 'process', name)

    store, live = authority.persistence, authority.sessions[ref.session_id]
    loop, turns, joined = asyncio.get_running_loop(), [], []
    redirect = path.endswith('interrupt') or path == 'session.redirect'

    async def typed(agent):
        if path != 'latched':
            await async_wait_until(lambda: runner._peek_session_state(live.route).turn.agent is agent,
                                   what='the running turn to adopt its agent')
        if order == 'after':
            archive(store, target)
        if native:
            source = runner.adapters[Platform.DISCORD].build_source(chat_id='42', chat_type='dm', user_id='42')
            event = MessageEvent(text='/steer second' if path == '/steer' else 'second', source=source, message_id='second')
            with native_callback(runner, event, tmp_path):
                await runner._handle_message(event)
        elif path == 'prompt.steer_queued':
            receipt = await human('second')
            if order == 'before':
                archive(store, target)  # transferring earlier text is not a second acceptance
            await rpc(path, admission_id=receipt['admission_id'])
        else:
            method = 'session.steer' if path == 'latched' else path
            result = await rpc(method, text='second', execution_generation=authority._handle(ref).execution_generation)
            if path == 'latched':
                assert target in authority.pending_steers
            assert result['status'] == ('redirected' if redirect else 'queued')
        if order == 'before' and path != 'prompt.steer_queued':
            archive(store, target)

    if path == 'latched':
        from gateway.run_turn_runner import TurnRunner
        run = TurnRunner._run_sync_scoped

        def before_build(turn):
            if not turns:
                inbound.run(asyncio.run_coroutine_threadsafe, typed(None), loop).result(DEFAULT_TIMEOUT)
            return run(turn)

        monkeypatch.setattr(TurnRunner, '_run_sync_scoped', before_build)

    def model(agent, *args, **kwargs):
        turns.append(1)
        if len(turns) == 1:
            if redirect:
                agent._model_request_active.set()
            try:
                if path != 'latched':
                    context = copy_context() if path.startswith('priority-') else inbound
                    context.run(asyncio.run_coroutine_threadsafe, typed(agent), loop).result(DEFAULT_TIMEOUT)
                joined.append(agent._drain_pending_redirect() if redirect else agent._drain_pending_steer())
            finally:
                agent.clear_interrupt()
                agent._model_request_active.clear()
        return {'final_response': 'answer', 'messages': [], 'api_calls': 1, 'completed': True}

    try:
        monkeypatch.setattr(runner, '_resolve_session_agent_runtime', lambda **_: (
            'fixture', {'provider': 'custom', 'base_url': 'http://127.0.0.1:1/v1', 'api_key': 'fixture'}))
        monkeypatch.setattr('agent.conversation_loop.run_conversation', model)
        if not native:
            await rpc('session.resume')
        if order == 'wake':
            archive(store, target)
            assert await admit_route_wake(runner, runner._adapter_for_source(live.source), live.source,
                                          'check', 'plugin', request_id='wake')
        else:
            await human('first')
        await authority._drain(ref)
        assert len(joined) == 1 and joined[0].endswith('second'), joined
        assert len(turns) == 1 and not store.sessions.get(target).archived
        await complete('later_job')
        await authority._drain(ref)
        notes = [r for r in transcript_rows(store, target) if (r.get('display_metadata') or {}).get('completion_note')]
        if order == 'before':
            assert len(turns) == 1 and len(notes) == 1 and 'later_job' in notes[0]['content']
        else:
            assert len(turns) == 2 and not notes
    finally:
        if not native:
            await conn.close()
        close_stores_under(tmp_path)


@pytest.mark.parametrize('surface', ['local', 'discord'])
async def test_interrupted_reply_still_resumes_results(tmp_path, monkeypatch, surface):
    if surface == 'discord':
        authority, ref, target, human, complete = await discord(tmp_path, monkeypatch)
        runner = authority.runner
    else:
        runner, authority, ref, actor = await _local(tmp_path, monkeypatch)
        target = ref.session_id

        async def human(text):
            await authority.submit(actor, Submission('reply', ref, {'text': text}, 'queue'), resumes_hold=True)

        async def complete(name):
            await _wake(runner, ref, authority.sessions[target], target, 'process', name)

    model = AsyncMock(return_value={'final_response': 'answer', 'messages': [], 'api_calls': 1, 'tools': []})
    try:
        store = authority.persistence
        monkeypatch.setattr(runner, '_run_agent', model)
        archive(store, target)
        await complete('first_job')
        await authority._drain(ref)
        returned(store, target)
        await human('carry on')
        claim = store.admissions.claim(epoch=authority.epoch, session_id=ref.session_id)
        if surface == 'local':
            runner, authority = await _restart(tmp_path, monkeypatch, authority)
            store = authority.persistence
            monkeypatch.setattr(runner, '_run_agent', model)
            assert store.admissions.get(admission_id=claim.admission_id).status == 'unknown'
            await authority.resolve_unknown_as_owner(ref, claim.admission_id, claim.generation)
        else:
            store.admissions.mark_unknown(epoch=authority.epoch, admission_id=claim.admission_id,
                                          generation=claim.generation)
            await authority._drain(ref)
        assert store.admissions.get(admission_id=claim.admission_id).outcome == 'interrupted'
        model.assert_not_awaited()
        await complete('later_job')
        await authority._drain(ref)
        model.assert_awaited_once()
    finally:
        close_stores_under(tmp_path)


async def test_chat_archived_before_upgrade_stays_parked_after_its_first_note(tmp_path, monkeypatch):
    from tests.fixtures.storage_holder import raw_holder

    runner, authority, ref, actor = await _local(tmp_path, monkeypatch)
    store, sid = authority.persistence, ref.session_id
    model = AsyncMock(return_value={'final_response': 'answer', 'messages': [], 'api_calls': 1, 'tools': []})
    try:
        monkeypatch.setattr(runner, '_run_agent', model)
        raw_holder(store)._execute_write(lambda conn: conn.execute('UPDATE sessions SET archived=1 WHERE id=?', (sid,)))
        runner, authority = await _restart(tmp_path, monkeypatch, authority)
        store = authority.persistence
        monkeypatch.setattr(runner, '_run_agent', model)
        for name in ('one', 'two'):
            await _wake(runner, ref, authority.sessions[sid], sid, 'process', name)
            await authority._drain(ref)
            returned(store, sid)
        model.assert_not_awaited()
        assert sum(bool((r.get('display_metadata') or {}).get('completion_note'))
                   for r in transcript_rows(store, sid)) == 2
        await authority.submit(actor, Submission('own', ref, {'text': 'continue'}, 'queue'), resumes_hold=True)
        await authority._drain(ref)
        await _wake(runner, ref, authority.sessions[sid], sid, 'process', 'three')
        await authority._drain(ref)
        assert model.await_count == 2
    finally:
        close_stores_under(tmp_path)


async def test_archived_result_waits_as_a_note_even_with_background_steering(tmp_path, monkeypatch):
    from tests.forked.meta.test_completion_batch_steering import _finish, _process, _queued, _rows, _steering

    s = await _steering(tmp_path, monkeypatch)
    try:
        archive(s.a.persistence, s.sid)
        await _process(s, 1)
        await _queued(s, 1)
        await _finish(s)
        await s.g.settled(s.a, s.sid, len(_rows(s)))
        assert s.turns == ['launch'] and 'JOB_01' not in str(s.requests[1])
        note, = [r for r in transcript_rows(s.a.persistence, s.sid) if (r.get('display_metadata') or {}).get('completion_note')]
        assert 'JOB_01' in note['content']
    finally:
        s.gate.release.set()
        await s.g.stop()


@pytest.mark.parametrize('delivery', ['reply', 'notes'])
async def test_after_a_local_reset_results_belong_to_the_current_chat(tmp_path, monkeypatch, delivery):
    from gateway.run_turn_runner import TurnRunner
    from gateway.session_automation import reset_and_rehome_messages

    runner, authority, ref, actor = await _local(tmp_path, monkeypatch)
    store, live = authority.persistence, authority.sessions[ref.session_id]
    turns = []
    try:
        entry, release = await reset_and_rehome_messages(runner, live.route, ref.session_id)
        release()
        target = entry.session_id
        assert target != ref.session_id

        def answer(turn):
            turns.append(turn._ctx.session_id)
            return {'final_response': 'ready', 'messages': [], 'api_calls': 1, 'tools': [], 'session_id': target}

        monkeypatch.setattr(TurnRunner, '_run_sync_scoped', answer)
        await authority.submit(actor, Submission('work', ref, {'text': 'work'}, 'queue'), resumes_hold=True)
        await authority._drain(ref)
        assert turns == [target]
        archive(store, target)
        if delivery == 'reply':
            assert await admit_route_wake(runner, runner._adapter_for_source(live.source), live.source,
                                          'check', 'plugin', request_id='wake')
            await authority._drain(ref)
            assert turns == [target, target]
        else:
            for name in ('one', 'two'):
                await _wake(runner, ref, live, target, 'process', name)
                await authority._drain(ref)
            assert turns == [target]
            assert sum(bool((r.get('display_metadata') or {}).get('completion_note'))
                       for r in transcript_rows(store, target)) == 2
        returned(store, target)
    finally:
        close_stores_under(tmp_path)


@pytest.mark.parametrize('kind', ['gave_up', 'crashed', 'timed_out'])
async def test_only_a_terminal_kanban_diagnostic_returns_the_chat(tmp_path, monkeypatch, kind):
    from gateway.completion_batches import kanban_member
    from gateway.wake import deliver_wake

    runner, authority, ref, _ = await _local(tmp_path, monkeypatch)
    store, source = authority.persistence, authority.sessions[ref.session_id].source
    try:
        archive(store, ref.session_id)
        text = 'Task state changed'
        member = kanban_member('', 't_local', 'report', {kind})
        await deliver_wake(runner._delivery_adapter_for(source), source=source, text=text,
                           notification_category='diagnostic', batch=[('board:t_local:2', member, text, text)])
        await authority._drain(ref)
        note, = [r for r in transcript_rows(store, ref.session_id) if text in r['content']]
        assert note['display_metadata']['completion_note']
        if kind == 'gave_up':
            returned(store, ref.session_id)
        else:
            assert store.sessions.get(ref.session_id).archived
    finally:
        close_stores_under(tmp_path)


async def test_archive_during_a_human_turn(tmp_path, monkeypatch):
    runner, authority, ref, actor = await _local(tmp_path, monkeypatch)
    store = authority.persistence
    try:
        async def model(**kwargs):
            archive(store, ref.session_id)
            return {'final_response': 'finished', 'messages': [], 'api_calls': 1, 'tools': [],
                    'session_id': ref.session_id}

        monkeypatch.setattr(runner, '_run_agent', model)
        await authority.submit(actor, Submission('start', ref, {'text': 'do work'}, 'queue'), resumes_hold=True)
        await authority._drain(ref)
        returned(store, ref.session_id)
    finally:
        close_stores_under(tmp_path)


@pytest.mark.parametrize('failed', [False, True])
@pytest.mark.parametrize('surface', ['local', 'discord'])
async def test_cron_delivery_and_retry(tmp_path, monkeypatch, surface, failed):
    if surface == 'discord':
        authority, ref, target, _, _ = await discord(tmp_path, monkeypatch)
        origin = {'platform': 'discord', 'chat_id': '42', 'user_id': '42'}
        cfg = GatewayConfig(platforms={Platform.DISCORD: PlatformConfig(enabled=True, token='fixture')})
        monkeypatch.setattr('gateway.config.load_gateway_config', lambda: cfg)
        send = AsyncMock(return_value={'success': True, 'message_id': 'sent'})
        monkeypatch.setattr('gateway.outbound.send._send_to_platform', send)
    else:
        _, authority, ref, _ = await _local(tmp_path, monkeypatch)
        target = ref.session_id
        origin = {'platform': 'local', 'chat_id': target}
        _compress(authority.runner, authority, ref, target, 'chat-tip')
        target = 'chat-tip'
    session_cron.bind_owner(authority)
    try:
        store = authority.persistence
        async def fire(execution):
            job = {'id': 'job', 'execution_id': execution, 'deliver': 'origin', 'origin': origin}
            assert await asyncio.to_thread(_deliver_result, job, 'daily report', for_failure=failed) is None
            await authority._drain(ref)

        archive(store, target)
        await fire('one')
        returned(store, target)
        if surface == 'discord':
            send.assert_awaited_once()
        if surface == 'local':
            _compress(authority.runner, authority, ref, target, 'next-tip')
            target = 'next-tip'
        archive(store, target)
        await fire('one')
        assert store.sessions.get(target).archived
        await fire('two')
        returned(store, target)
        assert sum('daily report' in str(r['content']) for sid in store.lineage.lineage(target)
                   for r in transcript_rows(store, sid)) == 2
    finally:
        session_cron.unbind_owner(authority)
        close_stores_under(tmp_path)


@pytest.mark.parametrize('archived, mirror', [(False, True), (True, True), (True, False)])
async def test_discord_brief_during_an_agent_lease(tmp_path, monkeypatch, archived, mirror):
    (tmp_path / 'config.yaml').write_text(f'cron:\n  mirror_delivery: {str(mirror).lower()}\n')
    authority, ref, target, human, _ = await discord(tmp_path, monkeypatch)
    store, runner = authority.persistence, authority.runner
    cfg = GatewayConfig(platforms={Platform.DISCORD: PlatformConfig(enabled=True, token='fixture')})
    monkeypatch.setattr('gateway.config.load_gateway_config', lambda: cfg)
    send = AsyncMock(return_value={'success': True, 'message_id': 'sent'})
    monkeypatch.setattr('gateway.outbound.send._send_to_platform', send)
    job = {'id': 'job', 'execution_id': 'one', 'deliver': 'origin',
           'origin': {'platform': 'discord', 'chat_id': '42', 'user_id': '42'}}
    observed = []
    try:
        def model(agent, *_args, **_kwargs):
            if archived:
                archive(store, target)
            leased = store.coordination.list_active_turn_lease_ids()
            error = _deliver_result(job, 'daily report')
            observed.append((leased, error, store.sessions.get(target).archived))
            return {'final_response': 'answer', 'messages': [], 'api_calls': 1, 'completed': True}

        monkeypatch.setattr(runner, '_resolve_session_agent_runtime', lambda **_: (
            'fixture', {'provider': 'custom', 'base_url': 'http://127.0.0.1:1/v1', 'api_key': 'fixture'}))
        monkeypatch.setattr('agent.conversation_loop.run_conversation', model)
        await human('work')
        await authority._drain(ref)
        assert observed == [((ref.session_id,), None, False)]
        send.assert_awaited_once()
        assert sum('daily report' in str(r['content']) for r in transcript_rows(store, target)) == 1
        if archived:
            returned(store, target)
        archive(store, target)
        assert await asyncio.to_thread(_deliver_result, job, 'daily report') is None
        assert store.sessions.get(target).archived
        assert sum('daily report' in str(r['content']) for r in transcript_rows(store, target)) == 1
    finally:
        close_stores_under(tmp_path)


async def test_a_permanent_discord_mirror_failure_is_visible(tmp_path, monkeypatch, caplog):
    from persistence.sqlite.conversation.messages import SQLiteMessageRepository

    authority, _, target, *_ = await discord(tmp_path, monkeypatch)
    cfg = GatewayConfig(platforms={Platform.DISCORD: PlatformConfig(enabled=True, token='fixture')})
    monkeypatch.setattr('gateway.config.load_gateway_config', lambda: cfg)
    send = AsyncMock(return_value={'success': True, 'message_id': 'sent'})
    monkeypatch.setattr('gateway.outbound.send._send_to_platform', send)
    try:
        archive(authority.persistence, target)

        def refuse(*args, **kwargs):
            raise OSError('fixture storage failure')

        monkeypatch.setattr(SQLiteMessageRepository, 'append_completion_note', refuse)
        job = {'id': 'brief-job', 'execution_id': 'one', 'deliver': 'origin',
               'origin': {'platform': 'discord', 'chat_id': '42', 'user_id': '42'}}
        assert await asyncio.to_thread(_deliver_result, job, 'daily report') is None
        send.assert_awaited_once()
        assert authority.persistence.sessions.get(target).archived
        assert any('brief-job' in r.getMessage() and 'mirror' in r.getMessage() and r.levelname == 'WARNING'
                   for r in caplog.records)
    finally:
        close_stores_under(tmp_path)


async def test_inbox_files_the_run_not_the_origin(tmp_path, monkeypatch):
    from cron.inbox import INBOX_MARKER
    from tests.gateway.test_session_inbox import _filed_run

    _, authority, ref, _ = await _local(tmp_path, monkeypatch)
    store = authority.persistence
    try:
        sid = _filed_run(authority, tmp_path)
        store.admissions.admit(epoch=authority.epoch, principal_id='cron-owner', session_id=sid,
                               request_id='cron:job-1:fire-1', payload={'text': ''})
        store.sessions.patch_model_config(sid, {INBOX_MARKER: None})
        archive(store, ref.session_id)
        job = {'id': 'job-1', 'execution_id': 'fire-1', 'deliver': 'inbox',
               'origin': {'platform': 'local', 'chat_id': ref.session_id}}
        assert await asyncio.to_thread(_deliver_result, job, 'inbox report') is None
        assert store.sessions.get(sid).model_config[INBOX_MARKER]['preview'] == 'inbox report'
        assert store.sessions.get(ref.session_id).archived
        assert not store.admissions.list(session_id=ref.session_id)
    finally:
        close_stores_under(tmp_path)


async def test_existing_delivery_and_interim_progress_do_not_return_a_chat(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from gateway.wake import persist_delegation_delivery

    runner, authority, ref, _ = await _local(tmp_path, monkeypatch)
    store = authority.persistence
    adapter = SimpleNamespace(_ensure_store=lambda: store, _store_beside=lambda db: db)

    async def deliver(unit, **extras):
        await persist_delegation_delivery(adapter, text='result', session_id=ref.session_id,
                                          evt={'delegation_id': unit, **extras})

    try:
        await deliver('old')
        archive(store, ref.session_id)
        _compress(runner, authority, ref, ref.session_id, 'later')
        await deliver('old')
        await deliver('new', task_failure_notice=True, results=[{'task_index': 0, 'status': 'failed'}])
        assert store.sessions.get('later').archived and len(transcript_rows(store, 'later')) == 2
        await deliver('new')
        returned(store, 'later')
        archive(store, 'later')
        await deliver('new')
        assert store.sessions.get('later').archived and len(transcript_rows(store, 'later')) == 3
    finally:
        close_stores_under(tmp_path)


async def test_closed_archive_keeps_the_whole_mixed_batch_as_a_note(tmp_path, monkeypatch):
    from gateway.completion_batches import kanban_member
    from gateway.session_viewer_close import close_viewer_session
    from gateway.wake import _local_receipt
    from tests.gateway.test_unviewed_delegation_failure_turn import _batch

    runner, authority, ref, _ = await _local(tmp_path, monkeypatch)
    store, sid = authority.persistence, ref.session_id
    live = authority.sessions[sid]
    model = AsyncMock(return_value={'final_response': 'unexpected', 'messages': []})
    monkeypatch.setattr(runner, '_run_agent', model)
    try:
        archive(store, sid)
        notice = dict(_batch(live.route, 'interim', 'error'), parent_session_id=sid,
                      task_failure_notice=True, status='running')
        notice.pop('completed_at')
        assert await runner._deliver_completion_notification('[early] interim', notice)
        await authority._drain(ref)
        assert store.sessions.get(sid).archived
        await close_viewer_session(authority, sid, 'cli_close')
        await _wake(runner, ref, live, sid, 'process', 'proc_done')
        source = authority.sessions[sid].source
        text = 'Kanban task t_local completed'
        assert await admit_route_wake(runner, runner._adapter_for_source(source), source, text, 'kanban-wake',
                                      {'completion_batch': [kanban_member('', 't_local', 'title', {'completed'})],
                                       **_local_receipt(source, text)}, request_id='board-a:t_local:2')
        await authority._drain(ref)
        model.assert_not_awaited()
        returned(store, sid)
        assert any('proc_done' in row['content'] and text in row['content'] for row in transcript_rows(store, sid))
    finally:
        close_stores_under(tmp_path)

# FORK-FILE gateway-human-turn-unarchive
"""New deliveries, not wakes or old history, return an archived conversation unread."""
import asyncio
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


async def test_a_failed_turn_with_an_error_to_read_returns_the_chat(tmp_path, monkeypatch):
    runner, authority, ref, _ = await _local(tmp_path, monkeypatch)
    store, live = authority.persistence, authority.sessions[ref.session_id]
    try:
        monkeypatch.setattr(runner, '_run_agent', AsyncMock(return_value={
            'final_response': 'The provider refused the request.', 'messages': [], 'api_calls': 1, 'tools': [],
            'failed': True, 'completed': False, 'error': 'refused', 'session_id': ref.session_id}))
        archive(store, ref.session_id)
        assert await admit_route_wake(runner, runner._adapter_for_source(live.source), live.source, 'check',
                                      'plugin', request_id='wake')
        await authority._drain(ref)
        returned(store, ref.session_id)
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

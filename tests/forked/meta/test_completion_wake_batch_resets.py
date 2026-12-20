# FORK-FILE completion-wake-batches
"""FORK completion-wake-batches, continued: what a batch of results queued behind a busy turn becomes when its chat's
conversation is reset under it, split from ``test_completion_wake_batches.py`` at its size limit.

The same real producers, gateway and SQLite FIFO as there (``_rotation``), and the store's rehome on every backend.
"""
import asyncio
import threading

import pytest

from gateway.kanban_watchers_notifier import MAX_SEND_FAILURES
from hermes_cli import kanban_db_notify as kbn
from tests.forked.meta.test_completion_wake_batches import (
    _automation, _board, _bodies, _complete, _discord, _job, _members, _notify, _refuse_fresh, _rotation,
    _settle_current, _subscribe,
)
from tests.waiting import async_wait_until

pytest_plugins = ['tests.forked.meta.test_completion_wake_batches']  # its ``admissions_backend``


def test_a_rehome_splits_a_mixed_batch_at_its_place_ahead_of_the_messages_behind_it(admissions_backend):
    """The compression-exhaustion reset's one write: the person's messages move keeping their place, a batch of
    Kanban results moves whole, and a batch holding results that stay is split, its moved part at its place."""
    store, epoch = admissions_backend

    def admit(principal_id, request_id, session_id='sess-old'):
        return store.admissions.admit(epoch=epoch, principal_id=principal_id, session_id=session_id,
                                      request_id=request_id, payload={'text': request_id.upper()})[0]
    early = admit('messaging:dm', 'early')
    batch = admit('automation:route', 'job+card')
    message = admit('messaging:dm', 'message')
    cards = admit('automation:route', 'cards')
    late = admit('messaging:dm', 'late')
    stays = {'text': 'JOB [card moved]'}
    moved = store.admissions.rehome_queued(
        epoch=epoch, old_session_id='sess-old', new_session_id='sess-new', principal_prefix='messaging:',
        carry={batch.admission_id: ('card', {'text': 'CARD'}, stays), cards.admission_id: ('cards', {'text': 'C'}, None)})
    fresh = store.admissions.list(session_id='sess-new')
    # The batch's card runs at the batch's place: ahead of the message queued after it, as everything else keeps its own.
    assert [(r.request_id, r.payload['text']) for r in fresh] == [
        ('early', 'EARLY'), ('card', 'CARD'), ('message', 'MESSAGE'), ('cards', 'C'), ('late', 'LATE')]
    assert moved == [r.admission_id for r in fresh]
    assert [r.admission_id for r in fresh[2:]] == [message.admission_id, cards.admission_id, late.admission_id]
    assert fresh[0].seq == early.seq
    # What stays keeps the batch's identity and place on the old owner; nothing else stayed.
    [kept] = store.admissions.list(session_id='sess-old')
    assert (kept.admission_id, kept.request_id, kept.seq, kept.payload) == (batch.admission_id, 'job+card', batch.seq,
                                                                            stays)
    # A later admission still queues behind every moved row, and a moved message's exact retry replays to it.
    assert admit('messaging:dm', 'after', 'sess-new').seq > fresh[-1].seq
    assert admit('messaging:dm', 'message', 'sess-new').admission_id == message.admission_id


def test_a_conversations_reset_children_are_the_rows_its_resets_created(admissions_backend):
    """``reset_children`` on every backend: the rows created with the conversation as both parent and reset marker, as
    the gateway's resets create them, oldest first; never a branch, a row whose marker names another conversation, nor
    a row further down that inherited the marker."""
    from persistence.conversation.sessions import NewSession, SessionLineageKind
    store, _epoch = admissions_backend
    for session_id, parent, marker in (('reset-1', 'sess-old', 'sess-old'), ('carried', 'sess-old', 'sess-new'),
                                       ('continued', 'reset-1', 'sess-old'), ('reset-2', 'sess-old', 'sess-old')):
        store.sessions.create(NewSession(session_id=session_id, source='contract', parent_session_id=parent,
                                         model_config={'_reset_from': marker}))
    store.sessions.create(NewSession(session_id='branch', source='contract', parent_session_id='sess-old',
                                     lineage_kind=SessionLineageKind.BRANCH))
    assert [edge.session_id for edge in store.sessions.reset_children('sess-old')] == ['reset-1', 'reset-2']
    assert store.sessions.reset_children('reset-2') == ()


@pytest.mark.asyncio
@pytest.mark.parametrize('kinds', [('kanban',), ('kanban', 'process'), ('process', 'kanban')])
async def test_an_exhaustion_reset_runs_a_queued_message_after_the_kanban_result_accepted_before_it(monkeypatch,
                                                                                                    kinds):
    """A busy DM accepted a batch (a Kanban result alone, or with a process result in either order), then a /queue
    message, then another Kanban result; the busy turn then exhausts its context. The fresh conversation runs the
    batch's Kanban result, the message and the later result in that order, each once. A process result stays in the
    batch's own row on the old conversation, where it fails closed once that turn ends, as a lone one does."""
    from gateway.config import Platform
    from gateway.platforms.event import MessageEvent
    from session_rules.automation import automation_descriptor
    r = await _rotation(monkeypatch, kinds, exhausted=True)
    try:
        # Its delivery waits for the turn; the admission is what orders it.
        await r.runner.adapters[Platform.DISCORD].handle_message(MessageEvent(text='/queue FOLLOW_ME', source=r.source,
                                                                              message_id='queued'))
        await async_wait_until(lambda: any('FOLLOW_ME' in str(row.payload.get('text'))
                                           for row in r.store.list(session_id=r.owner)), timeout=10,
                               what='the queued message')
        await r.card(9)
        r.finish.set()
        await async_wait_until(lambda: r.ran('KANBAN_RESULT9'), timeout=15, what='the later result to run')
        await _settle_current(r)
        new = r.runner.session_store.peek_session_id(r.key)
        card = f'KANBAN_RESULT{kinds.index("kanban")}'
        turns = [text for text, sid in r.executed if sid == new]
        assert new != r.old and [next((m for m in (card, 'FOLLOW_ME', 'KANBAN_RESULT9') if m in text), text)
                                 for text in turns] == [card, 'FOLLOW_ME', 'KANBAN_RESULT9']
        assert [r.ran(m) for m in (card, 'FOLLOW_ME', 'KANBAN_RESULT9', 'PINNED_OUTPUT')] == [[new], [new], [new], []]
        row = r.store.get(admission_id=r.batch.admission_id)
        if 'process' not in kinds:  # the batch moved itself
            assert (row.target_session_id, row.status, row.outcome) == (new, 'terminal', 'completed')
            return
        assert (row.target_session_id, row.status, row.outcome) == (r.owner, 'terminal', 'cancelled')
        assert automation_descriptor(row.payload)['carried'] == [m['identity'] for m in _members(r.batch)
                                                                  if m['kind'] == 'kanban']
        assert [m['identity'] for m in _members(row)] == [m['identity'] for m in _members(r.batch)]
        assert card not in row.payload['text'] and 'PINNED_OUTPUT' in row.payload['text']
    finally:
        r.finish.set()
        r.runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('kinds, app', [(('kanban',), False), (('process', 'kanban'), False), (('kanban',), True)])
@pytest.mark.parametrize('lost', [None, 'first', 'second'])
@pytest.mark.parametrize('stay', [False, True])
async def test_a_batch_owed_to_a_later_reset_is_never_carried_to_an_earlier_child_the_route_resumes(monkeypatch,
                                                                                                   kinds, app, lost,
                                                                                                   stay):
    """The old conversation is reset twice while its batch waits (into X, then, the route back on it, into C), and the
    chat then resumes X, or stays on C. X still carries the old conversation's reset marker, but the batch is owed to C:
    X is an unrelated switch for it, so it is refused as before and never runs on X; on C its card runs once. Also when
    storage refused one reset's receipt (``lost``), and when an app's prompt queued ahead of the batch (``app``) runs on
    the old conversation first, reopening it and so clearing the end its second reset left: C, the later reset child of
    that same conversation, still tells C from X."""
    from persistence.core.errors import AuthorityRefusal, StoreUnavailable
    r = await _rotation(monkeypatch, kinds, app=app)
    full, phase, refused, meta = [True], ['first'], [], type(r.authority.persistence.state_meta)
    try:
        def record(store, key, value, write=meta.set):
            if key.startswith('completion_batch.reset:') and phase[0] == lost and not refused:
                refused.append(key)
                raise StoreUnavailable('storage contention')
            return write(store, key, value)
        monkeypatch.setattr(meta, 'set', record)
        _refuse_fresh(r, monkeypatch, lambda: AuthorityRefusal('queue_full') if full[0] else None)
        await r.command('/new')
        first = r.runner.session_store.peek_session_id(r.key)
        await r.command('/resume ' + r.old)
        assert r.runner.session_store.peek_session_id(r.key) == r.old
        phase[0] = 'second'
        await r.command('/new')
        await r.command('/approve')  # the resumed conversation holds history: the person confirms the reset
        latest = r.runner.session_store.peek_session_id(r.key)
        if not stay:
            await r.command('/resume ' + first)
        assert r.runner.session_store.peek_session_id(r.key) == (latest if stay else first)
        assert len({r.old, first, latest}) == 3 and len(refused) == (lost is not None)
        full[0] = False
        await r.settle()
        if stay:
            await async_wait_until(lambda: r.ran('KANBAN_RESULT'), timeout=10, what='the carried card to run')
            await _settle_current(r)
        assert r.ran('KANBAN_RESULT') == ([latest] if stay else []) and r.ran('PINNED_OUTPUT') == []
        # The app's prompt ran once, from the old conversation's own FIFO.
        assert len(r.ran('APP_FOLLOW_UP')) == int(app) and [
            (row.status, row.outcome) for row in r.store.list(session_id=r.owner, pending_only=False)
            if 'APP_FOLLOW_UP' in str(row.payload.get('text'))] == [('terminal', 'completed')] * int(app)
        assert r.automation(r.authority.logical_owner(first)) == []
        assert len(r.automation(r.authority.logical_owner(latest))) == int(stay)  # the carried card's row
        [ended] = [row for row in r.automation(r.owner) if row.admission_id == r.batch.admission_id]
        assert (ended.status, ended.outcome) == ('terminal', 'cancelled')
    finally:
        full[0] = False
        r.finish.set()
        r.runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('read_fails', [False, True])
async def test_a_process_result_of_a_conversation_an_app_reopened_runs_there_once(monkeypatch, read_fails):
    """After /new an app's prompt reopened the old conversation, clearing the end that proved its reset, so it needs
    that reset's receipt no more. A process it started then finishes on the chat's route: its result runs there once
    and completes, also when a read of that receipt fails once, and its re-delivery is not admitted again."""
    from gateway.session_contract import SessionRef
    from persistence.core.errors import StoreUnavailable
    from tests.gateway.test_authority_lane_moves_on import _app_turn
    r = await _rotation(monkeypatch, ('kanban',), app=True)
    meta, failed = type(r.authority.persistence.state_meta), []
    try:
        await r.settle()
        await r.command('/new')
        await r.command('/approve')  # an idle conversation: the person confirms the reset
        assert await _app_turn(r.authority, SessionRef(r.authority.profile_id, r.owner), 'AGAIN') == (
            'terminal', 'completed')

        def read(store, key, get=meta.get):
            if read_fails and key.startswith('completion_batch.reset:') and not failed:
                failed.append(key)
                raise StoreUnavailable('storage contention')
            return get(store, key)
        monkeypatch.setattr(meta, 'get', read)
        text, evt = _job(r.runner, r.source, r.key, r.old, 'proc_after_app', 'OUTPUT_AFTER_APP')
        for _ in range(2):  # the result, then its re-delivery
            assert await r.runner._enqueue_process_completion_notification(text, evt)
            await async_wait_until(lambda: r.ran('OUTPUT_AFTER_APP'), timeout=10, what='the process result to run')
            await r.settle()
        assert len(r.ran('OUTPUT_AFTER_APP')) == 1
        assert [(row.status, row.outcome) for row in r.store.list(session_id=r.owner, pending_only=False)
                if 'OUTPUT_AFTER_APP' in str(row.payload.get('text'))] == [('terminal', 'completed')]
    finally:
        r.finish.set()
        r.runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_busy_admission_writer_never_costs_a_chat_its_subscription(tmp_path, monkeypatch, board):
    s = await _discord(tmp_path, monkeypatch)
    try:
        task = _subscribe(s.source, s.route)

        def cursor():
            return [sub['last_event_id'] for sub in _board(kbn.list_notify_subs, task)]

        before = cursor()
        assert len(before) == 1
        _complete(task, 'Done.\nRESULT_AFTER_CONTENTION')
        holder = s.authority.persistence.admissions._store.holder()
        started, release = threading.Event(), threading.Event()

        def contend():
            with holder._lock:
                started.set()
                release.wait()

        # Only shorten the wait: exercise the real writer refusal and notifier retry budget.
        failures = {}
        with monkeypatch.context() as mp:
            mp.setattr(holder, '_WRITE_PATIENCE_S', 0.0)
            thread = threading.Thread(target=contend)
            thread.start()
            try:
                await asyncio.to_thread(started.wait)
                for _ in range(MAX_SEND_FAILURES):
                    assert len(await _notify(s.runner, failures)) == 1
                    assert cursor() == before
            finally:
                release.set()
                thread.join()
        assert not _automation(s.queued())
        assert len(await _notify(s.runner, failures)) == 1
        assert cursor()[0] > before[0]
        assert await _notify(s.runner, failures) == []
        assert [body.count('RESULT_AFTER_CONTENTION') for row in _automation(s.queued()) for body in _bodies(row)] == [1]
    finally:
        s.authority.persistence.close()

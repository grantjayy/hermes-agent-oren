"""FORK completion-wake-batches: Kanban and background-process results that pile up behind a busy turn
share ONE pending turn, fitted to the context the model has left, with the rest held for retrieval.

Real producers and the real admission store: process completions through ``_inject_watch_notification``
and the short-window flush, Kanban wakes through ``deliver_wake`` / the notifier, one SQLite FIFO. The
Desktop cases run the real gateway up to the model call.
"""
import asyncio
import itertools
import json
import re
from types import SimpleNamespace

import pytest

from gateway.config import Platform
from tests.gateway.test_completion_fold import _discord_session
from tests.gateway.test_local_producer_admission import _Gateway
from tests.gateway.test_session_end_delegations import _local
from tests.waiting import async_wait_until


def _members(row):
    from session_rules.automation import automation_descriptor
    return automation_descriptor(row.payload).get('batch') or []


def _bodies(row):
    return [row.payload['text'][slice(*m['span'])] for m in _members(row)]


def _automation(rows):
    return [row for row in rows if row.principal_id.startswith('automation:')]


async def _discord(tmp_path, monkeypatch):
    authority, human, _complete, queued = await _discord_session(tmp_path, monkeypatch)
    runner = authority.runner
    adapter = runner.adapters[Platform.DISCORD]
    adapter.gateway_runner = runner
    source = adapter.build_source(chat_id='42', chat_type='dm', user_id='42')
    route = runner.session_store._generate_session_key(source)
    sid = runner.session_store.peek_session_id(route)

    def evt(name, exit_code=0, output=None):
        return {'type': 'completion', 'session_id': name, 'started_at': 1.0, 'session_key': route,
                'parent_session_id': sid, 'platform': 'discord', 'chat_type': 'dm', 'chat_id': '42',
                'user_id': '42', 'command': 'make check', 'exit_code': exit_code,
                'output': output if output is not None else f'{name} output'}

    async def process(name, exit_code=0, body=None):
        assert await runner._inject_watch_notification(f'[IMPORTANT: {name} finished]\n{body or name + " output"}',
                                                       evt(name, exit_code)) is True

    async def kanban(task_id, kinds=('completed',), event_id=1, summary='all checks passed'):
        from gateway.completion_batches import kanban_member
        from gateway.wake import deliver_wake
        text = f'Kanban task {task_id} finished: {summary}'
        await deliver_wake(adapter, text=text, source=source, batch=[
            (f'board-a:{task_id}:{event_id}:result', kanban_member('board-a', task_id, f'title {task_id}', set(kinds)),
             text, text)])
    owner = authority.logical_owner(sid)
    return SimpleNamespace(runner=runner, authority=authority, human=human, queued=queued, process=process,
                           kanban=kanban, evt=evt, sid=sid, route=route, source=source, adapter=adapter,
                           live=authority.sessions[owner])


@pytest.mark.asyncio
@pytest.mark.parametrize('same_audience', [False, True])
async def test_a_private_process_result_never_folds_into_a_public_turn(tmp_path, monkeypatch, same_audience):
    from gateway.session_private_reply import result_asker

    s = await _discord(tmp_path, monkeypatch)
    try:
        first = dict(s.evt('proc_private'), private_to='42')
        second = dict(s.evt('proc_followup'), private_to='42') if same_audience else s.evt('proc_followup')
        assert await s.runner._inject_watch_notification('first result', first) is True
        assert await s.runner._inject_watch_notification('second result', second) is True
        queued = [row for row in _automation(s.queued()) if row.status == 'queued']
        if same_audience:
            [row] = queued
            assert result_asker(row.payload) == '42'
            assert 'first result' in row.payload['text'] and 'second result' in row.payload['text']
        else:
            assert [(result_asker(row.payload), 'first result' in row.payload['text']) for row in queued] == [
                ('42', True), ('', False),
            ]
            assert 'second result' in queued[1].payload['text']
    finally:
        s.authority.persistence.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('borrowed', [(True, False), (False, True), (False, False)])
async def test_shared_completion_batch_keeps_borrowed_sender_out_of_hooks(tmp_path, monkeypatch, borrowed):
    from gateway.session_envelope import restore_native
    from tests.gateway.test_automation_notification_category import _SOURCE, _native_owner

    fields = {**_SOURCE, 'chat_type': 'group', 'thread_id': '9'}
    runner, authority, _adapter, source, metadata = await _native_owner(tmp_path, monkeypatch, 'human-1', fields)
    try:
        route, sid = metadata['gateway_session_key'], metadata['gateway_session_id']
        for index, is_borrowed in enumerate(borrowed):
            event = {'type': 'completion', 'session_id': f'proc_{index}', 'started_at': 1.0,
                     'session_key': route, 'parent_session_id': sid, 'user_id': source.user_id,
                     'exit_code': 0, 'output': f'result {index}'}
            if is_borrowed:
                event['borrowed_sender'] = '1'
            assert await runner._inject_watch_notification(f'finished {index}', event) is True
        rows = authority.persistence.admissions.list(session_id=authority.logical_owner(sid))
        [batch] = [row for row in _automation(rows) if row.status == 'queued']
        assert [body.splitlines()[0] for body in _bodies(batch)] == ['finished 0', 'finished 1']
        restored = restore_native(batch.payload, runner)
        assert restored.source.user_id == source.user_id  # the connector still needs the real routing source
        assert restored._borrowed_sender is any(borrowed)
    finally:
        authority.runner.session_store.close_all_db_handles()


@pytest.fixture
def board(tmp_path, monkeypatch):
    from hermes_cli import kanban_db as kb
    monkeypatch.setenv('HERMES_KANBAN_DB', str(tmp_path / 'synthetic-board.db'))
    kb.init_db()


def _subscribe(source, route, mode='wake', title='report'):
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_notify as kbn
    conn = kbc.connect()
    try:
        task = kb.create_task(conn, title=title, assignee='worker', session_id=route)
        kbn.add_notify_sub(conn, task_id=task, platform=source.platform.value, chat_id=source.chat_id,
                           user_id=source.user_id, chat_type=source.chat_type, delivery_mode=mode,
                           notifier_profile=source.profile or 'default')
        return task
    finally:
        conn.close()


def _board(action, *args, **kwargs):
    from hermes_cli import kanban_db_connect as kbc
    conn = kbc.connect()
    try:
        return action(conn, *args, **kwargs)
    finally:
        conn.close()


async def _notify(runner, failures=None):
    """One notifier tick: claim every subscription's new events and deliver them."""
    from gateway.kanban_watchers_notifier import _KanbanNotification, _notifier_collect
    from hermes_cli import kanban_db as kb
    claims = await asyncio.to_thread(_notifier_collect, runner, kb, notifier_profile='default', gc_due=False,
                                     gc_retention_days=30)
    for claim in claims:
        await _KanbanNotification(runner, claim, platform_cls=Platform,
                                  sub_fail_counts={} if failures is None else failures).deliver()
    return claims


def _complete(task, summary):
    from hermes_cli import kanban_db as kb
    assert _board(kb.complete_task, task, summary=summary, fire_lifecycle_hook=False)


def _job(runner, source, route, sid, name, output, exit_code=0):
    from agent.completion_notices.rendering import format_process_notification
    from terminal_backends.process_registry import ProcessSession
    session = ProcessSession(id=name, command='make test', session_key=route, parent_session_id=sid, started_at=2.0,
                             exit_code=exit_code, output_buffer=output, exited=True)
    evt = runner._build_process_completion_event(
        {'platform': source.platform.value, 'chat_id': source.chat_id, 'user_id': source.user_id,
         'chat_type': source.chat_type, 'session_key': route, 'parent_session_id': sid}, session, name)
    return format_process_notification(evt), evt


@pytest.mark.asyncio
async def test_process_and_kanban_results_behind_a_busy_turn_share_one_turn(tmp_path, monkeypatch):
    s = await _discord(tmp_path, monkeypatch)
    try:
        await s.process('proc_a')
        await s.kanban('t_alpha')
        await s.process('proc_b', exit_code=1)
        rows = s.queued()
        assert [row.principal_id.split(':')[0] for row in rows] == ['messaging', 'automation']
        text = rows[-1].payload['text']
        assert text.startswith('[IMPORTANT: 3 background task and process results arrived')
        assert text.count('INTERNAL NOTIFICATION') == 1
        members = _members(rows[-1])
        assert [(m['kind'], m['actionable']) for m in members] == [('process', False), ('kanban', False),
                                                                    ('process', True)]
        # Every result keeps its own text and identity inside the one row.
        assert [body.split('\n')[0] for body in _bodies(rows[-1])] == [
            '[IMPORTANT: proc_a finished]', 'Kanban task t_alpha finished: all checks passed',
            '[IMPORTANT: proc_b finished]']
        identities = rows[-1].payload['native_text_v1']['automation']['identities']
        assert sorted(m['identity'] for m in members) == identities and len(identities) == 3

        # A Kanban wake retried after a lost acknowledgement commits nothing twice.
        await s.kanban('t_alpha')
        assert [(r.admission_id, r.payload['text']) for r in s.queued()] == [(r.admission_id, r.payload['text'])
                                                                           for r in rows]
        # Human order still wins: a prompt queued in between keeps later results apart.
        await s.human('queued follow-up')
        await s.kanban('t_beta', kinds=('blocked',), event_id=4)
        rows = s.queued()
        assert [r.payload['text'].split('\n')[0][:40] for r in rows][2:] == [
            'queued follow-up', 'Kanban task t_beta finished: all checks ']
        assert [(m['kind'], m['actionable']) for m in _members(rows[-1])] == [('kanban', True)]
    finally:
        s.authority.persistence.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('race', [False, True])
async def test_a_result_never_joins_a_row_a_stop_holds(tmp_path, monkeypatch, race):
    """``race``: the Stop lands after the tail was read, before the fold commits."""
    from gateway import session_automation
    s = await _discord(tmp_path, monkeypatch)
    try:
        await s.kanban('t_held')
        held = s.queued()[-1]
        if race:
            read = session_automation._waiting_completion

            def stopped_meanwhile(*args):
                waiting = read(*args)
                s.live.held_requests.add(held.request_id)
                return waiting
            monkeypatch.setattr(session_automation, '_waiting_completion', stopped_meanwhile)
        else:
            s.live.held_requests.add(held.request_id)
        await s.process('proc_after')
        rows = _automation(s.queued())
        flags = [(len(_members(row)), row.request_id in s.live.held_requests) for row in rows]
        # Held before the read: the result waits behind the held row. Held during the fold: the batch stays held.
        assert flags == ([(2, True)] if race else [(1, True), (1, False)])
    finally:
        s.authority.persistence.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('stale', ['prompt', 'claimed'])
async def test_a_wake_that_lost_its_tail_queues_after_it(tmp_path, monkeypatch, stale):
    """The fold of a Kanban wake into a process row refuses when that row stopped being the queued tail after it
    was read: a prompt was committed behind it, or the drain claimed it (its turn runs the process alone)."""
    from gateway import session_automation
    from gateway.session_authority import admission_row
    s = await _discord(tmp_path, monkeypatch)
    try:
        await s.process('proc_a')
        tail = s.queued()[-1]
        if stale == 'prompt':
            monkeypatch.setattr(session_automation, '_waiting_completion',
                                lambda *args: {**admission_row(tail), '_skip': []})
            await s.human('queued follow-up')
            await s.kanban('t_late')
            assert [row.payload['text'].split('\n')[0] for row in s.queued()] == [
                'running turn', '[IMPORTANT: proc_a finished]', 'queued follow-up',
                'Kanban task t_late finished: all checks passed']
            return
        assert await session_automation.withdraw_queued(s.authority, s.queued()[0])  # the process row heads
        store, owner = s.authority.persistence.admissions, s.authority.logical_owner(s.sid)
        read = session_automation._waiting_completion

        def claimed_meanwhile(*args):
            waiting = read(*args)
            assert store.claim(epoch=s.authority.epoch, session_id=owner, head=tail.admission_id)
            return waiting
        monkeypatch.setattr(session_automation, '_waiting_completion', claimed_meanwhile)
        await s.kanban('t_late')
        assert [(row.status, row.payload['text'].count('proc_a output'), row.payload['text'].count('t_late'))
                for row in store.list(session_id=owner)] == [('started', 1, 0), ('queued', 0, 1)]
    finally:
        s.authority.persistence.close()


@pytest.mark.asyncio
async def test_short_window_flush_keeps_every_result_whole_and_each_incarnation_once(tmp_path, monkeypatch):
    """The coalescer no longer keeps 10 results and 800 characters each and drops the rest; a completion
    repeated inside one window is the same result."""
    s = await _discord(tmp_path, monkeypatch)
    try:
        s.runner._completion_notification_batch_window = 0.05
        outputs = {f'proc_{n:02d}': ''.join(f'line {i} of proc_{n:02d}\n' for i in range(60)) + f'END_{n:02d}'
                   for n in range(12)}
        items = [(f'[IMPORTANT: {name} finished]\n{out}', s.evt(name, output=out)) for name, out in outputs.items()]
        results = await asyncio.gather(*(s.runner._enqueue_process_completion_notification(text, evt)
                                         for text, evt in [*items, items[1]]))
        assert results == [True] * 13
        rows = _automation(s.queued())
        assert len(rows) == 1
        text = rows[0].payload['text']
        assert all(text.count(out) == 1 for out in outputs.values())
        assert 'truncated' not in text and 'the process tool' not in text
        assert [body.split('\n')[0] for body in _bodies(rows[0])] == [
            f'[IMPORTANT: {name} finished]' for name in outputs]
    finally:
        s.authority.persistence.close()


@pytest.mark.asyncio
async def test_a_local_kanban_wake_and_process_exit_fold_despite_distinct_cards(tmp_path, monkeypatch):
    from gateway.completion_batches import kanban_member
    from gateway.platforms.event import MessageEvent
    from gateway.run_notifications import _watch_notification_metadata
    from gateway.session_automation import admit_process_notice, admit_route_wake
    from gateway.wake import _local_receipt
    from persistence_assembly import close_stores_under
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    try:
        live = authority.sessions[ref.session_id]
        entry = runner.session_store.lookup_by_session_key(live.route)
        adapter = runner._adapter_for_source(live.source)
        evt = {'type': 'completion', 'session_id': 'proc_local', 'started_at': 1.0, 'session_key': live.route,
               'parent_session_id': entry.session_id, 'platform': 'local', 'command': 'make', 'exit_code': 0,
               'output': 'ok'}
        event = MessageEvent(text='[proc_local finished]', source=live.source, internal=True, metadata={
            **_watch_notification_metadata(evt, live.source), 'gateway_session_key': live.route,
            'gateway_session_id': entry.session_id})
        assert event.metadata['display_kind'] != 'internal_notification'
        await admit_process_notice(runner, authority, adapter, event, evt)
        await admit_route_wake(runner, adapter, live.source, 'Kanban task t_local completed', 'kanban-wake',
                               {'completion_batch': [kanban_member('', 't_local', 'title', {'completed'})],
                                **_local_receipt(live.source, 'Kanban task t_local completed')},
                               request_id='board-a:t_local:2')
        queued = [r for r in authority.persistence.admissions.list(session_id=ref.session_id)
                  if r.principal_id.startswith('automation:') and r.status == 'queued']
        assert len(queued) == 1
        assert [m['kind'] for m in _members(queued[0])] == ['process', 'kanban']
        # A Kanban wake is a turn even with no viewer, so the mixed batch never becomes a mere note.
        assert queued[0].payload['local_automation_v1'].get('resumes_parent') is True
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


def _entries(text, members):
    """A batch row's ``(durable index, body, member)`` entries, as ``claim_turn`` binds them for ``fit``."""
    from gateway.completion_batches import members_with_bodies
    return tuple((index, body, member) for index, (body, member) in enumerate(members_with_bodies(text, members)))


def _batch(bodies):
    from gateway.completion_batches import compose
    text, members = compose([(text, {'kind': kind, 'actionable': actionable, 'label': label,
                                     'identity': f'["completion","{label}",1]'})
                             for text, kind, actionable, label in bodies])
    return _entries(text, members)


def _read(handle, **args):
    """The registered ``process_manage`` tool, as the model calls it."""
    from tools.process_manage_tool import registry
    answer = registry.dispatch('process_manage', {'action': 'log', 'session_id': handle, **args})
    assert isinstance(answer, str)
    return json.loads(answer)


def test_a_batch_too_big_for_the_context_left_puts_actionable_results_first_and_indexes_the_rest():
    from agent.model_metadata import estimate_tokens_rough
    from gateway.completion_batches import fit
    entries = _batch([(f'result {n}: ' + 'x' * 4000, 'process', n == 7, f'proc_{n}') for n in range(20)])
    [fitted] = fit([('adm1', entries)], 4000)
    assert estimate_tokens_rough(fitted) <= 4000
    # The failure is chosen first; every shown result stays at its own position in arrival order.
    assert re.findall(r'result (\d+): ', fitted) == ['0', '1', '7']
    held = [line for line in fitted.splitlines() if line.startswith('- held:adm1:')]
    assert len(held) == 17 and 'process_manage(action="log"' in fitted
    # No room, or no reading of the request: the counts and the index handle, whatever the batch's size.
    for budget in (0, None):
        [bare] = fit([('adm1', entries)], budget)
        assert not re.search(r'result \d+: ', bare)
        assert 'session_id="held:adm1", offset=0' in bare and '20 background results' in bare
        assert estimate_tokens_rough(bare) < 400


def test_one_selection_spans_the_claim_so_a_small_failure_is_never_hidden_behind_large_successes():
    from agent.model_metadata import estimate_tokens_rough
    from gateway.completion_batches import fit
    large = _batch([('LARGE_SUCCESS ' + 'ok ' * 3000, 'process', False, 'proc_big')])
    small = _batch([('SMALL_FAILURE exit 2', 'process', True, 'proc_bad')])
    first, second = fit([('big', large), ('bad', small)], 600)
    assert 'SMALL_FAILURE exit 2' in second and 'LARGE_SUCCESS' not in first
    assert '- held:big:0  proc_big' in second and estimate_tokens_rough(first + second) <= 600
    # One header and one set of read instructions however many batches the claim holds.
    many = fit([(f'b{n}', _batch([(f'BODY_{n} ' + 'z' * 4000, 'process', False, f'p{n}')])) for n in range(12)], 0)
    assert ''.join(many).count('background results arrived') == 1 and ''.join(many).count('Held results stay') == 1


def test_an_explicit_review_verdict_leads_routine_completions():
    from agent.model_metadata import estimate_tokens_rough
    from gateway.completion_batches import compose, fit, kanban_member, review_verdict
    handoffs = [f'Done {n}.\n' + 'routine ' * 280 for n in range(9)] + [
        'Review completed.\nVERDICT: REVISE\n' + 'finding ' * 280]
    items = [(handoff, dict(kanban_member('b', f't_{n}', 'task', {'completed'}, review_verdict(handoff)),
                            identity=f'b:t_{n}:1')) for n, handoff in enumerate(handoffs)]
    text, members = compose(items)
    assert [m['actionable'] for m in members] == [False] * 9 + [True]
    assert members[-1]['label'] == 'Kanban task t_9 on board b completed (verdict REVISE): task'
    [fitted] = fit([('adm1', _entries(text, members))], 1100)
    assert estimate_tokens_rough(fitted) <= 1100 and handoffs[-1] in fitted
    assert review_verdict('VERDICT: APPROVE - 0 blocker') == 'APPROVE'
    assert review_verdict('Looks fine; I would not write VERDICT: APPROVE yet.') is None  # prose, not a verdict


@pytest.mark.asyncio
async def test_the_paging_line_never_skips_an_unlisted_result(tmp_path, monkeypatch):
    from gateway.completion_batches import fit
    s = await _discord(tmp_path, monkeypatch)
    try:
        s.runner._completion_notification_batch_window = 0.05
        await asyncio.gather(*(s.runner._enqueue_process_completion_notification(
            f'[IMPORTANT: proc_{n:02d} finished]\n' + 'work line\n' * 165,
            s.evt(f'proc_{n:02d}', exit_code=int(n in (23, 26)))) for n in range(32)))
        row = _automation(s.queued())[-1]
        bodies, handle = _bodies(row), f'held:{row.admission_id}'
        monkeypatch.setenv('HERMES_SESSION_ID', s.sid)
        paged = 0
        for budget in range(600, 2600, 50):
            [fitted] = fit([(row.admission_id, _entries(row.payload['text'], _members(row)))], budget)
            listed, reads = _handles(fitted)
            if not reads:
                continue
            paged += 1
            rest = re.findall(rf'^({handle}:\d+)  ', '\n'.join(_paged(reads)), re.MULTILINE)
            shown = [n for n, body in enumerate(bodies) if body in fitted]
            # Shown, listed and paged name every result exactly once: the reads return only what is still owed.
            assert sorted(shown + _index(listed) + _index(rest)) == list(range(32)), budget
            assert len(rest) == int(re.search(r'(\d+) more held results', fitted)[1]), budget
        assert paged
    finally:
        s.authority.persistence.close()


@pytest.mark.asyncio
async def test_the_batch_budget_prices_the_next_request_below_the_compaction_trigger(tmp_path, monkeypatch):
    from agent.compaction.context_accounting import USAGE_ANCHOR_MODEL_CONFIG_KEY, capture_usage_anchor
    from gateway import completion_batches
    from gateway import run as gateway_run
    from tools.results import budget_for_context_window
    s = await _discord(tmp_path, monkeypatch)
    try:
        agent = SimpleNamespace(context_compressor=SimpleNamespace(threshold_tokens=100_000))
        monkeypatch.setattr(gateway_run, '_cached_agent_for_hygiene', lambda runner, key: agent)

        async def settings(source, key):
            return SimpleNamespace(model='m', base_url='', api_key='', provider='', config_context_length=200_000,
                                   data={})

        async def length(*args, **kwargs):
            return 200_000
        monkeypatch.setattr('agent.model_metadata.get_model_context_length_async', length)
        monkeypatch.setattr(s.runner, '_hmwa_hygiene_settings', settings)
        store = s.authority.persistence
        entry = SimpleNamespace(last_prompt_tokens=30_000, session_id=s.sid)
        tools = budget_for_context_window(200_000).turn_budget // 4
        history = [{'role': 'user', 'content': 'status?'}]

        async def budget():
            return await completion_batches.turn_budget(s.runner, None, entry, s.route, history)
        # Neither a reading nor the conversation's prompt: the request is not priced, so no room is assumed.
        assert await budget() is None
        # The frozen prompt the session keeps is priced with the history.
        store.sessions.update_system_prompt(s.sid, 'p' * 40_000)
        assert 100_000 - 10_000 - tools - 50 < await budget() < 100_000 - 10_000 - tools
        # The provider's last reading counts its reply too, plus every message since.
        anchor = capture_usage_anchor(30_000, 5_000, history)
        store.sessions.patch_model_config(s.sid, {USAGE_ANCHOR_MODEL_CONFIG_KEY: anchor})
        history += [{'role': 'assistant', 'content': 'pending'}, {'role': 'user', 'content': 'x' * 4_000}]
        assert 100_000 - 36_000 - tools - 50 < await budget() < 100_000 - 36_000 - tools
    finally:
        s.authority.persistence.close()


@pytest.mark.asyncio
async def test_a_held_result_is_readable_by_its_conversation_only(tmp_path, monkeypatch):
    from gateway.completion_batches import HELD_PREFIX
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage
    from tests.fixtures.storage_seed import seed_messages
    from tools.process_manage_tool import _handle_process
    s = await _discord(tmp_path, monkeypatch)
    try:
        await s.process('proc_a')
        await s.process('proc_b')
        row = s.queued()[-1]
        hooks = []

        def hook(name, **kwargs):
            hooks.append(name)
            return ['rewritten']
        monkeypatch.setattr('hermes_cli.lifecycle.invoke_hook', hook)

        def read(handle, **args):
            return json.loads(_handle_process({'action': 'log', 'session_id': handle, **args}))
        monkeypatch.setenv('HERMES_SESSION_ID', s.sid)
        one = read(f'{HELD_PREFIX}{row.admission_id}:1')
        # Stored sanitized at admission: returned exactly, no terminal-output hook again.
        assert one['output'] == _bodies(row)[1] and hooks == []
        index = read(f'{HELD_PREFIX}{row.admission_id}')
        assert index['output'].splitlines()[0].startswith(f'{HELD_PREFIX}{row.admission_id}:0  ')
        assert index['total_lines'] == 2
        # The conversation's compression continuation still reads it.
        store = s.authority.persistence
        seed_messages(store, s.sid, {'role': 'user', 'content': 'human'})
        child = s.sid + '-child'
        store.lineage.publish_compression_child(s.sid, CompressionChild(session_id=child, source='discord'),
                                                [NewMessage.from_live({'role': 'user', 'content': 'summary'})],
                                                require_compression_lease=False)
        monkeypatch.setenv('HERMES_SESSION_ID', child)
        assert read(f'{HELD_PREFIX}{row.admission_id}:1')['output'] == one['output']
        monkeypatch.setenv('HERMES_SESSION_ID', 'another-conversation')
        other = read(f'{HELD_PREFIX}{row.admission_id}:1')
        assert other['status'] == 'not_found' and 'output' not in other
    finally:
        s.authority.persistence.close()


@pytest.mark.asyncio
async def test_each_kanban_event_carries_its_own_runs_whole_handoff(tmp_path, monkeypatch, board):
    from plugins.kanban.dashboard.plugin_api import _set_status_direct
    s = await _discord(tmp_path, monkeypatch)
    try:
        task = _subscribe(s.source, s.route, title='review')
        _complete(task, 'VERDICT: REVISE\nFIRST_RUN_DETAIL')
        assert _board(_set_status_direct, task, 'ready')  # reopened: a second run, in the same claim
        _complete(task, 'Checked.\nSECOND_RUN_DETAIL')
        claims = await _notify(s.runner)
        assert [ev.kind for ev in claims[0]['events']] == ['completed', 'status', 'completed']
        row = s.queued()[-1]
        first, second = _bodies(row)
        assert 'FIRST_RUN_DETAIL' in first and 'SECOND_RUN_DETAIL' not in first and 'SECOND_RUN_DETAIL' in second
        assert [(m['actionable'], m['identity'].endswith(f':{task}:{ev}"]'))
                for m, ev in zip(_members(row), (claims[0]['events'][0].id, claims[0]['events'][2].id))] == [
            (True, True), (False, True)]
        # A late, unrelated event never renames an accepted one: the retried claim admits nothing twice.
        s.runner._kanban_rewind(claims[0]['sub'], claims[0]['cursor'], claims[0]['old_cursor'], claims[0]['board'])
        from hermes_cli import kanban_db as kb
        assert _board(kb.archive_task, task)
        await _notify(s.runner)
        assert [r.admission_id for r in _automation(s.queued())] == [row.admission_id]
        assert s.queued()[-1].payload['text'].count('SECOND_RUN_DETAIL') == 1
    finally:
        s.authority.persistence.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('history', ['reopened', 'edited', 'review'])
async def test_a_handoff_the_board_no_longer_proves_keeps_only_its_events_own_evidence(tmp_path, monkeypatch, board,
                                                                                       history):
    from hermes_cli import kanban_db as kb
    from plugins.kanban.dashboard.plugin_api import _set_status_direct
    s = await _discord(tmp_path, monkeypatch)
    try:
        task = _subscribe(s.source, s.route, title='review')
        if history == 'reopened':
            assert _board(kb.complete_task, task, result='FIRST_RESULT', fire_lifecycle_hook=False)
            assert _board(_set_status_direct, task, 'ready')
            assert _board(kb.complete_task, task, fire_lifecycle_hook=False)  # on the stored result: no run, no summary
            assert _board(_set_status_direct, task, 'ready')
            _complete(task, 'THIRD_RESULT')
        elif history == 'edited':
            _complete(task, 'VERDICT: REVISE\nFIRST_DETAIL')
            assert _board(kb.edit_task, task, result='VERDICT: APPROVE\nEDITED_DETAIL')
        else:
            assert _board(kb.request_review, task, summary='Checked.\nVERDICT: REVISE\nREVIEW_DETAIL')
        await _notify(s.runner)
        members = [m for row in _automation(s.queued()) for m in _members(row)]
        bodies = [body for row in _automation(s.queued()) for body in _bodies(row)]
        if history == 'reopened':
            # Each completion speaks for itself: the one with no handoff never borrows the later run's.
            assert ['FIRST_RESULT' in b for b in bodies] == [True, False, False]
            assert ['THIRD_RESULT' in b for b in bodies] == [False, False, True]
            assert '[No handoff was recorded with this event.]' in bodies[1]
        elif history == 'edited':
            # The edit rewrote the run: the event's own first line stays, with its limit stated, never the edit.
            [edited] = bodies
            assert 'VERDICT: REVISE' in edited and 'APPROVE' not in edited
            assert 'EDITED_DETAIL' not in edited and 'Read the task for its history' in edited
            assert [m['actionable'] for m in members] == [True] and '(verdict REVISE)' in members[0]['label']
        else:
            # A review request's run is never rewritten in place: its whole handoff rides the wake.
            [requested] = bodies
            assert 'REVIEW_DETAIL' in requested and '(verdict REVISE)' in members[0]['label']
    finally:
        s.authority.persistence.close()


@pytest.mark.asyncio
async def test_an_event_keeps_one_identity_when_a_later_event_changes_its_group_category(tmp_path, monkeypatch, board):
    from hermes_cli import kanban_db as kb
    from session_rules.automation import automation_descriptor
    s = await _discord(tmp_path, monkeypatch)
    try:
        monkeypatch.setattr('gateway.warning_notifications.warning_notifications_enabled', lambda *a, **k: True)
        task = _subscribe(s.source, s.route)
        assert _board(kb.block_task, task, reason='waiting on a fixture')
        claims = await _notify(s.runner)  # the block alone: a diagnostic group
        block = claims[0]['events'][0].id
        # Its acknowledgement was lost; a completion lands before the next tick, so the group is a result now.
        s.runner._kanban_rewind(claims[0]['sub'], claims[0]['cursor'], claims[0]['old_cursor'], claims[0]['board'])
        assert _board(kb.unblock_task, task)
        _complete(task, 'outcome')
        await _notify(s.runner)
        rows = _automation(s.queued())
        events = [json.loads(m['identity'])[-1].rsplit(':', 1)[-1] for row in rows for m in _members(row)]
        assert events.count(str(block)) == 1  # the block once, still under the presentation it was admitted with
        assert automation_descriptor(rows[0].payload).get('notification_category') == 'diagnostic'
        assert sum('outcome' in body for row in rows for body in _bodies(row)) == 1
    finally:
        s.authority.persistence.close()


@pytest.mark.asyncio
async def test_a_failed_handoff_read_rewinds_the_claim(tmp_path, monkeypatch, board):
    import sqlite3
    from hermes_cli import kanban_db as kb
    s = await _discord(tmp_path, monkeypatch)
    try:
        task = _subscribe(s.source, s.route)
        _complete(task, 'Done.\nFULL_RESULT')
        real, reads = kb.get_run, []

        def locked_once(*args):
            reads.append(args)
            if len(reads) == 1:
                raise sqlite3.OperationalError('database is locked')
            return real(*args)
        monkeypatch.setattr(kb, 'get_run', locked_once)
        assert [len(await _notify(s.runner)) for _ in range(3)] == [0, 1, 0]
        assert ['FULL_RESULT' in body for body in _bodies(s.queued()[-1])] == [True]
    finally:
        s.authority.persistence.close()


@pytest.mark.asyncio
async def test_a_partially_accepted_wake_retries_only_the_rest(tmp_path, monkeypatch, board):
    from gateway.session_automation import withdraw_queued
    from hermes_cli import kanban_db as kb
    s = await _discord(tmp_path, monkeypatch)
    try:
        monkeypatch.setattr('gateway.warning_notifications.warning_notifications_enabled', lambda *a, **k: False)
        for n in range(30):
            await s.human(f'input {n}')
        task = _subscribe(s.source, s.route)
        assert _board(kb.block_task, task, reason='waiting on a fixture')
        assert _board(kb.unblock_task, task)
        _complete(task, 'outcome')
        await _notify(s.runner)  # the diagnostic takes the last slot; the result is refused and rewound

        def categories():
            from session_rules.automation import automation_descriptor
            return [automation_descriptor(r.payload).get('notification_category', 'result')
                    for r in _automation(s.queued())]
        assert categories() == ['diagnostic']
        assert await withdraw_queued(s.authority, s.queued()[1])
        assert _board(kb.archive_task, task)
        await _notify(s.runner)
        assert categories() == ['diagnostic', 'result']
        assert [len(_members(r)) for r in _automation(s.queued())] == [1, 1]  # the accepted block, once
        assert await _notify(s.runner) == []
    finally:
        s.authority.persistence.close()


@pytest.mark.asyncio
async def test_notify_and_wake_pings_once_while_a_full_queue_refuses_the_wake(tmp_path, monkeypatch, board):
    from gateway.platforms.base import SendResult
    from gateway.session_automation import withdraw_queued
    from persistence.authority.vocabulary import ADMISSION_QUEUE_MAX
    s = await _discord(tmp_path, monkeypatch)
    sends = []

    async def send(chat_id, content, **kwargs):
        sends.append(content)
        return SendResult(success=True, message_id='sent')
    monkeypatch.setattr(s.adapter, 'send', send)
    try:
        for n in range(ADMISSION_QUEUE_MAX - 2):
            await s.human(f'input {n}')
        await s.kanban('t_full', kinds=('blocked',))  # an urgent wake that folds into nothing
        assert len(s.queued()) == ADMISSION_QUEUE_MAX
        _complete(_subscribe(s.source, s.route, mode='notify+wake'), 'Retry.\nWAKE_DETAIL')
        await _notify(s.runner)
        assert len(sends) == 1 and not [r for r in s.queued() if 'WAKE_DETAIL' in r.payload['text']]
        assert await withdraw_queued(s.authority, s.queued()[1])
        await _notify(s.runner)
        assert len(sends) == 1
        assert sum(r.payload['text'].count('WAKE_DETAIL') for r in s.queued()) == 1
    finally:
        s.authority.persistence.close()


@pytest.mark.asyncio
async def test_a_wake_without_a_durable_batch_keeps_its_bounded_text(tmp_path, monkeypatch, board):
    from gateway import wake
    s = await _discord(tmp_path, monkeypatch)
    try:
        s.runner.adapters[Platform.API_SERVER] = SimpleNamespace(supports_async_delivery=False)
        posts = []

        async def post(adapter, *, text, session_id, **kwargs):
            posts.append(text)
        monkeypatch.setattr(wake, '_self_post_chat_completion', post)
        raw = SimpleNamespace(platform=Platform.API_SERVER, user_id='42', chat_id='raw-api', chat_type='dm',
                              profile='default')
        _complete(_subscribe(raw, 'raw-api'), 'Report.\n' + 'detail ' * 6500 + 'FINAL_LINE')
        await _notify(s.runner)
        assert len(posts) == 1 and 'Report.' in posts[0] and 'detail' not in posts[0]
    finally:
        s.authority.persistence.close()


def test_the_notifier_wake_names_each_event_once_across_retries(tmp_path, monkeypatch):
    from gateway import wake
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_notify as kbn
    from tests.gateway.test_kanban_notifier_wake_only_ordering import (RecordingAdapter, _make_runner,
                                                                         _run_one_notifier_tick)
    monkeypatch.setenv('HERMES_KANBAN_DB', str(tmp_path / 'kanban.db'))
    kb.init_db()
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title='batch task', assignee='worker', session_id='agent:main:telegram:dm:c1')
        kbn.add_notify_sub(conn, task_id=tid, platform='telegram', chat_id='c1', chat_type='dm', delivery_mode='notify+wake')
        kb.complete_task(conn, tid, summary='line one\n' + 'detail ' * 60)
    finally:
        conn.close()
    calls = []

    async def capture(adapter, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise RuntimeError('lost acknowledgement')
    monkeypatch.setattr(wake, 'deliver_wake', capture)
    for _ in range(2):
        asyncio.run(_run_one_notifier_tick(monkeypatch, _make_runner(RecordingAdapter())))
    assert len(calls) == 2 and calls[0]['batch'] == calls[1]['batch']
    [(request_id, member, body, bounded)] = calls[0]['batch']
    assert request_id.startswith(f'{tid}:') or f':{tid}:' in request_id
    assert member['kind'] == 'kanban' and member['actionable'] is False and tid in member['label']
    assert ('detail ' * 60).strip() in body and 'detail' not in calls[0]['text']  # only the FIFO gets it all
    assert bounded == calls[0]['text']  # a classic turn of this event alone words it as the notifier's classic path


@pytest.fixture(params=['in_memory', 'sqlite'])
def admissions_backend(request, tmp_path, monkeypatch):
    """One admission store per registered backend, as the contract suites open them."""
    from tests.contracts._reference import open_reference_backend
    from tests.contracts._scopes import profile_scope
    from tests.contracts._sqlite_backend import _open_sqlite_backend
    from persistence.conversation.sessions import NewSession
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    scope = profile_scope('profile-a')
    opened = open_reference_backend() if request.param == 'in_memory' else _open_sqlite_backend((scope,))
    with opened as backend:
        store = backend.open(scope)
        store.sessions.create(NewSession(session_id='sess-old', source='contract'))
        store.sessions.create(NewSession(session_id='sess-new', source='contract'))
        yield store, store.runtime.begin_epoch(instance_id='instance-carry')


def test_a_carry_keeps_the_row_queued_with_its_remainder_in_the_write_that_admits_the_moved_part(admissions_backend):
    from persistence.authority.admissions import QueuedReplacement
    from persistence.authority.vocabulary import ADMISSION_QUEUE_MAX
    from persistence.core.errors import AuthorityRefusal
    store, epoch = admissions_backend

    def admit(session_id, request_id, payload, **extras):
        return store.admissions.admit(epoch=epoch, principal_id='automation:route', session_id=session_id,
                                      request_id=request_id, payload=payload, **extras)
    before, _ = admit('sess-old', 'first', {'text': 'BEFORE'})
    mixed, _ = admit('sess-old', 'batch', {'text': 'JOB + CARD'})
    after, _ = admit('sess-old', 'last', {'text': 'AFTER'})
    stays = {'text': 'JOB + [moved]', 'carried': ['card']}
    moved, created = admit('sess-new', 'card', {'text': 'CARD'}, replaces=QueuedReplacement(mixed.admission_id, stays))
    assert created and moved.status == 'queued'
    # The row keeps its place and identity, holding what stays; nothing else on the old FIFO moved.
    kept = store.admissions.get(admission_id=mixed.admission_id)
    assert (kept.status, kept.request_id, kept.payload) == ('queued', 'batch', stays)
    assert [r.admission_id for r in store.admissions.list(session_id='sess-old')] == [
        before.admission_id, mixed.admission_id, after.admission_id]
    # The same request replays to its row; a carry of a row no longer queued writes nothing.
    assert admit('sess-new', 'card', {'text': 'CARD'}, replaces=QueuedReplacement(mixed.admission_id, stays)) == (
        moved, False)
    store.admissions.cancel(epoch=epoch, admission_id=after.admission_id)
    with pytest.raises(AuthorityRefusal, match='^admission_started$'):
        admit('sess-new', 'late', {'text': 'LATE'}, replaces=QueuedReplacement(after.admission_id, {'text': 'X'}))
    assert store.admissions.find(principal_id='automation:route', session_id='sess-new', request_id='late') is None
    assert store.admissions.get(admission_id=after.admission_id).payload == {'text': 'AFTER'}
    # A full fresh FIFO refuses before the carry's own step: the row is untouched.
    for n in range(ADMISSION_QUEUE_MAX - 1):
        admit('sess-new', f'fill{n}', {'text': 'fill'})
    with pytest.raises(AuthorityRefusal, match='^queue_full$'):
        admit('sess-new', 'over', {'text': 'BEFORE'}, replaces=QueuedReplacement(before.admission_id, {'text': 'Y'}))
    untouched = store.admissions.get(admission_id=before.admission_id)
    assert (untouched.status, untouched.payload) == ('queued', {'text': 'BEFORE'})


@pytest.mark.parametrize('split', [False, True])
@pytest.mark.parametrize('method', ['admit', 'rehome'])
def test_a_carried_batch_preserves_the_source_hold_under_its_new_identity(admissions_backend, split, method):
    from persistence.authority.admissions import QueuedReplacement
    from persistence.core.errors import AuthorityRefusal
    store, epoch = admissions_backend
    repo = store.admissions
    row, _ = repo.admit(epoch=epoch, principal_id='automation:route', session_id='sess-old',
                        request_id='batch', payload={'text': 'job and card'})
    repo.hold_queue(epoch=epoch, session_id='sess-old', request_ids=['batch'])
    remainder = {'text': 'job'} if split else None
    payload = {'text': 'card'}
    if method == 'admit':
        moved, _ = repo.admit(epoch=epoch, principal_id='automation:route', session_id='sess-new',
                              request_id='card', payload=payload, inherits_hold_from='sess-old',
                              replaces=QueuedReplacement(row.admission_id, remainder))
    else:
        moved_id, = repo.rehome_queued(epoch=epoch, old_session_id='sess-old', new_session_id='sess-new',
                                       principal_prefix='messaging:', carry={row.admission_id: ('card', payload, remainder)})
        moved = repo.get(admission_id=moved_id)
    assert (moved.request_id, moved.payload) == ('card', payload)
    assert repo.queue_hold(session_id='sess-new') == {'card'}
    with pytest.raises(AuthorityRefusal, match='^queue_held$'):
        repo.claim(epoch=epoch, session_id='sess-new')
    if split:
        assert repo.get(admission_id=row.admission_id).payload == remainder
        with pytest.raises(AuthorityRefusal, match='^queue_held$'):
            repo.claim(epoch=epoch, session_id='sess-old')


async def _rotation(monkeypatch, kinds, exhausted=False, previous=False, app=False):
    """A busy Discord DM, its first turn waiting, whose old conversation holds one queued batch of *kinds* (``process``/
    ``kanban`` in arrival order; a ``diagnostic`` card takes its own) at ``/new``; turns record ``(text, session id)``.
    ``exhausted``: that turn ends in compression exhaustion, whose reset rotates the route instead.
    ``previous``: the DM held an earlier conversation (``r.previous``) before the old one.
    ``app``: a connected app queued ``APP_FOLLOW_UP`` on the old conversation before the batch arrived."""
    from gateway.completion_batches import kanban_member
    from gateway.config import GatewayConfig, PlatformConfig
    from gateway.platforms.base import SendResult
    from gateway.platforms.event import MessageEvent
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.session_results import execution_result
    from gateway.wake import deliver_wake
    from plugins.platforms.discord.adapter import DiscordAdapter
    monkeypatch.setenv('DISCORD_ALLOWED_USERS', '42')
    runner = GatewayRunner(GatewayConfig())
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token='fixture-token', typing_indicator=False))

    async def send(chat_id, content, reply_to=None, metadata=None):
        return SendResult(success=True, message_id='sent')
    monkeypatch.setattr(adapter, 'send', send)
    adapter.gateway_runner = runner
    runner.adapters = {Platform.DISCORD: adapter}
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='owner')
    runner._wire_adapter_handlers(adapter)
    source = adapter.build_source(chat_id='42', chat_type='dm', user_id='42')
    key = runner.session_store._generate_session_key(source)
    running, finish, executed, origins = asyncio.Event(), asyncio.Event(), [], []

    class Agent:
        def interrupt(self, *args, **kwargs):
            pass

    async def turn(event, source, quick_key, run_generation):
        executed.append((event.text, runner.session_store.peek_session_id(quick_key)))
        origins.append((event.text, event.turn_origin()))  # what the turn binds for plugins and approvals
        if event.text == 'A':
            runner._session_state(quick_key).turn.agent = Agent()
            running.set()
            await finish.wait()
        captured = execution_result.get()
        if exhausted and event.text == 'A':
            result = {'failed': True, 'compression_exhausted': True, 'messages': []}
            if captured is not None:
                captured['result'] = result
            entry = runner.session_store.lookup_by_session_key(quick_key)
            await runner._hmwa_compression_exhaustion_reset(result, 'context exhausted', entry, quick_key, source)
            return 'reset'
        if captured is not None:
            captured['result'] = {'final_response': 'reply', 'messages': []}
        return 'reply'
    monkeypatch.setattr(runner, '_handle_message_with_agent', turn)
    earlier = None
    if previous:
        from tests.fixtures.storage_seed import seed_messages
        authority.register(source)
        earlier = runner.session_store.peek_session_id(key)
        seed_messages(authority.persistence, earlier, {'role': 'user', 'content': 'an earlier conversation'})
        runner.session_store.reset_session(key)
    await adapter.handle_message(MessageEvent(text='A', source=source, message_id='A'))
    await asyncio.wait_for(running.wait(), 10)
    old = runner.session_store.peek_session_id(key)

    async def card(n, kind='kanban'):
        category, event = ('diagnostic', 'blocked') if kind == 'diagnostic' else ('result', 'completed')
        await deliver_wake(adapter, text=f'KANBAN_RESULT{n}', source=source, notification_category=category, batch=[
            (f'board-a:t_rot{n}:1', kanban_member('board-a', f't_rot{n}', 'title', {event}),
             f'KANBAN_RESULT{n}', f'KANBAN_RESULT{n}')])
    if app:
        from gateway.session_contract import SessionRef, Submission
        from tests.gateway.test_authority_lane_moves_on import _app
        ref = SessionRef(authority.profile_id, authority.logical_owner(old))
        await authority.attach(_app(), ref)
        await authority.submit(_app(), Submission('follow', ref, {'text': 'APP_FOLLOW_UP'}, 'queue'))
    for n, kind in enumerate(kinds):
        if kind == 'process':
            await _pinned(runner, key, old, n)
        else:
            await card(n, kind)
    owner = authority.logical_owner(old)
    store = authority.persistence.admissions

    def automation(session_id):
        return [r for r in store.list(session_id=session_id, pending_only=False)
                if r.principal_id.startswith('automation:')]
    batch, *later = [r for r in automation(owner) if r.status == 'queued']
    assert len(later) == ('diagnostic' in kinds) and [m['kind'] for row in (batch, *later) for m in _members(row)] == [
        k.replace('diagnostic', 'kanban') for k in kinds]

    async def command(text):
        before = set(adapter._background_tasks)
        await adapter.handle_message(MessageEvent(text=text, source=source, message_id=text))
        if set(adapter._background_tasks) - before:
            await asyncio.wait_for(asyncio.gather(*(set(adapter._background_tasks) - before)), 10)

    async def settle():
        finish.set()
        for live in list(authority.sessions.values()):
            if live.task:
                await asyncio.wait_for(live.task, 12)

    def ran(marker):
        return [sid for text, sid in executed if marker in text]
    return SimpleNamespace(runner=runner, authority=authority, key=key, old=old, owner=owner, store=store,
                           batch=batch, automation=automation, command=command, settle=settle, ran=ran,
                           finish=finish, executed=executed, origins=origins, turn=turn, source=source,
                           previous=earlier, card=card)


async def _pinned(runner, key, sid, n):
    """A background process of conversation *sid* on the DM's route finishes with ``PINNED_OUTPUT<n>``."""
    evt = {'type': 'completion', 'session_id': f'proc_pinned{n}', 'started_at': 1.0, 'session_key': key,
           'parent_session_id': sid, 'platform': 'discord', 'chat_type': 'dm', 'chat_id': '42',
           'user_id': '42', 'command': 'make', 'exit_code': 0, 'output': f'PINNED_OUTPUT{n}'}
    assert await runner._inject_watch_notification(f'[proc_pinned{n} finished] PINNED_OUTPUT{n}', evt)


@pytest.mark.asyncio
@pytest.mark.parametrize('kinds', [('process', 'kanban'), ('kanban', 'process')])
@pytest.mark.parametrize('resumed', ['while_busy', 'after_the_turn'])
async def test_new_carries_the_kanban_part_of_a_mixed_batch_and_leaves_process_results_pinned(monkeypatch, kinds,
                                                                                            resumed):
    from session_rules.automation import automation_descriptor
    r = await _rotation(monkeypatch, kinds)
    try:
        await r.command('/new')
        new = r.runner.session_store.peek_session_id(r.key)
        assert new != r.old
        # One write: the batch keeps its place on the old conversation with its card marked as carried.
        [kept] = [row for row in r.automation(r.owner) if row.status == 'queued']
        assert kept.admission_id == r.batch.admission_id
        cards = [m['identity'] for m in _members(r.batch) if m['kind'] == 'kanban']
        assert automation_descriptor(kept.payload)['carried'] == cards
        # Every member keeps its index; the card's text left with it, so no reader of this row shows it.
        assert [m['identity'] for m in _members(kept)] == [m['identity'] for m in _members(r.batch)]
        assert 'KANBAN_RESULT' not in kept.payload['text'] and 'PINNED_OUTPUT' in kept.payload['text']
        await async_wait_until(lambda: r.ran('KANBAN_RESULT'), timeout=10, what='the carried card to run')
        await _finish_old_and_resume(r, resumed)
        # What stays is a pinned process result like a lone one (#55578): it runs on its own conversation if
        # that is resumed while it waits, and fails closed when the old turn ends first; never the card again.
        assert r.ran('KANBAN_RESULT') == [new]
        assert r.ran('PINNED_OUTPUT') == ([r.old] if resumed == 'while_busy' else [])
        # Each turn names the producer whose results it runs, never the card that left it.
        assert [origin for text, origin in r.origins if 'KANBAN_RESULT' in text] == ['kanban_wake']
        assert [origin for text, origin in r.origins if 'PINNED_OUTPUT' in text] == (
            ['process_notification'] if resumed == 'while_busy' else [])
        [ended] = [row for row in r.automation(r.owner) if row.admission_id == kept.admission_id]
        assert (ended.status, ended.outcome) == ('terminal', 'completed' if resumed == 'while_busy' else 'cancelled')
    finally:
        r.finish.set()
        r.runner.session_store.close_all_db_handles()


async def _finish_old_and_resume(r, resumed):
    """Return the route to the old conversation while its turn still runs (``while_busy``) or after it ended.
    ``/resume`` is refused while a turn runs on the route's conversation, so the fresh conversation's drain settles
    first; the route is back on the old conversation before that turn is released."""
    if resumed == 'while_busy':
        await _settle_current(r)
        await r.command('/resume ' + r.old)
        assert r.runner.session_store.peek_session_id(r.key) == r.old
        await r.settle()
    else:
        await r.settle()
        await r.command('/resume ' + r.old)
        assert r.runner.session_store.peek_session_id(r.key) == r.old
        await r.settle()


async def _settle_current(r):
    """The drain of the route's current conversation has settled every turn it started: a turn that entered its
    handler (``r.ran``) has not."""
    live = r.authority.sessions.get(r.authority.logical_owner(r.runner.session_store.peek_session_id(r.key)))
    if live is not None and live.task:
        await asyncio.wait_for(live.task, 12)


@pytest.mark.asyncio
@pytest.mark.parametrize('kinds', [('process', 'kanban'), ('kanban', 'kanban')])
@pytest.mark.parametrize('fault', ['queue_full', 'in_write', 'dequeued'])
async def test_a_refused_carry_writes_nothing_and_a_retry_carries_once(monkeypatch, kinds, fault):
    import persistence.sqlite.authority._admission_store as admission_store
    from gateway.session_automation import move_route_wakes
    from persistence.core.errors import AuthorityRefusal
    r = await _rotation(monkeypatch, kinds)
    try:
        real, faults, uuid4 = type(r.store).admit, [], admission_store.uuid.uuid4

        def admit(store, **kwargs):
            if kwargs['session_id'] != r.owner and kwargs['principal_id'].startswith('automation:') and not faults:
                faults.append(fault)
                if fault == 'queue_full':  # the fresh FIFO's cap refuses before anything is written
                    raise AuthorityRefusal('queue_full')
                if fault == 'dequeued':  # the batch left the queue between the move's read and its write
                    r.store.cancel(epoch=r.authority.epoch, admission_id=r.batch.admission_id)
                else:  # the write fails after the carry's own steps ran, before its insert
                    def broken():
                        raise RuntimeError('insert failed')
                    monkeypatch.setattr(admission_store.uuid, 'uuid4', broken)
                    try:
                        return real(store, **kwargs)
                    finally:
                        monkeypatch.setattr(admission_store.uuid, 'uuid4', uuid4)
            return real(store, **kwargs)
        monkeypatch.setattr(type(r.store), 'admit', admit)
        try:
            await r.command('/new')
        except RuntimeError as exc:
            assert fault == 'in_write' and str(exc) == 'insert failed'
        new = r.runner.session_store.peek_session_id(r.key)
        fresh = r.authority.logical_owner(new)
        assert new != r.old and faults == [fault] and r.automation(fresh) == []
        [unchanged] = [row for row in r.automation(r.owner) if row.admission_id == r.batch.admission_id]
        assert unchanged.payload == r.batch.payload  # nothing of the carry was written
        assert unchanged.status == ('terminal' if fault == 'dequeued' else 'queued')
        await move_route_wakes(r.runner, r.key, r.old)
        await move_route_wakes(r.runner, r.key, r.old)  # a second retry carries nothing twice
        carried = [row for row in r.automation(fresh) if 'KANBAN_RESULT' in row.payload['text']]
        assert len(carried) == (0 if fault == 'dequeued' else 1)
        if fault == 'dequeued':
            return
        await async_wait_until(lambda: r.ran('KANBAN_RESULT'), timeout=10, what='the carried cards to run')
        await _finish_old_and_resume(r, 'while_busy')
        assert r.ran('PINNED_OUTPUT') == ([r.old] if 'process' in kinds else [])
        assert r.ran('KANBAN_RESULT') == [new]  # both cards, in the one carried batch, once
    finally:
        r.finish.set()
        r.runner.session_store.close_all_db_handles()


def _refuse_fresh(r, monkeypatch, refusal):
    """Every automation admission to a conversation other than the old one raises ``refusal()`` while it returns an
    exception; ``attempts`` records when each was refused (monotonic seconds)."""
    import time
    real, attempts = type(r.store).admit, []

    def admit(store, **kwargs):
        if kwargs['session_id'] != r.owner and kwargs['principal_id'].startswith('automation:'):
            exc = refusal()
            if exc is not None:
                attempts.append(time.monotonic())
                raise exc
        return real(store, **kwargs)
    monkeypatch.setattr(type(r.store), 'admit', admit)
    return attempts


def _one_fresh_card_turn(r, new, kinds):
    """Every card ran once, in arrival order, on the fresh conversation; nothing ran twice or on the wrong one."""
    cards = [n for n, kind in enumerate(kinds) if kind != 'process']
    turns = ''.join(text for text, sid in r.executed if 'KANBAN_RESULT' in text)
    assert r.ran('KANBAN_RESULT') == [new] * (1 + ('diagnostic' in kinds))
    assert re.findall(r'KANBAN_RESULT(\d)', turns) == [str(n) for n in cards]  # once each, none overtook another
    assert r.ran('PINNED_OUTPUT') == []  # the pinned process result fails closed, as a lone one does (#55578)
    [ended] = [row for row in r.automation(r.owner) if row.admission_id == r.batch.admission_id]
    assert (ended.status, ended.outcome) == ('terminal', 'cancelled')


@pytest.mark.asyncio
@pytest.mark.parametrize('kinds', [('process', 'kanban'), ('kanban', 'process'), ('kanban',),
                                   ('diagnostic', 'process', 'kanban')])
@pytest.mark.parametrize('fault', ['queue_full', 'contention'])
@pytest.mark.parametrize('reset', ['new', 'exhausted'])
async def test_a_carry_refused_at_the_reset_runs_once_on_the_fresh_conversation_without_a_retry(monkeypatch, kinds,
                                                                                                fault, reset):
    """Nobody calls the move again: when the old turn ends, its drain carries what the batch still owes before it
    would refuse the row on the rotated route. A later batch waits behind the refused one and runs after it."""
    from persistence.core.errors import AuthorityRefusal, StoreUnavailable
    r = await _rotation(monkeypatch, kinds, exhausted=reset == 'exhausted')
    try:
        attempts = _refuse_fresh(r, monkeypatch, lambda: None if attempts else (
            AuthorityRefusal('queue_full') if fault == 'queue_full' else StoreUnavailable('storage contention')))
        if reset == 'new':
            try:
                await r.command('/new')
            except StoreUnavailable:
                assert fault == 'contention'  # the reset itself already rotated the route
        r.finish.set()
        await async_wait_until(lambda: r.ran('KANBAN_RESULT'), timeout=10, what='the owed card to run')
        await r.settle()
        new = r.runner.session_store.peek_session_id(r.key)
        assert new != r.old and len(attempts) == 1
        _one_fresh_card_turn(r, new, kinds)
    finally:
        r.finish.set()
        r.runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('kinds', [('process', 'kanban'), ('kanban',)])
@pytest.mark.parametrize('recovery', ['space', 'resume', 'restart'])
async def test_a_carry_the_fresh_fifo_keeps_refusing_waits_without_spinning_and_runs_once(monkeypatch, kinds,
                                                                                          recovery):
    """The fresh FIFO stays full after the old turn ended: the row waits queued (never cancelled), retried on the
    drain's backoff, until space frees, the chat resumes the old conversation, or a restart's drain carries it."""
    from gateway.session_authority import _CLAIM_RETRY_MIN_S
    from persistence.core.errors import AuthorityRefusal
    r = await _rotation(monkeypatch, kinds)
    full = [True]
    try:
        attempts = _refuse_fresh(r, monkeypatch, lambda: AuthorityRefusal('queue_full') if full[0] else None)
        await r.command('/new')
        new = r.runner.session_store.peek_session_id(r.key)
        r.finish.set()
        await async_wait_until(lambda: len(attempts) >= 4, timeout=10, what='the drain to retry the carry')
        waiting = [row for row in r.automation(r.owner) if row.admission_id == r.batch.admission_id]
        assert [row.status for row in waiting] == ['queued'] and not r.ran('KANBAN_RESULT')
        # The first attempt is the reset's; the drain's retries back off from its storage retry's floor.
        assert all(later - earlier >= _CLAIM_RETRY_MIN_S for earlier, later in itertools.pairwise(attempts[1:]))
        if recovery == 'space':
            full[0] = False
            await async_wait_until(lambda: r.ran('KANBAN_RESULT'), timeout=15, what='the owed card to run')
            await r.settle()
            _one_fresh_card_turn(r, new, kinds)
        elif recovery == 'resume':
            await r.command('/resume ' + r.old)
            await async_wait_until(lambda: r.ran('KANBAN_RESULT'), timeout=15, what='the batch to run where it is')
            await r.settle()
            # The route came back: the whole batch runs once on the old conversation; nothing was carried.
            assert r.ran('KANBAN_RESULT') == [r.old]
            assert r.ran('PINNED_OUTPUT') == ([r.old] if 'process' in kinds else [])
            assert r.automation(r.authority.logical_owner(new)) == []
        else:
            await _restart_and_recover(r, monkeypatch, full)
            _one_fresh_card_turn(r, new, kinds)
    finally:
        full[0] = False
        r.finish.set()
        r.runner.session_store.close_all_db_handles()


async def _restart_and_recover(r, monkeypatch, full, replay=None):
    """The runtime stops while the old drain waits (the row stays queued), and a new runtime over the same
    stores boots: its recovery mounts the old conversation, whose drain carries the card. ``replay(restarted)``
    runs on the new runtime before that recovery."""
    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner
    from gateway.run_runtime import recover_profile_native_sessions
    from gateway.session_authority import initialize_session_authority
    from gateway.session_results import execution_result
    r.runner._draining = True
    await asyncio.wait_for(r.authority.sessions[r.owner].task, 12)
    [waiting] = [row for row in r.automation(r.owner) if row.admission_id == r.batch.admission_id]
    assert waiting.status == 'queued' and not r.ran('KANBAN_RESULT')
    full[0] = False
    restarted = GatewayRunner(GatewayConfig())
    restarted.adapters = dict(r.runner.adapters)
    adapter = restarted.adapters[Platform.DISCORD]
    adapter.gateway_runner = restarted

    async def turn(event, source, quick_key, run_generation):
        r.executed.append((event.text, restarted.session_store.peek_session_id(quick_key)))
        captured = execution_result.get()
        if captured is not None:
            captured['result'] = {'final_response': 'reply', 'messages': []}
        return 'reply'
    monkeypatch.setattr(restarted, '_handle_message_with_agent', turn)
    cold = await initialize_session_authority(restarted, profile_id='default', instance_id='restarted')
    restarted._wire_adapter_handlers(adapter)
    try:
        if replay is not None:
            await replay(restarted)
        assert (await recover_profile_native_sessions(restarted, cold)).get(r.owner) == 'detached'
        await async_wait_until(lambda: r.ran('KANBAN_RESULT'), timeout=15, what='the owed card to run')
        for live in list(cold.sessions.values()):
            if live.task:
                await asyncio.wait_for(live.task, 12)
    finally:
        restarted.session_store.close_all_db_handles()


async def _replayed_after_reset(monkeypatch, old, reset, full, say=True):
    """``_rotation`` whose old conversation also accepted card Y (``KANBAN_RESULT_REPLAYED``) of a notifier claim
    whose next event Z (``FINAL_HANDOFF``, the same task completed again) was refused, so the notifier redelivers
    both. *old* is the old batch: ``card`` (card X, then Y), ``process_card`` (a process result, then Y) or
    ``card_process`` (X, Y, then a process result). Every carry to another conversation is refused while
    ``full[0]``; then the route resets (*reset*), and Y is still queued on the old conversation. ``say``: the person
    then writes on the fresh conversation (else it holds no message yet)."""
    from hermes_cli import kanban_db as kb
    from plugins.kanban.dashboard.plugin_api import _set_status_direct
    from persistence.core.errors import AuthorityRefusal
    r = await _rotation(monkeypatch, ('process',) if old == 'process_card' else ('kanban',),
                        exhausted=reset == 'exhausted')
    real, refused = type(r.store).admit, []

    def admit(store, **kwargs):
        if 'FINAL_HANDOFF' in str(kwargs['payload'].get('text')) and not refused:
            refused.append(kwargs['session_id'])
            raise AuthorityRefusal('queue_full')
        if kwargs.get('replaces') is not None and kwargs['session_id'] != r.owner and full[0]:
            raise AuthorityRefusal('queue_full')
        return real(store, **kwargs)
    monkeypatch.setattr(type(r.store), 'admit', admit)
    task = _subscribe(r.source, r.key)
    _complete(task, 'KANBAN_RESULT_REPLAYED')
    assert _board(_set_status_direct, task, 'ready')
    assert _board(kb.complete_task, task, summary='FINAL_HANDOFF\n' + 'HANDOFF_DETAIL ' * 99, fire_lifecycle_hook=False)
    assert len(await _notify(r.runner)) == 1 and refused == [r.owner]
    if old == 'card_process':
        await _pinned(r.runner, r.key, r.old, 2)
    [batch] = [row for row in r.automation(r.owner) if row.status == 'queued']
    assert 'KANBAN_RESULT_REPLAYED' in batch.payload['text'] and 'FINAL_HANDOFF' not in batch.payload['text']
    r.batch, r.task = batch, task
    if reset == 'new':
        await r.command('/new')
    else:
        r.finish.set()
        await async_wait_until(lambda: r.runner.session_store.peek_session_id(r.key) != r.old, timeout=10,
                               what='the exhaustion reset')
    assert [row.status for row in r.automation(r.owner) if row.admission_id == batch.admission_id] == ['queued']
    if say:
        await _say(r, 'after the reset')
    return r


async def _say(r, text):
    """The person writes *text* on the route's current conversation and its turn ends: the conversation now holds
    the committed message a route wake borrows its sender from."""
    await r.command(text)
    await async_wait_until(lambda: r.ran(text), timeout=10, what=f'{text!r} to run')
    await _settle_current(r)


@pytest.mark.asyncio
@pytest.mark.parametrize('old', ['card', 'process_card', 'card_process'])
@pytest.mark.parametrize('reset', ['new', 'exhausted'])
@pytest.mark.parametrize('then', ['resume', 'drain', 'restart'])
async def test_a_notifier_replay_after_a_reset_admits_only_what_the_old_conversation_did_not_accept(
        monkeypatch, board, old, reset, then):
    """The notifier replays Y and Z on the fresh conversation while the old one still owes Y, before its turn
    ends: only Z is admitted there. Y then runs once: where it is when the route comes back (``resume``), else
    carried by the old drain (``drain``, and after a restart that replays first, ``restart``)."""
    full = [True]
    r = await _replayed_after_reset(monkeypatch, old, reset, full)
    try:
        new = r.runner.session_store.peek_session_id(r.key)
        if then == 'restart':
            r.finish.set()
            claims = []

            async def replay(runner):
                claims.extend(await _notify(runner))
            await _restart_and_recover(r, monkeypatch, full, replay=replay)
            assert len(claims) == 1
        else:
            assert len(await _notify(r.runner)) == 1
            await async_wait_until(lambda: r.ran('FINAL_HANDOFF'), timeout=10, what='the missing event to run')
            await _settle_current(r)
            assert not r.ran('KANBAN_RESULT_REPLAYED')
            if then == 'resume':
                await r.command('/resume ' + r.old)
                assert r.runner.session_store.peek_session_id(r.key) == r.old
            else:
                full[0] = False
            await r.settle()
            assert await _notify(r.runner) == []  # the claim was acknowledged; nothing replays again
        where = r.old if then == 'resume' else new
        assert r.ran('FINAL_HANDOFF') == [new]
        assert r.ran('KANBAN_RESULT_REPLAYED') == [where]
        assert r.ran('KANBAN_RESULT0') == ([] if old == 'process_card' else [where])
        assert r.ran('PINNED_OUTPUT') == ([r.old] if then == 'resume' and old != 'card' else [])
        fresh = r.authority.logical_owner(new)
        assert [row.status for row in r.automation(r.owner) + r.automation(fresh)
                if row.status != 'terminal'] == []  # nothing stays owed, no drain left waiting on a conflict
    finally:
        r.finish.set()
        r.runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('kinds', [('kanban',), ('process', 'kanban')])
@pytest.mark.parametrize('reset', ['new', 'exhausted'])
async def test_a_carry_skips_what_the_fresh_conversation_already_accepted_and_still_settles(monkeypatch, kinds,
                                                                                           reset):
    """A result the fresh conversation already holds (accepted there before the carry, as the previous build's replay
    did: its check read only the route's current conversation) is never carried again, and the old row settles even
    when nothing is left to carry."""
    import gateway.completion_batches as batches
    from persistence.core.errors import AuthorityRefusal
    full = [True]
    r = await _rotation(monkeypatch, kinds, exhausted=reset == 'exhausted')
    try:
        real = type(r.store).admit

        def admit(store, **kwargs):
            if kwargs.get('replaces') is not None and kwargs['session_id'] != r.owner and full[0]:
                raise AuthorityRefusal('queue_full')
            return real(store, **kwargs)
        monkeypatch.setattr(type(r.store), 'admit', admit)
        if reset == 'new':
            await r.command('/new')
        else:
            r.finish.set()
            await async_wait_until(lambda: r.runner.session_store.peek_session_id(r.key) != r.old, timeout=10,
                                   what='the exhaustion reset')
        new = r.runner.session_store.peek_session_id(r.key)
        await _say(r, 'after the reset')
        n = kinds.index('kanban')
        with monkeypatch.context() as previous_build:
            previous_build.setattr(batches, 'reset_lineage', lambda authority, store, owner: [(owner, None)])
            await r.card(n)
        [card] = [m['identity'] for m in _members(r.batch) if m['kind'] == 'kanban']
        fresh = r.authority.logical_owner(new)
        assert [m['identity'] for row in r.automation(fresh) for m in _members(row)] == [card]
        full[0] = False
        await r.settle()
        assert r.ran('KANBAN_RESULT') == [new] and r.ran('PINNED_OUTPUT') == []
        [ended] = [row for row in r.automation(r.owner) if row.admission_id == r.batch.admission_id]
        assert (ended.status, ended.outcome) == ('terminal', 'cancelled')
    finally:
        r.finish.set()
        r.runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('kinds', [('kanban',), ('process', 'kanban')])
@pytest.mark.parametrize('away', ['stop', 'new'])
async def test_a_batch_whose_route_was_resumed_onto_an_unrelated_conversation_is_never_carried_there(
        monkeypatch, kinds, away):
    """The DM's earlier conversation is resumed while the old turn still runs (after /stop, or after a /new whose
    carry was refused): the old conversation was not reset into it, so its batch is refused as before, never run in
    the resumed conversation or in the fresh one the route left."""
    from persistence.core.errors import AuthorityRefusal
    r = await _rotation(monkeypatch, kinds, previous=True)
    try:
        attempts = _refuse_fresh(r, monkeypatch, lambda: None if attempts else AuthorityRefusal('queue_full'))
        await r.command('/' + away)
        if away == 'new':
            await _settle_current(r)
        await r.command('/resume ' + r.previous)
        assert r.runner.session_store.peek_session_id(r.key) == r.previous
        await r.settle()
        assert r.ran('KANBAN_RESULT') == [] and r.ran('PINNED_OUTPUT') == []
        assert r.automation(r.previous) == []
        assert len(attempts) == (1 if away == 'new' else 0)  # only the reset's own carry was ever tried
        [ended] = [row for row in r.automation(r.owner) if row.admission_id == r.batch.admission_id]
        assert (ended.status, ended.outcome) == ('terminal', 'cancelled')
    finally:
        r.finish.set()
        r.runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('kinds', [('kanban',), ('process', 'kanban')])
async def test_a_batch_owed_across_two_resets_runs_once_on_the_latest_conversation(monkeypatch, kinds):
    from persistence.core.errors import AuthorityRefusal
    r = await _rotation(monkeypatch, kinds, previous=True)
    try:
        full = [True]
        attempts = _refuse_fresh(r, monkeypatch, lambda: AuthorityRefusal('queue_full') if full[0] else None)
        await r.command('/new')
        first = r.runner.session_store.peek_session_id(r.key)
        await _say(r, 'in the first fresh conversation')
        await r.command('/new')  # idle with history now: the person confirms it
        await r.command('/approve')
        latest = r.runner.session_store.peek_session_id(r.key)
        assert len({r.previous, r.old, first, latest}) == 4 and len(attempts) == 1
        full[0] = False
        await r.settle()  # the old drain carries the batch to the latest conversation, whose drain runs it
        await async_wait_until(lambda: r.ran('KANBAN_RESULT'), timeout=10, what='the carried card to run')
        await _settle_current(r)
        assert r.ran('KANBAN_RESULT') == [latest] and r.ran('PINNED_OUTPUT') == []
        assert r.automation(r.authority.logical_owner(first)) == [] and r.automation(r.previous) == []
    finally:
        r.finish.set()
        r.runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('kinds', [('kanban',), ('process', 'kanban')])
async def test_a_batch_left_on_the_old_conversation_runs_there_when_its_drain_claims_during_the_resume(
        monkeypatch, kinds):
    """/resume names the old conversation again while its turn ends: the store names it at once, its lane comes
    back onto the route when the store's announcement reaches the loop (``watch_routes``). Its drain claiming in
    between conflicts; the batch the refused carry left there waits for that move and runs there once."""
    import gateway.session_automation as automation
    from persistence.core.errors import AuthorityRefusal
    r = await _rotation(monkeypatch, kinds)
    try:
        attempts = _refuse_fresh(r, monkeypatch, lambda: AuthorityRefusal('queue_full'))
        await r.command('/new')
        await _settle_current(r)
        announce, held, conflicts = r.runner.session_store.route_named, [], []

        def delayed(route, session_id, origin):
            if session_id != r.old:
                return announce(route, session_id, origin)
            held.append((route, session_id, origin))
        monkeypatch.setattr(r.runner.session_store, 'route_named', delayed)
        check = automation.check_automation_route

        def counted(runner, payload, session_id, *args):
            try:
                return check(runner, payload, session_id, *args)
            except AuthorityRefusal:
                conflicts.append(session_id)
                raise
        monkeypatch.setattr(automation, 'check_automation_route', counted)
        await r.command('/resume ' + r.old)
        assert r.runner.session_store.peek_session_id(r.key) == r.old and len(held) == 1
        r.finish.set()
        await async_wait_until(lambda: conflicts.count(r.old) >= 2, timeout=10, what='the old head to conflict twice')
        announce(*held[0])
        await r.settle()
        assert r.ran('KANBAN_RESULT') == [r.old] and len(attempts) == 1
        assert r.ran('PINNED_OUTPUT') == ([r.old] if 'process' in kinds else [])
        [ended] = [row for row in r.automation(r.owner) if row.admission_id == r.batch.admission_id]
        assert (ended.status, ended.outcome) == ('terminal', 'completed')
    finally:
        r.finish.set()
        r.runner.session_store.close_all_db_handles()


def _classic(monkeypatch):
    """Every wake that takes the classic adapter path (``admit_internal_event``): its text, recorded."""
    from gateway import wake
    seen, real = [], wake.admit_internal_event

    async def observed(adapter, event):
        seen.append(event.text)
        return await real(adapter, event)
    monkeypatch.setattr(wake, 'admit_internal_event', observed)
    return seen


@pytest.mark.asyncio
@pytest.mark.parametrize('kinds', [('kanban',), ('process', 'kanban'), ('kanban', 'process')])
@pytest.mark.parametrize('reset', ['new', 'exhausted'])
async def test_a_replay_before_the_first_message_on_the_fresh_conversation_runs_the_owed_card_once(monkeypatch, kinds,
                                                                                                  reset):
    """The notifier replays a card the old conversation accepted (its acknowledgement was lost) before anyone writes
    on the fresh conversation, which so holds no message a FIFO wake could borrow its sender from. The card is owned
    across the proved reset: the replay is acknowledged without a classic turn, and the old drain carries it once."""
    from gateway.wake import WakeNotAccepted
    from persistence.core.errors import AuthorityRefusal
    r = await _rotation(monkeypatch, kinds, exhausted=reset == 'exhausted')
    full = [True]
    try:
        _refuse_fresh(r, monkeypatch, lambda: AuthorityRefusal('queue_full') if full[0] else None)
        classic = _classic(monkeypatch)
        if reset == 'new':
            await r.command('/new')
        else:
            r.finish.set()
            await async_wait_until(lambda: r.runner.session_store.peek_session_id(r.key) != r.old, timeout=10,
                                   what='the exhaustion reset')
        new = r.runner.session_store.peek_session_id(r.key)
        fresh = r.authority.logical_owner(new)
        n = kinds.index('kanban')
        pending = r.runner.session_store._rows_pending
        await async_wait_until(lambda: new not in pending, timeout=10, what='the reset to write its rows')
        pending.add(new)  # a replay while the reset has published the route but not written its rows yet
        with pytest.raises(WakeNotAccepted):
            await r.card(n)  # decides nothing: the notifier rewinds
        pending.discard(new)
        await r.card(n)
        assert classic == [] and r.ran('KANBAN_RESULT') == [] and r.automation(fresh) == []
        full[0] = False
        r.finish.set()
        await async_wait_until(lambda: r.ran('KANBAN_RESULT'), timeout=15, what='the owed card to run')
        await r.settle()
        _one_fresh_card_turn(r, new, kinds)
        assert classic == []
    finally:
        r.finish.set()
        r.runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('old', ['card', 'process_card', 'card_process'])
@pytest.mark.parametrize('reset', ['new', 'exhausted'])
@pytest.mark.parametrize('owed', ['waiting', 'ran'])
async def test_a_partly_owned_replay_before_the_first_fresh_message_delivers_only_the_rest_without_a_new_message(
        monkeypatch, board, old, reset, owed):
    """The notifier replays Y and Z before anyone writes on the fresh conversation, which so takes no FIFO wake; the
    classic path would run Y twice. ``waiting``: the old conversation still owes Y, so the claim is rewound and nothing
    runs; its drain carries Y and the next poll admits only Z, behind it. ``ran``: Y already ran (carried to X, which
    the person then reset into C), and no carry will open C's FIFO, so Z alone takes the classic path at once."""
    full = [True]
    r = await _replayed_after_reset(monkeypatch, old, reset, full, say=False)
    try:
        owner_of = r.authority.logical_owner
        first = owner_of(r.runner.session_store.peek_session_id(r.key))

        async def carried():
            full[0] = False
            r.finish.set()
            await async_wait_until(lambda: r.ran('KANBAN_RESULT_REPLAYED'), timeout=15, what='the carried card to run')
            await r.settle()
        if owed == 'ran':
            await carried()
            await r.command('/new')
            await r.command('/approve')  # an idle conversation: the person confirms the reset
        new = r.runner.session_store.peek_session_id(r.key)
        classic = _classic(monkeypatch)
        assert len(await _notify(r.runner)) == 1
        if owed == 'waiting':
            assert classic == [] and r.automation(owner_of(new)) == [] and not r.ran('FINAL_HANDOFF')
            assert not r.ran('KANBAN_RESULT_REPLAYED')  # rewound: nothing runs before the carry
            await carried()
            assert len(await _notify(r.runner)) == 1  # the rewound claim, polled again
        await async_wait_until(lambda: r.ran('FINAL_HANDOFF'), timeout=10, what='the missing event to run')
        await _settle_current(r)
        assert await _notify(r.runner) == []  # acknowledged: nothing replays again
        # Worded as the notifier's classic wake (the handoff's first line, the task to read), never the whole handoff.
        assert [(text.count('FINAL_HANDOFF'), 'KANBAN_RESULT_REPLAYED' in text, 'HANDOFF_DETAIL' in text,
                 r.task in text) for text in classic] == ([(1, False, False, True)] if owed == 'ran' else [])
        assert [owner_of(sid) for sid in r.ran('KANBAN_RESULT_REPLAYED')] == [first] and r.ran('FINAL_HANDOFF') == [new]
        assert [owner_of(sid) for sid in r.ran('KANBAN_RESULT0')] == ([] if old == 'process_card' else [first])
        assert r.ran('PINNED_OUTPUT') == []
        texts = [text for text, _sid in r.executed]
        replayed = next(i for i, text in enumerate(texts) if 'KANBAN_RESULT_REPLAYED' in text)
        assert replayed < next(i for i, text in enumerate(texts) if 'FINAL_HANDOFF' in text)
        assert [row.status for sid in (r.owner, first, owner_of(new)) for row in r.automation(sid)
                if row.status != 'terminal'] == []
    finally:
        r.finish.set()
        r.runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('kinds', [('kanban',), ('process', 'kanban'), ('kanban', 'process'), ('diagnostic', 'kanban')])
@pytest.mark.parametrize('fault', ['queue_full', 'contention', 'restart', 'receipt'])
@pytest.mark.parametrize('reset', ['new', 'exhausted'])
async def test_a_detached_app_prompt_ahead_of_the_owed_batch_never_cancels_its_card(monkeypatch, kinds, fault, reset):
    """A connected app queued a follow-up on the old conversation before the results arrived, and the reset's carry
    was refused. When the old turn ends the app's prompt runs there first, reopening it (its end reason cleared). The
    reset recorded what it owes the fresh conversation, so the drain still carries each card there, run once in order:
    also when a restart's drain carries them, or storage refused that record at the reset and before the reopen."""
    from persistence.core.errors import AuthorityRefusal, StoreUnavailable
    r = await _rotation(monkeypatch, kinds, exhausted=reset == 'exhausted', app=True)
    full, meta, refused = [True], type(r.authority.persistence.state_meta), []
    try:
        def record(store, key, value, write=meta.set):
            if fault == 'receipt' and key.startswith('completion_batch.reset') and len(refused) < 2:
                refused.append(key)
                raise StoreUnavailable('storage contention')
            return write(store, key, value)
        monkeypatch.setattr(meta, 'set', record)

        def refusal():
            if fault == 'restart':
                return AuthorityRefusal('queue_full') if full[0] else None
            return None if attempts else (
                AuthorityRefusal('queue_full') if fault == 'queue_full' else StoreUnavailable('storage contention'))
        attempts = _refuse_fresh(r, monkeypatch, refusal)
        if reset == 'new':
            try:
                await r.command('/new')
            except StoreUnavailable:
                assert fault == 'contention'  # the reset itself already rotated the route
        r.finish.set()
        await async_wait_until(lambda: r.runner.session_store.peek_session_id(r.key) != r.old, timeout=10,
                               what='the reset')
        new = r.runner.session_store.peek_session_id(r.key)
        if fault == 'restart':
            await async_wait_until(lambda: r.ran('APP_FOLLOW_UP') and len(attempts) >= 2, timeout=10,
                                   what='the app prompt to run and the drain to retry the carry')
            await _restart_and_recover(r, monkeypatch, full)
        else:
            await async_wait_until(lambda: r.ran('KANBAN_RESULT'), timeout=15, what='the owed card to run')
            await r.settle()
        # The app's prompt ran once, in the old conversation (on its own lane, not the chat's route).
        [app] = [row for row in r.store.list(session_id=r.owner, pending_only=False) if row.principal_id.startswith('app')
                 or 'APP_FOLLOW_UP' in str(row.payload.get('text'))]
        assert (app.status, app.outcome) == ('terminal', 'completed') and len(r.ran('APP_FOLLOW_UP')) == 1
        _one_fresh_card_turn(r, new, kinds)
        assert len(refused) == (2 if fault == 'receipt' else 0)
    finally:
        full[0] = False
        r.finish.set()
        r.runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_card_run_before_the_reset_is_not_run_again_after_an_app_prompt_reopens_its_conversation(monkeypatch):
    """The card ran on the old conversation, its acknowledgement lost; after the reset an app's prompt reopened it,
    clearing the end that proved the reset. A retry runs nothing again; a card no conversation took still runs."""
    from gateway.session_contract import SessionRef
    from tests.gateway.test_authority_lane_moves_on import _app_turn
    r = await _rotation(monkeypatch, ('kanban',), app=True)
    try:
        await r.settle()
        await r.command('/new')
        await r.command('/approve')  # an idle conversation: the person confirms the reset
        new = r.runner.session_store.peek_session_id(r.key)
        assert await _app_turn(r.authority, SessionRef(r.authority.profile_id, r.owner), 'AGAIN') == (
            'terminal', 'completed')
        assert new != r.old and r.authority.persistence.sessions.get(r.old).end_reason is None
        classic = _classic(monkeypatch)
        await r.card(0)
        await r.card(1)
        await async_wait_until(lambda: r.ran('KANBAN_RESULT1'), timeout=10, what='the new card to run')
        await _settle_current(r)
        assert classic == ['KANBAN_RESULT1'] and r.ran('KANBAN_RESULT0') == [r.old] and r.ran('KANBAN_RESULT1') == [new]
    finally:
        r.finish.set()
        r.runner.session_store.close_all_db_handles()


async def _desktop(tmp_path, monkeypatch, context_length, surface='gui', native_images=False, native_media=False):
    """A Desktop session busy with a launched turn, on a route whose model has *context_length* (and takes images
    natively when *native_images*, audio files and videos too when *native_media*)."""
    g = _Gateway(tmp_path, monkeypatch)
    for _name, home in g.homes:
        config = json.loads((home / 'config.yaml').read_text())
        config['model']['context_length'] = context_length
        if native_images:
            config['agent'] = {'image_input_mode': 'native'}
        if native_media:
            config['agent'] = {f'{kind}_input_mode': 'native' for kind in ('image', 'audio', 'video')}
        (home / 'config.yaml').write_text(json.dumps(config))
    await g.start()
    a = g.secondary
    viewer = g.connect(a)
    sid = g.create(a, viewer, 'desk', surface).session_id
    # The prompt a real first turn froze on the session row, which prices the next request.
    a.persistence.sessions.update_system_prompt(sid, 'Synthetic system prompt.')
    resumed = await viewer.dispatch({'id': 'resume', 'method': 'session.resume', 'params': {'session_id': sid}})
    g.gate = asyncio.Event()
    started = await viewer.dispatch({'id': 'launch', 'method': 'prompt.submit',
                                     'params': {'session_id': sid, 'input_id': 'launch', 'text': 'launch'}})
    assert 'result' in started, started
    await async_wait_until(lambda: g.turns, timeout=10, what='the launched turn')
    live = a.sessions[sid]
    return SimpleNamespace(g=g, a=a, viewer=viewer, sid=sid, live=live, source=live.source, route=live.route,
                           subscription=resumed['result']['subscription_id'])


def _budgets(monkeypatch):
    from gateway import completion_batches
    budgets, measured = [], completion_batches.turn_budget

    async def recorded(*args):
        budgets.append(await measured(*args))
        return budgets[-1]
    monkeypatch.setattr(completion_batches, 'turn_budget', recorded)
    return budgets


def _handles(text):
    """``(listed held handles, index reads)`` a fitted turn names: each read is the registered tool's arguments
    exactly as the turn gives them."""
    pages = re.findall(r'session_id="(held:[0-9a-f]+)", offset=(\d+)(?:, limit=(\d+))?', text)
    return re.findall(r'- (held:[0-9a-f]+:\d+)  ', text), [
        {'handle': handle, 'offset': int(offset), **({'limit': int(limit)} if limit else {})}
        for handle, offset, limit in pages]


def _paged(paged):
    """Every index line the turn's index reads return, unfiltered and in order (the caller binds the owner)."""
    return [line for args in paged for line in _read(**args)['output'].splitlines()]


def _index(handles):
    return [int(handle.rsplit(':', 1)[1]) for handle in handles]


@pytest.mark.asyncio
@pytest.mark.parametrize('case', ['cards_first', 'jobs_first', 'single', 'room', 'all32', 'all32_room'])
async def test_a_busy_burst_reaches_the_model_fitted_with_a_follow_up_prompt_once(tmp_path, monkeypatch, board,
                                                                                    case):
    from agent.model_metadata import estimate_tokens_rough
    from gateway.session_authorities import owner_scope
    from gateway.session_context import scoped_current_session_id
    d = await _desktop(tmp_path, monkeypatch, 65536 if case.endswith('room') else 8192)
    budgets = _budgets(monkeypatch)
    try:
        runner = d.g.runner
        markers = []

        async def card(n, body):
            markers.append(f'CARD_{n:02d}')
            _complete(_subscribe(d.source, d.route), f'CARD_{n:02d}\n{body}')
            await _notify(runner)

        async def job(n):
            markers.append(f'JOB_{n:02d}')
            text, evt = _job(runner, d.source, d.route, d.sid, f'proc_{n:02d}', f'JOB_{n:02d} ' + 'result ' * 110)
            assert await runner._enqueue_process_completion_notification(text, evt) is True
        if case == 'single':
            await card(0, 'Detail line. ' * 3700)
        elif case.startswith('all32'):
            for n in range(16):
                await card(n, 'evidence ' * 110)
                await job(n)
        else:
            for n in range(15):
                if case == 'jobs_first' and n % 3 == 0:
                    await job(n // 3)
                await card(n, 'evidence ' * 110)
                if case != 'jobs_first' and n % 3 == 2:
                    await job(n // 3)
        prompt = await d.viewer.dispatch({'id': 'q', 'method': 'prompt.submit', 'params': {
            'session_id': d.sid, 'input_id': 'question', 'text': 'MY_QUESTION'}})
        assert 'result' in prompt, prompt
        rows = d.g.rows(d.a, d.sid)
        [batch] = _automation([r for r in rows if r.status == 'queued'])
        assert len(_members(batch)) == len(markers)
        d.g.gate.set()
        await d.g.settled(d.a, d.sid, len(rows))
        turns = [t.text for t in d.g.turns[1:]]
        # The prompt joins a batch a process result heads and runs after one a Kanban wake heads, once either way.
        assert sum(t.count('MY_QUESTION') for t in turns) == 1
        [turn] = [t for t in turns if 'background results' in t or 'CARD_' in t]
        assert len(budgets) == 1 and estimate_tokens_rough(turn) <= budgets[0]
        # Each shown result exactly once, in arrival order.
        inline = re.findall(r'\b((?:CARD|JOB)_\d\d)\b', turn)
        assert inline == [m for m in markers if m in inline]
        if case.endswith('room'):
            assert inline == markers and 'held:' not in turn
            return
        counts = re.search(
            r'(\d+) background results arrived .*? (\d+) are in this message in full .*?; (\d+) are held', turn)
        assert counts and int(counts[1]) == len(markers) and int(counts[2]) == len(inline)
        assert int(counts[2]) + int(counts[3]) == len(markers) and 'held:' in turn
        # Every held result is reachable from the turn through the registered tool: listed, or on a paged index.
        listed, paged = _handles(turn)
        with owner_scope(d.a), scoped_current_session_id(d.sid):
            rest = [line.split()[0] for line in _paged(paged)]
            reached = [_read(handle, limit=3000)['output'] for handle in listed + rest]
        bodies = _bodies(batch)
        shown = [n for n, body in enumerate(bodies) if body in turn]
        assert sorted(shown + _index(listed + rest)) == list(range(len(markers)))
        assert [bodies[n] for n in _index(listed + rest)] == reached
        if paged:
            assert len(rest) == int(re.search(r'(\d+) more held results', turn)[1])
    finally:
        d.g.gate.set()
        await d.g.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize('surface', ['gui', 'cli'])
async def test_a_follow_up_file_reference_is_priced_before_the_results_are_fitted(tmp_path, monkeypatch, board,
                                                                                    surface):
    from agent.model_metadata import estimate_messages_tokens_rough
    from gateway.session_cli_turn import cli_turn
    (tmp_path / 'notes.txt').write_text('BLOB_MARKER\n' + 'line of context\n' * 400)
    (tmp_path / 'secret.txt').write_text('SECRET_MARKER\n')
    d = await _desktop(tmp_path, monkeypatch, 8192, surface)
    budgets, seen, model = _budgets(monkeypatch), [], d.g.runner._run_agent

    async def at_model(message, *args, **kwargs):
        seen.append(cli_turn(kwargs.get('inbound_message_id')).get('api_text') or message)
        return await model(message, *args, **kwargs)
    monkeypatch.setattr(d.g.runner, '_run_agent', at_model)
    try:
        for n in range(14):
            _complete(_subscribe(d.source, d.route), f'CARD_{n:02d} see @file:secret.txt\n' + 'evidence ' * 120)
            await _notify(d.g.runner)
        # The batch's last result is a process exit, so the follow-up joins it: one turn prices both.
        text, evt = _job(d.g.runner, d.source, d.route, d.sid, 'proc_last', 'JOB_LAST see @file:secret.txt')
        assert await d.g.runner._enqueue_process_completion_notification(text, evt) is True
        extra = {'api_text': 'API_ONLY MY_QUESTION @file:notes.txt'} if surface == 'cli' else {}
        prompt = await d.viewer.dispatch({'id': 'q', 'method': 'prompt.submit', 'params': {
            'session_id': d.sid, 'input_id': 'question', 'text': 'MY_QUESTION @file:notes.txt', **extra}})
        assert 'result' in prompt, prompt
        rows = d.g.rows(d.a, d.sid)
        d.g.gate.set()
        await d.g.settled(d.a, d.sid, len(rows))
        [message] = [m for m in seen if 'MY_QUESTION' in m]
        # The person's reference is expanded once and priced; the results are fitted to what that leaves, with the
        # message priced as the request carries it (each of the file's newlines escaped), not as its raw text.
        assert message.count('BLOB_MARKER') == 1 and message.count('MY_QUESTION') == 1
        assert len(budgets) == 1 and estimate_messages_tokens_rough([{'role': 'user', 'content': message}]) <= budgets[0]
        assert 'held:' in message and 'CARD_' in message
        # A result's own reference text is never expanded: results confer no user authority.
        assert 'SECRET_MARKER' not in message
    finally:
        d.g.gate.set()
        await d.g.stop()


async def _native_burst(d, monkeypatch):
    """``(budgets, sent)`` of a busy burst (14 cards, a process exit); ``sent``: what the run sends for MY_QUESTION."""
    from gateway.run_turn_runner import TurnRunner
    from gateway.turn_context import TurnContext
    budgets, sent, model = _budgets(monkeypatch), [], d.g.runner._run_agent

    async def at_model(message, context_prompt, history, source, session_id, **kwargs):
        if 'MY_QUESTION' in message:  # the run's own preparation, up to the content it sends
            turn = TurnRunner(d.g.runner, TurnContext(
                message=message, source=source, session_key=d.route, session_id=session_id, history=history,
                persist_user_message=kwargs.get('persist_user_message'),
                inbound_message_id=kwargs.get('inbound_message_id')))
            turn._prepare_turn_message(history)
            sent.append(turn._native_image_run_message())
        return await model(message, context_prompt, history, source, session_id, **kwargs)
    monkeypatch.setattr(d.g.runner, '_run_agent', at_model)
    for n in range(14):
        _complete(_subscribe(d.source, d.route), f'CARD_{n:02d}\n' + 'evidence ' * 120)
        await _notify(d.g.runner)
    text, evt = _job(d.g.runner, d.source, d.route, d.sid, 'proc_last', 'JOB_LAST ' + 'work ' * 45)
    assert await d.g.runner._enqueue_process_completion_notification(text, evt) is True
    return budgets, sent


@pytest.mark.asyncio
@pytest.mark.parametrize('surface', ['gui', 'cli'])
async def test_a_follow_up_image_is_priced_as_the_native_request_sends_it(tmp_path, monkeypatch, board, surface):
    """The person attaches an image to the follow-up the busy burst joins: the results are fitted to what the
    message leaves as the run sends it (the image's path hint and parts, at the learned image cost), not as text."""
    from agent.model_metadata import estimate_messages_tokens_rough
    from tests.gateway.test_session_images_queue import _upload
    d = await _desktop(tmp_path, monkeypatch, 8192, surface, native_images=True)
    try:
        budgets, sent = await _native_burst(d, monkeypatch)
        shot = (await _upload(d.viewer, session_id=d.sid))['result']
        extra = {'api_text': 'API_ONLY MY_QUESTION explain the picture.'} if surface == 'cli' else {}
        prompt = await d.viewer.dispatch({'id': 'q', 'method': 'prompt.submit', 'params': {
            'session_id': d.sid, 'input_id': 'question', 'text': 'MY_QUESTION explain the picture.',
            'attachments': [{'path': shot['path'], 'mime': shot['mime']}], **extra}})
        assert 'result' in prompt, prompt
        rows = d.g.rows(d.a, d.sid)
        d.g.gate.set()
        await d.g.settled(d.a, d.sid, len(rows))
        [parts] = sent
        assert [part['type'] for part in parts] == ['text', 'image_url']
        assert parts[0]['text'].count('MY_QUESTION') == 1 and parts[0]['text'].count('[Image attached at: ') == 1
        assert parts[0]['text'].count('API_ONLY') == (surface == 'cli') and 'held:' in parts[0]['text']
        assert len(budgets) == 1 and estimate_messages_tokens_rough([{'role': 'user', 'content': parts}]) <= budgets[0]
    finally:
        d.g.gate.set()
        await d.g.stop()


def _synthetic_clip(tmp_path, medium):
    """``(file name, bytes)`` of a synthetic clip: 30 s of silent 16 kHz mono WAV, or a sub-second black MP4."""
    import io
    import subprocess
    import wave
    if medium == 'wav':
        buffer = io.BytesIO()
        with wave.open(buffer, 'wb') as clip:
            clip.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
            clip.writeframes(bytes(2 * 16000 * 30))
        return 'clip.wav', buffer.getvalue()
    path = tmp_path / 'clip.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', 'color=c=black:s=320x240:d=0.5:r=25',
                    '-pix_fmt', 'yuv420p', str(path)], check=True, stdin=subprocess.DEVNULL)
    return 'clip.mp4', path.read_bytes()


@pytest.mark.asyncio
@pytest.mark.parametrize('medium', ['wav', 'mp4', 'image_wav'])
@pytest.mark.parametrize('surface', ['gui', 'cli'])
async def test_a_follow_up_clip_is_priced_as_the_native_request_sends_it_and_prepared_once(tmp_path, monkeypatch,
                                                                                          board, surface, medium):
    """The person attaches an audio file or a video (with an image too, ``image_wav``) to the follow-up the busy burst
    joins. The results are fitted to what the message leaves as the run sends it: the clip's hint line, its audio at
    its duration and its sampled frames at the image cost. The clip is prepared once, for that price, and the run
    sends that preparation."""
    import base64
    import shutil
    from agent import media_input
    from agent.model_metadata import estimate_messages_tokens_rough
    from tests.gateway.test_session_images_queue import _upload
    if medium == 'mp4' and not shutil.which('ffmpeg'):
        pytest.skip('needs ffmpeg')
    name, payload = _synthetic_clip(tmp_path, 'mp4' if medium == 'mp4' else 'wav')
    d = await _desktop(tmp_path, monkeypatch, 8192, surface, native_media=True)
    prepared = []
    for kind in ('audio', 'video'):
        real = getattr(media_input, f'prepare_{kind}')

        def counted(*args, real=real, **kwargs):
            prepared.append(args[0])
            return real(*args, **kwargs)
        monkeypatch.setattr(media_input, f'prepare_{kind}', counted)
    try:
        budgets, sent = await _native_burst(d, monkeypatch)
        clip = (await d.viewer.dispatch({'id': 'clip', 'method': 'media.attach_bytes', 'params': {
            'session_id': d.sid, 'filename': name, 'data': base64.b64encode(payload).decode()}}))['result']
        attachments = [{'path': clip['path'], 'mime': clip['mime']}]
        if medium == 'image_wav':
            shot = (await _upload(d.viewer, session_id=d.sid))['result']
            attachments.insert(0, {'path': shot['path'], 'mime': shot['mime']})
        extra = {'api_text': 'API_ONLY MY_QUESTION explain the clip.'} if surface == 'cli' else {}
        prompt = await d.viewer.dispatch({'id': 'q', 'method': 'prompt.submit', 'params': {
            'session_id': d.sid, 'input_id': 'question', 'text': 'MY_QUESTION explain the clip.',
            'attachments': attachments, **extra}})
        assert 'result' in prompt, prompt
        rows = d.g.rows(d.a, d.sid)
        d.g.gate.set()
        await d.g.settled(d.a, d.sid, len(rows))
        [parts] = sent
        kinds = [part['type'] for part in parts]
        assert ('input_audio' in kinds) == (medium != 'mp4') and ('image_url' in kinds) == (medium != 'wav')
        head = parts[0]['text']
        assert head.count('MY_QUESTION') == 1 and head.count('API_ONLY') == (surface == 'cli')
        assert head.count('[Audio attached at: ' if medium != 'mp4' else '[Video attached at: ') == 1
        assert 'held:' in head and 'CARD_' in head
        # Fitted to the request as the run sends it; the clip was prepared once, for the price and the run alike.
        assert len(budgets) == 1 and estimate_messages_tokens_rough([{'role': 'user', 'content': parts}]) <= budgets[0]
        assert len(prepared) == 1
    finally:
        d.g.gate.set()
        await d.g.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize('order', ['kp', 'pk', 'pkp', 'kpd', 'dkp', 'p' + 'k' * 10 + 'p', 'p' + 'k' * 6 + 'p' + 'k' * 6 + 'p'])
async def test_closing_the_chat_notes_its_process_results_and_runs_its_kanban_results(tmp_path, monkeypatch, board,
                                                                                       order):
    from approval.gate import _unattended_clause
    from gateway.session_authorities import owner_scope
    from gateway.session_context import scoped_current_session_id
    from hermes_cli.plugin_session import turn_origin
    from tests.fixtures.storage_read import transcript_rows
    from tests.gateway.test_completion_admission import pending
    d = await _desktop(tmp_path, monkeypatch, 8192)
    origins, model = [], d.g.runner._run_agent

    async def at_model(*args, **kwargs):
        origins.append((turn_origin(), _unattended_clause()))
        return await model(*args, **kwargs)
    monkeypatch.setattr(d.g.runner, '_run_agent', at_model)
    try:
        runner = d.g.runner
        for n, letter in enumerate(order):
            if letter == 'k':
                _complete(_subscribe(d.source, d.route), 'VERDICT: REVISE\n' + 'details ' * 3200 + 'END_OF_REVIEW')
                await _notify(runner)
            elif letter == 'p':
                text, evt = _job(runner, d.source, d.route, d.sid, f'proc_closed{n}', f'PROCESS_RESULT{n}')
                assert await runner._enqueue_process_completion_notification(text, evt) is True
            else:
                with owner_scope(d.a):
                    assert await runner._deliver_async_delegation_group([dict(pending(d.route, 'DELEGATION_RESULT'),
                                                                              parent_session_id=d.sid)]) is True
        count = len(d.g.rows(d.a, d.sid))
        if len(order) > 5:  # a long system prompt leaves room for only part of the card index
            d.a.persistence.sessions.update_system_prompt(d.sid, 'z' * 9600)
        closed = await d.viewer.dispatch({'id': 'close', 'method': 'session.detach', 'params': {
            'session_id': d.sid, 'subscription_id': d.subscription, 'end_reason': 'new_session'}})
        assert 'result' in closed, closed
        d.g.gate.set()
        await d.g.settled(d.a, d.sid, count)
        [turn] = [t.text for t in d.g.turns[1:]]
        notes = [m['content'] for m in transcript_rows(d.a.persistence, d.sid) if m.get('role') == 'user']
        # The card runs; every process and delegation result is the one note, never part of the card's turn.
        assert 'PROCESS_RESULT' not in turn and 'DELEGATION_RESULT' not in turn and 'Kanban task' in turn
        assert [('END_OF_REVIEW' in m or 'details details' in m, 'PROCESS_RESULT' in m, 'DELEGATION_RESULT' in m)
                for m in notes] == [(False, 'p' in order, 'd' in order)]
        # The card-only turn names the Kanban wake as its producer, whichever result headed the batch.
        assert origins == [('kanban_wake', 'this turn was started by a Kanban notification, not by a user '
                                               'present to approve it')]
        if 'END_OF_REVIEW' in turn:
            return
        # Held: the handles the turn lists and the index reads it names return exactly the cards it holds, each
        # under its durable index, never a noted process result or one already listed.
        listed, paged = _handles(turn)
        cards = [n for n, letter in enumerate(order.replace('d', '')) if letter == 'k']
        with owner_scope(d.a), scoped_current_session_id(d.sid):
            rest = _paged(paged)
            answers = [_read(handle, limit=4000)['output'] for handle in listed + [line.split()[0] for line in rest]]
        assert all('Kanban task' in line for line in rest)
        assert sorted(_index(listed + [line.split()[0] for line in rest])) == cards
        assert all('END_OF_REVIEW' in a and 'PROCESS_RESULT' not in a for a in answers)
        if len(order) > 5:
            assert paged and len(rest) == int(re.search(r'(\d+) more held results', turn)[1])
    finally:
        d.g.gate.set()
        await d.g.stop()


@pytest.mark.asyncio
async def test_a_held_process_result_survives_eviction_and_a_restart_and_stays_in_its_profile(tmp_path, monkeypatch,
                                                                                              board):
    from gateway.session_authorities import owner_scope
    from gateway.session_context import scoped_current_session_id
    from terminal_backends.process_registry import ProcessSession
    from terminal_backends.process_registry_results import (
        MAX_RETAINED_RESULTS, load_completed_results, save_completed_result)
    d = await _desktop(tmp_path, monkeypatch, 8192)
    g = d.g

    def session(name, output):
        return ProcessSession(id=name, command='make test', session_key=d.route, parent_session_id=d.sid,
                              started_at=2.0, exit_code=0, output_buffer=output, exited=True)
    try:
        outputs = {f'proc_hold{n}': f'PROCESS_{n} ' + 'payload ' * 215 for n in range(10)}
        for name, output in outputs.items():
            text, evt = _job(g.runner, d.source, d.route, d.sid, name, output)
            assert await g.runner._enqueue_process_completion_notification(text, evt) is True
        g.gate.set()
        await g.settled(d.a, d.sid, 2)
        row = g.rows(d.a, d.sid)[-1]
        turn = g.turns[-1].text
        listed, paged = _handles(turn)
        with owner_scope(d.a), scoped_current_session_id(d.sid):
            held = listed + [line.split()[0] for line in _paged(paged)]
        assert held, turn
        # A process result the turn holds, whose own receipt the registry's retention then drops.
        index = _index(held)[0]
        name = re.search(r'\[(\w+)\]$', _members(row)[index]['label'])[1]
        assert name in outputs and _bodies(row)[index] not in turn
        with owner_scope(d.a), scoped_current_session_id(d.sid):
            save_completed_result(session(name, outputs[name]))
            assert name in load_completed_results()
            for n in range(MAX_RETAINED_RESULTS + 1):
                save_completed_result(session(f'proc_later{n:02d}', 'done'))
            assert name not in load_completed_results()

        def read(authority):
            with owner_scope(authority), scoped_current_session_id(d.sid):
                return _read(held[0], limit=3000)
        assert read(d.a)['output'] == _bodies(row)[index]
        await g.stop()
        await g.start()
        assert read(g.secondary)['output'] == _bodies(row)[index]
        assert read(g.primary)['status'] == 'not_found'  # the other profile's store has no such batch
    finally:
        g.gate.set()
        await g.stop()

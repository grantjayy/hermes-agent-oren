# FORK-FILE joined-background-turn
"""A turn that a background result started keeps its text back, as it may end in silence. Once a person writes into it,
each message the model writes beside a tool call shows at once, live and in history. The closing reply still waits for the
verdict and nothing streams, so no silence marker is ever drawn. A turn that nobody joined, and one that only a background
result joined, stay quiet."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from agent.history_commentary import project_history_commentary
from agent.reply_delivery import lift_silence_hold
from agent.turn_empty_response import take_housekeeping_reply_line
from gateway.config import GatewayConfig, StreamingConfig
from gateway.reply_delivery import settle_local_reply
from gateway.run import GatewayRunner
from gateway.session_authority import initialize_session_authority
from gateway.session_busy_controls import correct
from gateway.session_contract import SessionActor
from gateway.session_local import create_local_session
from gateway.session_local_recovery import local_history, prepare_history
from hermes_cli import plugins
from hermes_cli.web_routers.sessions import get_session_messages
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope
from tests.agent.test_hold_stream_agent import COMMENTARY, _text_after_tool_call
from tests.agent.test_run_agent_codex_responses import (
    _codex_commentary_message_response, _codex_message_response, _codex_tool_call_response,
)
from tests.agent.test_silence_reply_ownership import _agent
from tests.fakes.fake_llm_provider import MODEL_ID, FakeLLMServer, Text, ToolCall, write_hermes_home
from tests.fixtures.storage_read import conversation
from tests.gateway.test_plugin_local_silence import CAPABILITIES, PLUGIN, SILENT, WAKE
from tests.waiting import async_wait_until

BEFORE = 'Checking the finished job.'
ANSWER = 'Fair point, rewriting those lines.'
DONE = 'The new lines are in.'
CLOSED = f'{DONE}\n\n{SILENT}'
OPENED = f'{SILENT}\n{DONE}'
PERSON = 'Those lines are lazy.'


def _watch(agent):
    """Every piece of reply text the agent hands a viewer, streamed or as an interim message."""
    shown = []
    agent.stream_delta_callback = lambda text: shown.append(text or '')
    agent.interim_assistant_callback = lambda text, *, already_streamed=False: shown.append('' if already_streamed else text)
    return shown


def _words(shown):
    return ' '.join(''.join(shown).split())


def _replies(store):
    """Each stored assistant row's text and display kind, in order."""
    return [(row['content'] or '', row.get('display_kind')) for row in conversation(store, 'owned') if row['role'] == 'assistant']


def _run(agent, text='wake', **kwargs):
    return agent.run_conversation(text, hold_silence_reply=True, persist_user_display_kind='process_complete', **kwargs)


def _drawn(row):
    """The text pieces a client draws for an assistant row, as Desktop picks them: the thinking also of a hidden row, and
    for a row without text the words in the provider's own item."""
    if row['role'] != 'assistant':
        return []
    thinking = row['display_reasoning'] if 'display_reasoning' in row else row.get('reasoning')
    if row.get('display_kind') == 'hidden':
        return [thinking] if thinking else []
    items = row.get('codex_message_items') or []
    spoken = ''.join(part['text'] for item in (json.loads(items) if isinstance(items, str) else items)
                     if item.get('phase') not in ('commentary', 'analysis') for part in item['content'])
    reply = row['display_content'] if 'display_content' in row else row.get('content') or spoken
    return [text for text in (thinking, *(row.get('display_commentary') or ()), reply) if text]


def _pages():
    """What the full history page and the messages-only page draw."""
    pages = [asyncio.run(get_session_messages('owned', limit=None, offset=0, order='latest', include_compacted=True,
                                              inline_images=True, conversation_only=only)) for only in (False, True)]
    return [[text for row in page['messages'] for text in _drawn(row)] for page in pages]


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    return tmp_path


@pytest.mark.parametrize('final', [DONE, SILENT, CLOSED, f'**{SILENT}**', f'\u200b{SILENT}'])
@pytest.mark.parametrize('verb', ['steer', 'redirect'])
def test_a_turn_a_person_joined_shows_what_it_writes_next(verb, final, home):
    steps, midway = [], {}

    def respond(_request):
        steps.append(1)
        # A steer waits for the running tool batch; a redirect cancels the model request it lands in.
        if len(steps) == 1:
            if verb == 'steer':
                assert agent.steer(PERSON)
            return ToolCall('todo_list', {}, text=BEFORE)
        if len(steps) == 2 and verb == 'redirect':
            assert agent.redirect(PERSON)
            return Text('A reply the redirect cancelled.', delay_per_chunk=0.2)
        if not midway.get('answered'):
            midway['answered'] = True
            return ToolCall('todo_list', {}, text=ANSWER)
        midway.update(shown=_words(shown), rows=_replies(store))
        return Text(final, chunk_chars=1)

    with FakeLLMServer(respond) as server:
        write_hermes_home(home, server.base_url)
        with open_persistence(profile_scope(home=home)) as store:
            agent = _agent(server, store)
            shown = _watch(agent)
            result = _run(agent)
            assert midway['shown'] == ANSWER
            assert midway['rows'][0] == (BEFORE, 'hidden') and midway['rows'][-1] == (ANSWER, None)
            assert _words(shown) == ANSWER  # the closing reply goes out with the verdict, not before it
            settle_local_reply(store, result, final != DONE)
            # What came before the person's message stays with the verdict, and so does the marker itself.
            rest = None if final == DONE else 'hidden'
            rows = _replies(store)
            assert (rows[0], rows[-2], rows[-1]) == ((BEFORE, rest), (ANSWER, None), (final, rest))
            assert all('pending_silence_turn' not in (row.get('display_metadata') or {}) for row in conversation(store, 'owned'))


@pytest.mark.parametrize('result_joins', [False, True])
def test_a_turn_no_person_joined_stays_quiet(result_joins, home):
    """Also when another background result joins it at a tool boundary (``completion_steering``)."""
    joined = []

    def intake(_agent, messages):
        if result_joins and not joined:
            joined.append(1)
            messages.append({'role': 'user', 'content': 'another job finished', 'display_kind': 'internal_notification'})

    script = [ToolCall('todo_list', {}, text=BEFORE), ToolCall('todo_list', {}, text=ANSWER), Text(SILENT, chunk_chars=1)]
    with FakeLLMServer(script) as server:
        write_hermes_home(home, server.base_url)
        with open_persistence(profile_scope(home=home)) as store:
            agent = _agent(server, store)
            agent._background_result_intake = intake
            shown = _watch(agent)
            result = _run(agent)
            assert bool(joined) is result_joins
            settle_local_reply(store, result, True)
            assert not ''.join(shown), shown
            assert _replies(store) == [(BEFORE, 'hidden'), (ANSWER, 'hidden'), (SILENT, 'hidden')]


@pytest.mark.parametrize('beside', [f'**{SILENT}**', f'{ANSWER}\n\n{SILENT}', f'{SILENT}\n{ANSWER}'])
def test_a_marker_beside_a_tool_call_waits_for_the_verdict(beside, home):
    steps = []

    def respond(_request):
        steps.append(1)
        if len(steps) == 1:
            assert agent.steer(PERSON)
            return ToolCall('todo_list', {})
        return ToolCall('todo_list', {}, text=beside) if len(steps) == 2 else Text(DONE)

    with FakeLLMServer(respond) as server:
        write_hermes_home(home, server.base_url)
        with open_persistence(profile_scope(home=home)) as store:
            agent = _agent(server, store)
            shown = _watch(agent)
            _run(agent)
            assert not ''.join(shown), shown
            assert _replies(store)[1:] == [(beside, 'hidden'), (DONE, 'hidden')]


@pytest.mark.parametrize('late', [ANSWER, SILENT])
def test_text_that_arrives_after_the_tool_call_shows_only_once_complete(late, home):
    """The agent hands such text to the display past the ordinary stream."""
    response = _text_after_tool_call()[0]
    assert COMMENTARY in response.body
    response.body = response.body.replace(COMMENTARY, late)
    steps = []

    def respond(_request):
        steps.append(1)
        if len(steps) == 1:
            assert agent.steer(PERSON)
            return ToolCall('todo_list', {})
        return response if len(steps) == 2 else Text(SILENT, chunk_chars=1)

    with FakeLLMServer(respond) as server:
        write_hermes_home(home, server.base_url)
        with open_persistence(profile_scope(home=home)) as store:
            agent = _agent(server, store)
            shown = _watch(agent)
            _run(agent)
            assert _words(shown) == (ANSWER if late == ANSWER else '')


@pytest.mark.parametrize('words', [ANSWER, SILENT])
def test_codex_progress_counts_as_words(words, home):
    """A Codex row keeps its progress in ``codex_message_items`` beside a blank ``content``."""
    items = [{'type': 'message', 'phase': 'commentary', 'content': [{'type': 'output_text', 'text': words}]}]
    row = {'role': 'assistant', 'content': '', 'codex_message_items': items, 'tool_calls': [
        {'id': 'call', 'type': 'function', 'function': {'name': 'todo_list', 'arguments': '{}'}}]}
    with FakeLLMServer([]) as server:
        write_hermes_home(home, server.base_url)
        with open_persistence(profile_scope(home=home)) as store:
            store.sessions.create(NewSession(session_id='owned', source='cli'))
            agent = _agent(server, store)
            shown = _watch(agent)
            agent._hold_silence_reply, agent._current_turn_id = True, 'fixture-turn'
            lift_silence_hold(agent)
            agent._fire_streamed_codex_commentary(words)
            agent._flush_messages_to_session_db([{'role': 'user', 'content': 'wake'}, row])
            assert _words(shown) == (ANSWER if words == ANSWER else '')
            assert _replies(store) == [('', None if words == ANSWER else 'hidden')]


@pytest.mark.parametrize('interim', ['true', 'false'])
@pytest.mark.parametrize('final', [DONE, SILENT])
@pytest.mark.parametrize('words', [ANSWER, SILENT, CLOSED, OPENED])
@pytest.mark.parametrize('phase', ['commentary', 'final_answer'])
def test_a_reopened_codex_turn_shows_its_progress_and_no_marker(phase, words, final, interim, home, monkeypatch):
    steps, midway = [], []

    def respond(_kwargs):
        steps.append(1)
        call = _codex_tool_call_response()
        call.output[0].name, call.output[0].call_id = 'todo_list', f'call_{len(steps)}'
        if len(steps) == 1:
            assert agent.steer(PERSON)
            return call
        if len(steps) == 2:
            progress = _codex_commentary_message_response(words)
            progress.output[0].role, progress.output[0].phase = 'assistant', phase
            progress.output += call.output
            return progress
        midway.extend(_pages())
        return _codex_message_response(final)

    with FakeLLMServer([]) as server:
        write_hermes_home(home, server.base_url, extra_config=f'display: {{interim_assistant_messages: {interim}}}\n')
        with open_persistence(profile_scope(home=home)) as store:
            agent = _agent(server, store)
            agent.api_mode, agent.model = 'codex_responses', 'gpt-5-codex'
            shown = []
            agent.stream_delta_callback = lambda text: shown.append(text or '')
            monkeypatch.setattr(agent, '_interruptible_api_call', respond)
            result = _run(agent)
            assert len(steps) == 3
            assert not result['last_reasoning']  # goes out with the closing reply, and the phone app draws it
            progress = [ANSWER] if words == ANSWER else []
            assert midway == [progress, progress] and _words(shown) == ''.join(progress)
            settle_local_reply(store, result, final == SILENT)
            for page in _pages():
                assert SILENT not in ''.join(page), page
                assert page.count(ANSWER) == len(progress)
                assert final != DONE or DONE in page


@pytest.mark.parametrize('metadata, text, drawn', [
    ({}, CLOSED, DONE),  # every reply loses a closing marker line, as when it was delivered
    ({}, SILENT, SILENT),  # a person may have asked for just this word
    ({}, f'The word {SILENT} means nothing to report.', f'The word {SILENT} means nothing to report.'),
    ({'settled_silence_turn': 'turn'}, f'**{SILENT}**', ''),
    ({'settled_silence_turn': 'turn'}, OPENED, DONE),
    ({'shown_in_joined_turn': True}, f'{ANSWER}\n\n**{SILENT}**\n\n{DONE}', f'{ANSWER}\n\n\n{DONE}'),
    ({}, OPENED, OPENED),  # outside an automation turn only a closing line is a marker
])
def test_history_draws_a_stored_marker_as_live_delivery_did(metadata, text, drawn):
    row = {'role': 'assistant', 'content': text, 'display_metadata': metadata}
    resumed = {'role': 'assistant', 'text': text, 'display_metadata': metadata}
    full, short = project_history_commentary([row, resumed])
    assert (full.get('display_content', full['content']), short['text']) == (drawn, drawn)
    assert full['content'] == row['content'] == text  # the model reads the stored text


def test_a_hidden_row_keeps_its_words_out_of_the_thinking():
    items = [{'type': 'message', 'role': 'assistant', 'phase': 'commentary', 'content': [{'type': 'output_text', 'text': text}]}
             for text in (BEFORE, SILENT)]
    row = {'role': 'assistant', 'content': '', 'display_kind': 'hidden', 'codex_message_items': items,
           'reasoning': f'A private thought.\n\n{BEFORE}\n\n{SILENT}'}
    shown, = project_history_commentary([row])
    assert _drawn(shown) == ['A private thought.']
    assert shown['reasoning'] == row['reasoning'] and 'display_commentary' not in shown


def test_words_with_a_masked_secret_stay_out_of_the_thinking_too():
    """Hermes masks a secret in the stored reasoning, not in the provider's own item."""
    from agent.reasoning_summaries import redact_reasoning_fields
    from agent.turn_finalizer import _last_turn_reasoning
    words = f'The token is sk-{"a1b2c3d4" * 5}.\n{SILENT}'
    row = {'role': 'assistant', 'content': '', 'reasoning': words, 'codex_message_items': [
        {'type': 'message', 'role': 'assistant', 'phase': 'commentary', 'content': [{'type': 'output_text', 'text': words}]}]}
    redact_reasoning_fields(row)
    assert row['reasoning'] != words and SILENT in row['reasoning']
    assert _last_turn_reasoning([row]) is None
    assert _drawn(project_history_commentary([{**row, 'display_kind': 'hidden'}])[0]) == []


@pytest.mark.parametrize('text, drawn', [
    (ANSWER, ANSWER), (f'{ANSWER}\n\n{SILENT}', ANSWER), (f'{SILENT}\n{ANSWER}', ANSWER), (f'**{SILENT}**', ''),
])
@pytest.mark.parametrize('phase', [None, 'commentary'])
@pytest.mark.parametrize('joined', [False, True])
def test_the_text_beside_a_question_shows_without_a_marker(joined, phase, text, drawn, home):
    """With interim messages off, text beside a ``clarify`` call goes out before the question, also in a held turn."""
    message = {'role': 'assistant', 'content': '' if phase else text, 'tool_calls': [
        {'id': 'call', 'type': 'function', 'function': {'name': 'clarify', 'arguments': '{}'}}]}
    if phase:
        message['codex_message_items'] = [{'type': 'message', 'role': 'assistant', 'phase': phase,
                                           'content': [{'type': 'output_text', 'text': text}]}]
    with FakeLLMServer([]) as server:
        write_hermes_home(home, server.base_url)
        with open_persistence(profile_scope(home=home)) as store:
            agent = _agent(server, store)
            shown = _watch(agent)
            agent.clarify_context_callback, agent.interim_assistant_callback = agent.interim_assistant_callback, None
            agent._hold_silence_reply, agent._current_turn_id = True, 'fixture-turn'
            if joined:
                lift_silence_hold(agent)
            agent._emit_interim_assistant_message(message)
            assert _words(shown) == drawn


@pytest.mark.parametrize('joined', [False, True])
def test_a_reply_that_reuses_a_shown_message_says_so(joined, home):
    """A turn can end on the line written beside its last housekeeping tool. A viewer that already has the line must
    not draw it twice, and one that never got it must."""
    with FakeLLMServer([]) as server:
        write_hermes_home(home, server.base_url)
        with open_persistence(profile_scope(home=home)) as store:
            agent = _agent(server, store)
            shown = _watch(agent)
            agent._hold_silence_reply, agent._current_turn_id = True, 'fixture-turn'
            agent._response_was_previewed = False
            if joined:
                lift_silence_hold(agent)
            agent._emit_interim_assistant_message({'role': 'assistant', 'content': ANSWER, 'tool_calls': [{'id': 'call'}]})
            agent._last_content_with_tools, agent._last_content_tools_all_housekeeping = ANSWER, True
            assert take_housekeeping_reply_line(agent) == ANSWER
            assert _words(shown) == (ANSWER if joined else '')
            assert agent._response_was_previewed is joined


def test_joining_one_turn_does_not_open_the_next(home):
    steps = []

    def respond(_request):
        steps.append(1)
        if len(steps) == 1:
            assert agent.steer(PERSON)
            return ToolCall('todo_list', {})
        return Text(DONE if len(steps) == 2 else 'The second job passed.', chunk_chars=3)

    with FakeLLMServer(respond) as server:
        write_hermes_home(home, server.base_url)
        with open_persistence(profile_scope(home=home)) as store:
            agent = _agent(server, store)
            shown = _watch(agent)
            first = _run(agent)
            settle_local_reply(store, first, False)
            assert _replies(store) == [('', None), (DONE, None)]
            assert not ''.join(shown), shown
            _run(agent, 'wake again', conversation_history=first['messages'])
            assert not ''.join(shown), shown
            assert _replies(store)[-1] == ('The second job passed.', 'hidden')


@pytest.mark.asyncio
@pytest.mark.parametrize('interim', ['true', 'false'])
@pytest.mark.parametrize('final', [DONE, SILENT, CLOSED, OPENED, f'{SILENT}\n{SILENT}', f'**{SILENT}**', f'\u200b{SILENT}'])
@pytest.mark.parametrize('verb', ['alone', 'steer', 'redirect'])
async def test_open_and_new_windows_show_the_turn_once_a_person_joined_it(verb, final, interim, tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr('gateway.run._hermes_home', tmp_path)
    monkeypatch.setenv('OPENAI_API_KEY', 'sk-fake-e2e')
    plugins._reset_plugin_managers_for_tests()
    loop = asyncio.get_running_loop()
    frames, midway, steps = [], {}, []

    def on_loop(coroutine):
        return asyncio.run_coroutine_threadsafe(coroutine, loop).result(timeout=10)

    def live_text():
        # An interim marked as streamed repeats the text of the deltas before it, for the viewer to seal them.
        return ''.join(f['payload'].get('text') or '' for f in frames
                       if f['type'] in ('message.delta', 'message.interim') and not f['payload'].get('already_streamed'))

    async def stored_replies():
        rows = local_history(authority, ref, await prepare_history(authority, ref))
        return [row['content'] for row in rows
                if row['role'] == 'assistant' and row['content'] and row.get('display_kind') != 'hidden']

    def person_writes():
        params = {'session_id': ref.session_id, 'text': 'Those lines are lazy.',
                  'execution_generation': authority.executing[ref.session_id]}
        person = SimpleNamespace(authority=authority, actor=actor)
        return on_loop(correct(person, ref, params, verb=verb))['status']

    def respond(_request):
        steps.append(1)
        # A steer waits for the running tool batch; a redirect cancels the model request it lands in.
        if len(steps) == 1:
            assert verb != 'steer' or person_writes() == 'queued'
            return ToolCall('todo_list', {}, text=BEFORE)
        if len(steps) == 2 and verb == 'redirect':
            midway['redirect'] = person_writes()
            return Text('A reply the redirect cancelled.', delay_per_chunk=0.2)
        if not midway.get('answered'):
            midway['answered'] = True
            return ToolCall('todo_list', {}, text=ANSWER)
        midway.update(live=live_text(), stored=on_loop(stored_replies()),
                      ended=any(f['type'] == 'message.complete' for f in frames))
        return Text(final, chunk_chars=1)

    with FakeLLMServer(respond) as model:
        write_hermes_home(tmp_path, model.base_url, extra_config=(
            f'display: {{interim_assistant_messages: {interim}}}\n'
            'platform_toolsets: {tui: [todo]}\ntools: {tool_search: {enabled: "off"}}\n'
            f'plugins: {{entries: {{{PLUGIN}: {{allow_gateway_injection: true}}}}}}\n'))
        runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / 'sessions', streaming=StreamingConfig()))
        runner._running = True
        runner._gateway_loop = loop
        authority = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id='fixture')
        try:
            actor = SessionActor('fixture', authority.profile_id, CAPABILITIES | {'session:control'}, 'fixture')
            ref = create_local_session(authority, actor, {
                'request_id': 'create', 'source': 'tui', 'cwd': str(tmp_path), 'model': MODEL_ID, 'toolsets': ['todo'],
            })
            live = authority.sessions[ref.session_id]
            live.event_stream.observers.add(lambda frame: frames.append(frame['params']))
            runner._install_plugin_message_injector()
            plugins.discover_plugins()
            ctx = plugins.PluginContext(plugins.PluginManifest(name=PLUGIN, key=PLUGIN, source='user'),
                                        plugins.get_plugin_manager())
            assert ctx.inject_message(WAKE, session_key=live.route)
            await async_wait_until(lambda: any(f['type'] == 'message.complete' for f in frames), timeout=30)
            await asyncio.wait_for(asyncio.shield(live.task), timeout=10)

            assert midway['ended'] is False
            joined = verb != 'alone'
            assert (BEFORE in midway['live'], ANSWER in midway['live']) == (False, joined), midway
            assert midway['stored'] == ([ANSWER] if joined else []), midway

            complete = next(f['payload'] for f in frames if f['type'] == 'message.complete')
            reply = DONE if DONE in final else ''  # a marker line around the words is dropped
            assert complete['text'] == reply
            assert SILENT not in live_text() and live_text().count(ANSWER) == joined, live_text()
            shown = [ANSWER] if joined else []
            assert await stored_replies() == ([BEFORE, ANSWER, final] if reply else shown)
        finally:
            runner._clear_plugin_message_injector()
            runner.session_store.close_all_db_handles()
            plugins._reset_plugin_managers_for_tests()
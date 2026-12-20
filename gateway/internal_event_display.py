# FORK-FILE quiet-client-events
"""``display.hide_internal_events``: internal events leave client views, never execution.

An internal event is input a Hermes producer that ``MessageEvent.turn_origin`` names wrote for the
agent: a background process's notice, an async delegation's result or a Kanban card's wake
(``session_automation._identity_origin``), or a watcher wake or recovery identified by the plugin. Cron results, goal continuations, /loop ticks, the session
heartbeat and plugin cards are ordinary automation and stay. Proof is read from the stored row, never
from its text: a machinery kind the gateway stamps only on its own internal input, with the producer
named by the admission identity the row was written under (``platform_message_id``), the identities
of the completion note it is, or a producer async-result kind (``PRODUCER_NOTICE_DISPLAY_KINDS``). A
compaction copy that lost those fields is proven by a stored copy of the same ``message_uid``
(``MessageRepository.read_message_copies``). The model's deliberate silence answering such a row goes
with it, as the live turn already delivers nothing for it. The context summary the LCM plugin stores as a
user row has no provenance, so it is proven by its leading LCM header (``_lcm_summary``).

A projection marks those rows ``display_kind: "hidden"`` with an empty ``display_content``, the kind every
client already skips and the gateway's history projection drops; nothing of the row is left for a client
fallback to restore, and a compaction carrier the row became stays hidden through its unwrap
(``agent.compaction_display``). A page that starts at such a silence reads the prompt it answers
(``MessageRepository.read_answered_prompt``), so the page edge decides nothing. Content, order and row ids
are untouched, so undo, retry and the model's history read what they read before; the stored rows and the
admission queue never change. Session previews skip them in the store
(``persistence.sqlite.conversation._store.shown_previews``).

Live, the event's turn still runs and streams to every viewer: its ``message.start`` card says ``hidden``,
so the classic CLI adopts the turn by admission id and runs its approvals, tools and reply as before,
painting no header for the event. A viewer's pending list is not projected: it is the queue's control
state, every admission in order with its identity, generation and text. A client decides from it whether
Stop holds the queue, which rows Resume and Delete address and which started turn a replay gap's
re-attach answers the approvals of, so leaving an event out would change execution, not display.

A malformed value fails a client's transcript read loudly. The ``message.start`` frame is published inside
the claim, and session listings (their search included) also serve recovery and routing, so there it shows
every event, as the default does, and is logged: a typo in a display option never stops a turn.
"""

import json
import logging
import re
from functools import partial

from gateway.response_filters import (
    MACHINERY_DISPLAY_KINDS, PRODUCER_NOTICE_DISPLAY_KINDS, is_intentional_silence_response,
)
from gateway.session_automation import _identity_origin, admission_display
from gateway.session_local_recovery import stored_transcript_target
from gateway.session_persistence import authority_persistence
from hermes_cli.config import InvalidUserConfigError
from hermes_cli.config_store import ConfigLayer, ConfigStore

HIDDEN = 'hidden'
logger = logging.getLogger(__name__)
# The headers the LCM context engine starts its stored context summary with: a summary node
# (``[Depth-3 Summary (d3, node 5884)]``) or the objective it preserves from compacted history.
_LCM_SUMMARY_HEAD = re.compile(
    r'\[(?:Recent|Session Arc|Durable|Depth-\d+) Summary \(d\d+, node \d+\)\]\n'
    r'|\[Current user objective preserved from compacted history\]\n')


def hides_internal_events(home) -> bool:
    """The opt-in of the profile at *home*. A value other than a boolean is an ``InvalidUserConfigError``."""
    display = ConfigStore.for_home(home).read(ConfigLayer.MERGED, readonly=True).get('display') or {}
    value = display.get('hide_internal_events', False)
    if type(value) is not bool:
        raise InvalidUserConfigError(f'display.hide_internal_events must be true or false, not {value!r}')
    return value


def lenient_hides(home) -> bool:
    """``hides_internal_events`` for the frames execution publishes and the listings it reads: a malformed
    value is logged and shows."""
    try:
        return hides_internal_events(home)
    except InvalidUserConfigError as exc:
        logger.warning('%s; internal events stay shown in queue and stream frames and session previews', exc)
        return False


def _watcher_identity(identity) -> bool:
    """Recognize the plugin's stable request id for display only, not for turn scheduling."""
    if not isinstance(identity, str) or 'hermes-watchers' not in identity:
        return False
    try:
        parts = json.loads(identity)
    except ValueError:
        return False
    return (isinstance(parts, list) and len(parts) == 4 and parts[:2] == ['plugin', 'hermes-watchers']
            and isinstance(parts[2], str) and bool(parts[2]) and isinstance(parts[3], str)
            and re.fullmatch(r'w_[0-9a-f]{12}:(wake|recovery)', parts[3]) is not None)


def _internal_identity(identity) -> bool:
    """*identity* is an internal producer's admission identity. A stored row keeps only the identity,
    not the ``tick`` marker a liveness tick's admission carries; no other producer's identity is a
    three-part ``heartbeat`` (the session heartbeat's has four parts), so the row needs none."""
    return (_watcher_identity(identity) or (isinstance(identity, str)
            and _identity_origin({'identity': identity, 'tick': None}) is not None))


def proves_internal(row) -> bool:
    """The gateway types a row machinery only for its own internal input (``display_kind_for_event``), so a
    typed or pasted message never passes, whatever id it carries; the kind or the identity then names
    the producer."""
    kind = row.get('display_kind')
    if row.get('role') != 'user' or kind not in MACHINERY_DISPLAY_KINDS:
        return False
    note = (row.get('display_metadata') or {}).get('completion_note')
    return (kind in PRODUCER_NOTICE_DISPLAY_KINDS
            or _internal_identity(row.get('platform_message_id') or row.get('message_id'))
            or (isinstance(note, list) and any(_internal_identity(identity) for identity in note)))


def _lcm_summary(row) -> bool:
    """*row* is the context summary the LCM plugin stores for the model. It carries no provenance (no
    display kind or admission identity), so its leading header is the proof."""
    content = row.get('content')
    return (row.get('role') == 'user' and row.get('display_kind') is None
            and isinstance(content, str) and _LCM_SUMMARY_HEAD.match(content) is not None)


def _copy_proven_uids(rows, copies) -> frozenset:
    """The uids of the user rows of *rows* that prove nothing themselves but a stored copy does."""
    unproven = sorted({row['message_uid'] for row in rows if row.get('role') == 'user' and row.get('message_uid')
                       and row.get('display_kind') != HIDDEN and not proves_internal(row)})
    if not unproven:
        return frozenset()
    return frozenset(copy.message_uid for copy in copies(unproven) if proves_internal(copy.as_wire_row()))


def _silence(row) -> bool:
    """*row* is the model's deliberate silence (``is_intentional_silence_response``), not a tool call."""
    return (row.get('role') == 'assistant' and not row.get('tool_calls')
            and is_intentional_silence_response(row.get('content')))


def _hide(rows, proven_uids) -> list:
    """*rows* with each internal event and the silence answering it marked hidden."""
    shown, answering = [], False
    for row in rows:
        if row.get('role') == 'user' and row.get('display_kind') != HIDDEN:
            answering = hide = (proves_internal(row) or row.get('message_uid') in proven_uids
                                or _lcm_summary(row))
        else:
            hide = answering and _silence(row)
        shown.append({**row, 'display_kind': HIDDEN, 'display_content': ''} if hide else row)
    return shown


def _silence_leads(rows) -> bool:
    """A silence on *rows* comes before any prompt: the prompt it answers is on an earlier page."""
    for row in rows:
        if row.get('role') == 'user' and row.get('display_kind') != HIDDEN:
            return False
        if _silence(row):
            return True
    return False


def project_internal_events(rows, *, home, copies, answered=None, hides=hides_internal_events):
    """Stored transcript *rows* (display order) as the profile at *home* shows them: unchanged unless it
    opted in. *copies* (``read_message_copies`` bound to the rows' session) is read only then; so is
    *answered*, a page's reader of the prompt its first row answers (``read_answered_prompt``, as a row
    dict, or None), and only when a silence leads the page. *hides* reads the option: ``lenient_hides``
    where the read also restores the model's history."""
    if not hides(home):
        return rows
    prompt = answered() if answered is not None and _silence_leads(rows) else None
    probed = rows if prompt is None else [prompt, *rows]
    return _hide(probed, _copy_proven_uids(probed, copies))[len(probed) - len(rows):]


async def project_resume_history(authority, ref, rows):
    """``project_internal_events`` of a resume's display rows, the copies read on the store's pool."""
    if not hides_internal_events(authority.profile_id):
        return rows
    store = authority_persistence(authority)
    live = authority.sessions[ref.session_id]

    def read():
        target = stored_transcript_target(authority, ref, live)
        return _hide(rows, _copy_proven_uids(rows, partial(store.messages.read_message_copies, target)))
    return await store.aio.call(read)


def _internal_admission(payload) -> bool:
    descriptor = payload.get('local_automation_v1') or (payload.get('native_text_v1') or {}).get('automation') or {}
    return _identity_origin(descriptor) is not None or _watcher_identity(descriptor.get('identity'))


def start_display(home, payload):
    """The claim's ``message.start`` card (``admission_display``). An internal event the profile hides keeps
    its card, kind ``hidden``: a viewer that did not submit the turn (the classic CLI) still adopts and runs
    it by that card, and paints no header for it."""
    card = admission_display(payload)
    if card and _internal_admission(payload) and lenient_hides(home):
        return {**card, 'display_kind': HIDDEN}
    return card

"""Pinned memory: what one session must not forget, sent whole after every compaction.

The agent keeps a small set of entries for its own session, on its own judgement or
because the person said so, and removes an entry once it stops applying. A compaction
drops the session start, so the whole set is sent again:

- on the first prompt after a compaction or window rebuild (:func:`compaction_block`);
- inside a running turn, right after the backend compacted it (:func:`midturn_text`,
  steered by the dashboard turn loop).

Nothing is cut. Past :data:`SOFT_CHARS` of entry text the block and the ``add`` answer
carry one line with the size, asking the agent to remove the entries that stopped
applying. An
``add`` that would pass :data:`HARD_CHARS` is refused with a plain reason, so the set
never grows without the agent being told.

**State lives in the session's own transcript.** Every change appends one ``card`` row
(:data:`STATE_ROLE`, drawn by the dashboard as the change) whose ``meta.kind`` is
:data:`REMINDERS_KIND` and whose ``meta.state`` holds the whole set; a ``notice`` row
with the same meta reads the same. The current state is the newest such row, found by a
backward scan of the live window, then the transcript chain, then its size-rotated archive. It is read each time and never
cached, so the rows follow the transcript through delete, restore, archive and fork, and a
read that fails is an error, never an empty set. Only the gateway route writes them
(``dashboard/handlers/pinned_memory.py``), one call per session at a time.
"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final

logger = logging.getLogger(__name__)

#: ``meta.kind`` of the transcript row that carries the state. It is stored data, not
#: the tool's name: rows already written carry this value, so it stays as it is.
REMINDERS_KIND: Final = "session_reminders"
#: The header every block opens with, so the model never reads it as the user.
PINNED_MEMORY_PREFIX: Final = "[Kiro Crew pinned memory]"
PINNED_MEMORY_END: Final = "[End of pinned memory]"
#: Entry text past which the block and the ``add`` answer ask the agent to prune.
#: About 10 person-taught rules at their p90 length (688 chars, 456 rules in one
#: real store), and 16% of the 37,000-char rule budget.
SOFT_CHARS: Final = 6_000
#: Entry text an ``add`` may not take the set past: 5x the soft line, about 54 rules
#: at their median length (556 chars), and still under the rule budget.
HARD_CHARS: Final = 30_000
#: One entry's text: about twice the longest person-taught rule seen (1,015 chars).
ENTRY_MAX_CHARS: Final = 2_000
#: Characters of an entry the visible transcript row quotes.
_SHORT_TEXT: Final = 80
#: Sessions whose state and render gate this process keeps.
# shortcut: an LRU bound, so a session idle past 512 others is read again from its
# transcript; make it per-slot state if that shows.
_SESSIONS_KEPT: Final = 512

MODE_OFF: Final = "off"
MODE_ENFORCE: Final = "enforce"

_BLOCK_INTRO: Final = "What this session must not forget. Each entry applies until you remove it.\n"


@dataclass(frozen=True)
class Entry:
    """One entry: a short id the agent removes it by, and its text."""

    id: str
    text: str
    added_at: float

    def to_json(self) -> dict[str, Any]:
        return {"id": self.id, "text": self.text, "added_at": self.added_at}


@dataclass(frozen=True)
class State:
    """The whole set of one session, oldest first."""

    entries: tuple[Entry, ...] = ()
    #: The number the next entry's id carries; ids are never reused.
    next_id: int = 1

    def to_json(self) -> dict[str, Any]:
        return {"entries": [e.to_json() for e in self.entries], "next_id": self.next_id}

    def find(self, entry_id: str) -> Entry | None:
        return next((e for e in self.entries if e.id == entry_id), None)

    @property
    def chars(self) -> int:
        return sum(len(e.text) for e in self.entries)


def configured_mode() -> str:
    """``memory.pinned_memory`` from the live config; the default when unreadable."""
    try:
        from kiro_crew.config.loader import KiroCrewConfig
        from kiro_crew.config.memory_sections import pinned_memory_mode_from

        return pinned_memory_mode_from(getattr(KiroCrewConfig.load().memory, "pinned_memory", None))
    except Exception:
        logger.debug("Could not read memory.pinned_memory; using the default", exc_info=True)
        return MODE_OFF


def state_from_json(raw: object) -> State | None:
    """A stored ``meta.state``, or ``None`` when it is not one this module wrote."""
    if not isinstance(raw, dict) or not isinstance(raw.get("entries"), list):
        return None
    entries: list[Entry] = []
    for item in raw["entries"]:
        if not isinstance(item, dict):
            continue
        entry_id, text = item.get("id"), item.get("text")
        if not isinstance(entry_id, str) or not entry_id or not isinstance(text, str) or not text:
            continue
        added_at = item.get("added_at")
        entries.append(
            Entry(
                entry_id,
                text,
                float(added_at) if isinstance(added_at, (int, float)) else 0.0,
            )
        )
    next_id = raw.get("next_id")
    if isinstance(next_id, bool) or not isinstance(next_id, int) or next_id < 1:
        next_id = len(entries) + 1
    return State(tuple(entries), next_id)


def scan_rows(rows: Iterable[Mapping[str, Any]]) -> State | None:
    """The state of the newest state row in *rows*, scanning from the end; ``None`` if none."""
    ordered = rows if isinstance(rows, Sequence) else list(rows)
    for row in reversed(ordered):
        role = row.get("role") if isinstance(row, Mapping) else None
        if not isinstance(role, str) or role not in _STATE_ROLES:
            continue
        meta = row.get("meta")
        if isinstance(meta, Mapping) and meta.get("kind") == REMINDERS_KIND:
            state = state_from_json(meta.get("state"))
            if state is not None:
                return state
    return None


# ── Pure state changes ──


def clean_text(raw: str) -> str:
    """*raw* redacted and with its whitespace collapsed, as an entry stores it."""
    from kiro_crew.security import redact

    # Collapsed before redaction too: collapsing can join a secret's parts into a shape
    # the transcript's own redaction then rewrites, and the stored row must already
    # hold that final form.
    return " ".join(redact(" ".join(raw.split())).split())


def add_refusal(state: State, text: str) -> str:
    """Why *text* may not be added to *state*, ``""`` when it may."""
    if not text:
        return "empty"
    if len(text) > ENTRY_MAX_CHARS:
        return "entry_too_long"
    if any(e.text == text for e in state.entries):
        return "duplicate"
    if state.chars + len(text) > HARD_CHARS:
        return "set_full"
    return ""


def added(state: State, text: str, *, now: float) -> State:
    """*text* as a new entry at the end; the caller checked :func:`add_refusal`."""
    entry = Entry(f"m{state.next_id}", text, now)
    return State((*state.entries, entry), state.next_id + 1)


def removed(state: State, entry_id: str) -> State:
    return replace(state, entries=tuple(e for e in state.entries if e.id != entry_id))


def size_line(state: State) -> str:
    """The one line asking the agent to prune, ``""`` while the set is at or under the soft line."""
    if state.chars <= SOFT_CHARS:
        return ""
    return (
        f"Pinned memory holds {len(state.entries)} entries, {state.chars:,} characters, "
        f"over the suggested {SOFT_CHARS:,}. Remove the ones that no longer apply "
        "(pinned_memory op=remove id=...)."
    )


# ── Per-process memory ──


@dataclass
class _Session:
    #: Whether the newest prompt build of this session read lessons, for the mid-turn send.
    allowed: bool = False


_lock = threading.Lock()
_sessions: OrderedDict[str, _Session] = OrderedDict()


def _session(session_key: str) -> _Session:
    """The process's record for *session_key*; the caller holds ``_lock``."""
    record = _sessions.get(session_key)
    if record is None:
        record = _sessions[session_key] = _Session()
        while len(_sessions) > _SESSIONS_KEPT:
            _sessions.popitem(last=False)
    else:
        _sessions.move_to_end(session_key)
    return record


def reset_for_tests() -> None:
    with _lock:
        _sessions.clear()


class ReadError(Exception):
    """The session's state could not be read; nothing may be sent or changed from a guess."""


def _newest_state(rows: Iterator[dict]) -> State | None:
    """The state of the first state row in *rows* (newest first), else ``None``."""
    for row in rows:
        found = scan_rows((row,))
        if found is not None:
            return found
    return None


def _read_transcript_state(session_key: str) -> State | None:
    """The newest state row on disk: the session's own transcript, then its rotated archive.

    Only the session's own key is read, newest first, so the archive (older rows) is read
    only when the live file holds no state row. Older tab-chain members are not read: a
    chain predates any state row, because current slots chain one file each.
    """
    try:
        from kiro_crew.history import ConversationLog

        log = ConversationLog()
        found = log.read_newest_first(session_key, _newest_state)
        if found is None:
            found = scan_rows(log.read_rotated_messages(session_key))
    except Exception as exc:
        logger.warning("pinned memory: transcript unreadable for %s", session_key)
        raise ReadError(session_key) from exc
    return found


def load(session_key: str, rows: Sequence[Mapping[str, Any]] | None = None) -> State:
    """The session's current state: the newest state row in *rows*, else on disk.

    *rows* is a live window (a dashboard slot's), read before the transcript on disk
    because its newest rows may not be saved yet. Nothing is cached: the transcript is
    the one record, so a deleted or replaced transcript takes its state with it. Raises
    :class:`ReadError` when the transcript cannot be read, so an unreadable set is never
    taken for an empty one.
    """
    state = scan_rows(rows) if rows else None
    if state is None:
        state = _read_transcript_state(session_key)
    return state or State()


#: Appends one state row: ``(visible text, meta)``.
Writer = Callable[[str, dict[str, Any]], None]

#: The role a state row is written with: the dashboard draws it as the change's card.
STATE_ROLE: Final = "card"
#: The roles a state row is read from: a transcript may also hold ``notice`` state rows.
_STATE_ROLES: Final = frozenset({STATE_ROLE, "notice"})


def transcript_writer(session_key: str) -> Writer:
    """A writer for a session with no live window: the transcript's own append, which redacts."""

    def _write(text: str, meta: dict[str, Any]) -> None:
        from kiro_crew.history import ConversationLog

        ConversationLog().append(session_key, STATE_ROLE, text, cls="msg msg-card", extra_meta=meta)

    return _write


def short_text(text: str) -> str:
    """*text* cut for the visible row."""
    return text if len(text) <= _SHORT_TEXT else text[: _SHORT_TEXT - 1] + "…"


def commit(
    session_key: str,
    state: State,
    text: str,
    writer: Writer,
    *,
    card: Mapping[str, Any] | None = None,
) -> State:
    """Append *state* as the session's newest state row and keep it as the current state.

    *card* is what the dashboard draws for the change (``chat_cards.pinned_memory_card``);
    *text* is the row's one line wherever a card is not drawn.
    """
    meta: dict[str, Any] = {"kind": REMINDERS_KIND, "state": state.to_json()}
    if card:
        meta["card"] = dict(card)
    writer(text, meta)
    return state


# ── Rendering and sends ──


def render(state: State) -> str:
    """The whole set as one block, ``""`` when it is empty. Nothing is left out.

    Entry text is scrubbed of boundary markers, so only this frame carries the header.
    """
    if not state.entries:
        return ""
    from kiro_crew.context import _neutralize_structural_markers
    from kiro_crew.context_assembly.markers import neutralize_pinned_memory_frame

    lines = [
        f"- [{e.id}] "
        + " ".join(neutralize_pinned_memory_frame(_neutralize_structural_markers(e.text)).split())
        + "\n"
        for e in state.entries
    ]
    nudge = size_line(state)
    return (
        PINNED_MEMORY_PREFIX
        + "\n"
        + _BLOCK_INTRO
        + "".join(lines)
        + (nudge + "\n" if nudge else "")
        + PINNED_MEMORY_END
        + "\n"
    )


def remember_render(session_key: str, allowed: bool) -> None:
    """Keep whether this session's prompt build read lessons, for the mid-turn send."""
    with _lock:
        _session(session_key).allowed = allowed


def _render_or_skip(session_key: str) -> str:
    """The whole set as a block, ``""`` (nothing sent) when it cannot be read this time."""
    try:
        return render(load(session_key))
    except ReadError:
        return ""


def compaction_block(session_key: str) -> str:
    """The whole set, for the first prompt after a compaction or window rebuild."""
    remember_render(session_key, True)
    if configured_mode() == MODE_OFF:
        return ""
    return _render_or_skip(session_key)


def midturn_text(session_key: str) -> str:
    """The block for a steer right after a mid-turn compaction, ``""`` when none.

    Empty when the turn's own prompt build read no lessons, so a session the build
    gave no lessons to gets none here.
    """
    with _lock:
        allowed = _session(session_key).allowed
    if not allowed or configured_mode() == MODE_OFF:
        return ""
    return _render_or_skip(session_key)

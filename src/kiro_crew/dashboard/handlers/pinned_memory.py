"""The gateway half of pinned memory: ``POST /api/pinned-memory``.

:func:`api_pinned_memory` is the ``pinned_memory`` tool's gateway leg: a strict
internal path, answered only for the caller's own attested session. It is the only
writer of the session's pinned memory (:mod:`kiro_crew.pinned_memory`). Bound
through ``mcp_routes._deferred`` so the gateway boot path never imports it.

A state row goes through the session's live window when the dashboard holds one
(``append_and_surface``, so it renders at once and is saved with the window), else
through the transcript's own append.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import time
from typing import TYPE_CHECKING, Any

from aiohttp import web

from kiro_crew import pinned_memory as reminders
from kiro_crew.dashboard import chat_cards
from kiro_crew.dashboard.handlers._shared import (
    _blocks_reads_session,
    _is_restricted_session,
    read_bounded_json,
)

if TYPE_CHECKING:
    from kiro_crew.dashboard.state import DashboardState

logger = logging.getLogger(__name__)

_OPS = ("list", "add", "remove")


def _writer(state: DashboardState, slot: Any, session_key: str) -> reminders.Writer:
    """Append through the live window when there is one, else through the transcript."""
    if slot is None:
        return reminders.transcript_writer(session_key)
    from kiro_crew.dashboard.state import append_and_surface

    def _write(text: str, meta: dict[str, Any]) -> None:
        append_and_surface(state, slot, reminders.STATE_ROLE, text, "msg msg-card", meta=meta)

    return _write


def _slot(state: DashboardState, session_key: str) -> Any:
    from kiro_crew.shared_crew import memory_changes

    return memory_changes.slot_for_session(state, session_key)


#: One lock per session, held from the read through the write, so two calls in one
#: session never build on the same state.
# shortcut: one small lock per session key for the process's life; prune idle ones if
# a gateway ever serves enough sessions for that to matter.
_session_locks: dict[str, asyncio.Lock] = {}


def reset_for_tests() -> None:
    _session_locks.clear()


async def _write(
    state: DashboardState,
    slot: Any,
    session_key: str,
    after: reminders.State,
    entry_text: str,
    status: str,
) -> bool:
    """Write *after* as the session's newest state row; ``True`` once it is on disk.

    The row is also the change's card (*status* ``added`` or ``removed``, the entry's
    text), with one line of text wherever a card is not drawn.
    """
    text = f"Pinned memory {status}: {reminders.short_text(entry_text)}"
    card = chat_cards.pinned_memory_card(
        getattr(slot, "key", "") or session_key, entry_text, status
    )
    if slot is None:
        await asyncio.to_thread(
            functools.partial(
                reminders.commit,
                session_key,
                after,
                text,
                reminders.transcript_writer(session_key),
                card=card,
            )
        )
        return True
    reminders.commit(session_key, after, text, _writer(state, slot, session_key), card=card)
    # The live window is saved on a timer; save this slot now so the change is on disk
    # before the agent is told it was kept, and before a prompt build reads it there.
    await asyncio.to_thread(state.flush_slot_now, slot)
    # The flush logs a failed save and returns, and skips a slot that is closing, so
    # read the transcript back: only the row found there counts as saved.
    try:
        saved = await asyncio.to_thread(reminders.load, session_key)
    except reminders.ReadError:
        return False
    return saved.to_json() == after.to_json()


def _transcript_is_session_file(slot: Any, session_key: str) -> bool:
    """Whether *slot* saves its rows to the transcript *session_key* names."""
    from kiro_crew.dashboard.chat_utils_slots import slot_history_key
    from kiro_crew.history_files import _safe_key

    return _safe_key(slot_history_key(slot)) == _safe_key(session_key)


def _not_saved(after: reminders.State) -> web.Response:
    """A change kept in the live window that the transcript on disk does not hold yet."""
    return web.json_response({"ok": False, "reason": "not_saved", **_size(after)})


def _refusal(reason: str, **extra: Any) -> web.Response:
    """A call the route answered without changing anything, named by *reason*."""
    return web.json_response({"ok": False, "reason": reason, **extra})


def _size(state: reminders.State) -> dict[str, Any]:
    return {
        "count": len(state.entries),
        "chars": state.chars,
        "soft_chars": reminders.SOFT_CHARS,
        "hard_chars": reminders.HARD_CHARS,
        "size_line": reminders.size_line(state),
    }


async def api_pinned_memory(request: web.Request) -> web.Response:
    """Answer one ``pinned_memory`` call for the caller's own, attested session."""
    from kiro_crew.member_memory_auth import session_key_is_attested

    state: DashboardState = request.app["state"]
    session_key = request.headers.get("X-Session-Key", "").strip()
    attested = (
        request.get("internal_auth") is True
        and bool(session_key)
        # Attestation reads key files, so it runs off the event loop.
        and await asyncio.to_thread(session_key_is_attested, request, session_key)
    )
    if not attested:
        return web.json_response(
            {"error": "caller session is not attested", "code": "session_unattested"},
            status=403,
        )
    body, error = await read_bounded_json(request)
    if error is not None:
        return error
    assert body is not None
    op = body.get("op")
    if op not in _OPS:
        return web.json_response(
            {"error": f"op must be one of {', '.join(_OPS)}", "code": "op_invalid"}, status=400
        )
    if await asyncio.to_thread(reminders.configured_mode) == reminders.MODE_OFF:
        return _refusal("off")
    async with _session_locks.setdefault(session_key, asyncio.Lock()):
        # Checked once the lock is held: a call that waited behind another must see
        # the session's mode as it is now. A temporary session reads and writes
        # nothing; an incognito one may list, as learn_list may, and changes nothing,
        # as learn_add and learn_remove change nothing.
        refused = _mode_refusal(state, request, op)
        if refused is not None:
            return refused
        return await _answer(state, request, session_key, op, body)


def _mode_refusal(state: DashboardState, request: web.Request, op: str) -> web.Response | None:
    """The refusal the session's current mode gives *op*, ``None`` when it may go ahead."""
    if _blocks_reads_session(state, request):
        return _refusal("restricted_session")
    if op != "list" and _is_restricted_session(state, request):
        return _refusal("restricted_session")
    return None


async def _answer(
    state: DashboardState, request: web.Request, session_key: str, op: str, body: dict[str, Any]
) -> web.Response:
    """Read, check and change the set; the caller holds the session's lock."""
    slot = _slot(state, session_key)
    if slot is not None and not _transcript_is_session_file(slot, session_key):
        # Every reader (compaction, mid-turn, this route) opens the session key's
        # file, but this slot saves to another one (an unbound channel slot), so a
        # pin here could never be sent. Refused before anything is read or written.
        return _refusal("unsupported_chat")
    slot_rows = list(getattr(slot, "messages", None) or ())
    try:
        current = await asyncio.to_thread(reminders.load, session_key, slot_rows)
    except reminders.ReadError:
        return web.json_response(
            {"error": "pinned memory could not be read; try again", "code": "read_failed"},
            status=503,
        )
    # The read ran off the loop; the mode may have changed meanwhile.
    refused = _mode_refusal(state, request, op)
    if refused is not None:
        return refused
    if op == "list":
        return web.json_response(
            {
                "ok": True,
                "entries": [{"id": e.id, "text": e.text} for e in current.entries],
                **_size(current),
            }
        )
    if op == "add":
        raw = body.get("text")
        if not isinstance(raw, str):
            return web.json_response(
                {"error": "text is required", "code": "text_required"}, status=400
            )
        text = reminders.clean_text(raw)
        refusal = reminders.add_refusal(current, text)
        if refusal:
            return _refusal(refusal, **_size(current))
        after = reminders.added(current, text, now=time.time())
        if not await _write(
            state,
            slot,
            session_key,
            after,
            text,
            chat_cards.PINNED_ADDED,
        ):
            return _not_saved(after)
        return web.json_response(
            {"ok": True, "outcome": "added", "id": after.entries[-1].id, **_size(after)}
        )
    entry_id = body.get("id")
    if not isinstance(entry_id, str) or not entry_id.strip():
        return web.json_response({"error": "id is required", "code": "id_required"}, status=400)
    entry = current.find(entry_id.strip())
    if entry is None:
        return _refusal("not_an_entry")
    after = reminders.removed(current, entry.id)
    if not await _write(
        state,
        slot,
        session_key,
        after,
        entry.text,
        chat_cards.PINNED_REMOVED,
    ):
        return _not_saved(after)
    return web.json_response({"ok": True, "outcome": "removed", **_size(after)})

"""GPT Live primary WebSocket and Responses delegation for one Assist turn."""

from __future__ import annotations

import asyncio
import base64
from collections import OrderedDict, deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, fields
import json
import logging
import struct
from typing import Any

from aiohttp import ClientSession, ClientWebSocketResponse, ClientWSTimeout, WSMsgType
from homeassistant.core import callback
from homeassistant.helpers.event import async_track_state_change_event

from .const import (
    CONF_API_KEY,
    CONF_BACKEND_INSTRUCTIONS,
    CONF_BACKEND_MODEL,
    CONF_CONTEXT_EXPIRY,
    CONF_FIRST_REPLY_TIMEOUT,
    CONF_REPLY_PAUSE,
    CONF_RESPONSE_TIMEOUT,
    CONF_SPEECH_EAGERNESS,
    CONF_THINKING_LEVEL,
    CONF_WEB_SEARCH,
    DEFAULT_RESPONSE_TIMEOUT,
    OPENAI_LIVE_FIRST_REPLY_TIMEOUT,
    OPENAI_LIVE_REPLY_PAUSE,
    OPENAI_LIVE_BACKEND_INSTRUCTION,
    OPENAI_LIVE_BACKEND_MODEL,
    OPENAI_LIVE_CONTEXT_EXPIRY,
    OPENAI_LIVE_DELEGATION_INSTRUCTION,
    OPENAI_LIVE_FOLLOW_UP_INSTRUCTION,
    OPENAI_LIVE_MODEL,
    OPENAI_LIVE_SEARCH_INSTRUCTION,
)
from .live import (
    LiveClient, LiveConfig, LiveEvent, LiveSession, LiveToolCall, LiveToolResponse,
)
from .meter import MeteredTurn, UsageMeter
from .openai import _decode_arguments, _openai_parameters
from . import runtime
from .utils import resample_16k_to_24k

_LOGGER = logging.getLogger(__name__)
HANDOFF_LOGGER = _LOGGER.getChild("handoff")
_WEBSOCKET_URL = "wss://api.openai.com/v1/live/sessions"
_START_TIMEOUT = 10
# Limit paid silence after a noise trigger, without shortening real requests.
_NO_SPEECH_TIMEOUT = 5.0
_FINAL_USAGE_TIMEOUT = 2
_WS_CLOSE_TIMEOUT = 0.5
_FINAL_MEDIA_BUDGET = 1024 * 1024  # Encoded media bytes plus per-event overhead.
_MEDIA_EVENTS = {
    "session.output_audio.delta", "session.input_transcript.delta", "session.output_transcript.delta"
}
# Primary WebSocket transcript fragments have no turn-complete marker.
_REPLY_GAP = OPENAI_LIVE_REPLY_PAUSE
_DELEGATED_REPLY_GAP = OPENAI_LIVE_REPLY_PAUSE
_ABORT_HANDOFF_LIMIT = 3.0
_PLAYBACK_HOLD_LIMIT = 15.0
_PLAYBACK_MARGIN = 1.0
_DELEGATION_TIMEOUT = 90.0
_OUTPUT_RMS_FLOOR = 32  # About -60 dBFS in signed PCM16.
_SILENCE_INTERVAL = 0.1
_SILENCE = base64.b64encode(bytes(4800)).decode("ascii")  # 100 ms of 24 kHz PCM16
_HISTORY_SCOPES = 32
_HISTORY_TURNS = 8
_HISTORY_MESSAGE_BYTES = 480
_TERMINAL_RESPONSES = {
    "response.completed", "response.failed", "response.incomplete", "response.cancelled"
}


class OpenAILiveError(Exception):
    """An error from the dedicated OpenAI Live API."""


def voice_history_key(
    conversation_id: str, device_id: str | None, user_id: str | None
) -> tuple[str, str, str | None]:
    """Keep satellite history independent of HA's transient conversation ID."""
    return ("device", device_id, user_id) if device_id else ("chat", conversation_id, user_id)


def _message(role: str, text: str) -> dict[str, Any]:
    return {
        "type": "message",
        "role": role,
        "content": [{"type": "output_text" if role == "assistant" else "input_text", "text": text}],
    }


@dataclass(slots=True)
class _ScopedTurn:
    task: asyncio.Task
    conversation_id: str
    stop_playback: Callable[[], None] | None
    settings: dict[str, Any] | None
    config: LiveConfig
    trace_id: str | None
    satellite_id: str | None
    session: OpenAILiveSession | None = None
    held: runtime._LiveConnection | None = None
    expires: asyncio.TimerHandle | None = None
    claiming: _ScopedTurn | None = None
    unsubscribe_playback: Callable[[], None] | None = None


class OpenAILiveSessionManager(runtime.LiveSessionManager):
    """Keep local context and finish accounting for turn-scoped sessions."""

    def __init__(self, meter: UsageMeter, settings: dict[str, Any]) -> None:
        super().__init__(meter, close_after_turn=True)
        self._unloaded = False
        self._sessions: dict[OpenAILiveSession, asyncio.Event] = {}
        self._expiry = settings.get(CONF_CONTEXT_EXPIRY, OPENAI_LIVE_CONTEXT_EXPIRY)
        self._history: OrderedDict[
            tuple[str, str, str | None], tuple[deque, asyncio.TimerHandle]
        ] = OrderedDict()
        self._scope_turns: dict[tuple[str, str, str | None], _ScopedTurn] = {}

    @asynccontextmanager
    async def acquire(
        self, conversation_id: str, client: LiveClient, config: LiveConfig,
        *, stop_playback: Callable[[], None] | None = None, trace_id: str | None = None,
        satellite_id: str | None = None,
        estimated_playout_end: Callable[[], float] | None = None,
    ) -> AsyncIterator[LiveSession]:
        """Claim a live voice turn or restore its context on a new socket."""
        key = config.history_key
        task = asyncio.current_task()
        scoped = None
        previous = None
        if key is not None and task is not None:
            previous = self._scope_turns.get(key)
            settings = client.settings if isinstance(client, OpenAILiveClient) else None
            self._scope_turns[key] = scoped = _ScopedTurn(
                task, conversation_id, stop_playback, settings, config, trace_id, satellite_id,
            )
        try:
            if previous is not None and previous.task is not task:
                session = previous.session
                connection = previous.held or self._connections.get(previous.conversation_id)
                if session is not None:
                    self._remember(key, session)
                if (
                    self._expiry and key[0] == "device" and stop_playback is not None
                    and previous.stop_playback is not None
                    and satellite_id is not None and satellite_id == previous.satellite_id
                    and scoped.settings == previous.settings
                    and not self._unloaded
                    and session is not None and session.can_handoff
                    and connection is not None and connection.session is session
                    and connection.config_signature == self._config_signature(config)
                    and conversation_id not in self._cancel_tasks
                    and previous.conversation_id not in self._cancel_tasks
                    and previous.conversation_id not in self._completed_conversations
                    and previous.conversation_id not in self._sessions_to_retire
                    and (conversation_id == previous.conversation_id
                         or conversation_id not in self._connections)
                ):
                    if previous.held is None:
                        self._detach_voice_turn(previous)
                    else:
                        previous.stop_playback()
                    scoped.claiming = previous
                else:
                    if HANDOFF_LOGGER.isEnabledFor(logging.DEBUG) and stop_playback is not None:
                        changed = ",".join(
                            field.name for field in fields(config)
                            if getattr(config, field.name) != getattr(previous.config, field.name)
                        )
                        HANDOFF_LOGGER.debug(
                            "turn=%s previous=%s handoff rejected: held=%s eligible=%s satellite_matches=%s "
                            "connection_matches=%s settings_match=%s "
                            "signature_matches=%s changed_fields=%s "
                            "cleanup_pending=%s previous_complete=%s retiring=%s target_busy=%s",
                            trace_id, previous.trace_id, previous.held is not None,
                            session is not None and session.can_handoff,
                            satellite_id is not None and satellite_id == previous.satellite_id,
                            connection is not None and connection.session is session,
                            scoped.settings == previous.settings,
                            connection is not None and connection.config_signature == self._config_signature(config),
                            changed or "-",
                            conversation_id in self._cancel_tasks or previous.conversation_id in self._cancel_tasks,
                            previous.conversation_id in self._completed_conversations,
                            previous.conversation_id in self._sessions_to_retire,
                            conversation_id != previous.conversation_id and conversation_id in self._connections,
                        )
                    if session is not None:
                        if previous.stop_playback is not None:
                            previous.stop_playback()
                        if previous.held is not None:
                            self._expire_voice_turn(key, previous, "claim rejected")
                        else:
                            session._begin_close("GPT Live turn was interrupted")
                if not previous.task.cancelling():
                    previous.task.cancel()
                if scoped.claiming is not None:
                    # Let the old reader exit before reattaching; its finally block sees no connection.
                    due = min(
                        session._session_due,
                        asyncio.get_running_loop().time() + _ABORT_HANDOFF_LIMIT,
                    )
                    if previous.expires is not None:
                        due = min(due, previous.expires.when())
                    if session.playback_due is not None:
                        due = min(due, session.playback_due)
                    try:
                        async with asyncio.timeout_at(due):
                            await asyncio.gather(asyncio.shield(previous.task), return_exceptions=True)
                    except TimeoutError:
                        pass
                    if (
                        previous.held is not None and session.is_open and not self._unloaded
                        and asyncio.get_running_loop().time() < due
                    ):
                        try:
                            async with asyncio.timeout_at(due):
                                self.meter.check(continuation=True)
                                await session.start_handoff()
                        except (OpenAILiveError, TimeoutError) as err:
                            HANDOFF_LOGGER.debug(
                                "turn=%s previous=%s handoff setup failed: %s",
                                trace_id, previous.trace_id, type(err).__name__,
                            )
                        else:
                            if (
                                previous.held is not None and session.is_open and not self._unloaded
                                and self._scope_turns.get(key) is scoped
                                and asyncio.get_running_loop().time() < due
                                and conversation_id not in self._connections
                                and conversation_id not in self._cancel_tasks
                                and previous.conversation_id not in self._cancel_tasks
                            ):
                                self._connections[conversation_id], previous.held = previous.held, None
                    self._expire_voice_turn(key, previous, "claim abandoned")
                    scoped.claiming = None
            elif stop_playback is not None:
                cancelled = await self.async_prepare_for_new_turn(conversation_id)
                HANDOFF_LOGGER.debug(
                    "turn=%s no matching active or held turn; device_scope=%s user_present=%s same_chat_cleanup=%s",
                    trace_id, key is not None and key[0] == "device", key is not None and key[2] is not None,
                    cancelled,
                )
            if stop_playback is not None:
                self.reset_conversation(conversation_id)
            async with super().acquire(conversation_id, client, config) as turn:
                if scoped and isinstance(turn, MeteredTurn) and isinstance(turn.session, OpenAILiveSession):
                    scoped.session = turn.session
                    if key[0] == "device" and satellite_id is not None and estimated_playout_end is not None:
                        scoped.session.estimated_playout_end = lambda: (
                            estimated_playout_end() if self._can_park_turn(key, scoped) else None
                        )
                    if stop_playback is not None:
                        reused = previous is not None and scoped.session is previous.session
                        HANDOFF_LOGGER.debug(
                            "turn=%s previous=%s socket=%s",
                            trace_id, previous.trace_id if previous else None, "reused" if reused else "new",
                        )
                yield turn
                if (
                    scoped is not None and scoped.session is not None
                    and scoped.session.playback_due is not None and scoped.session.can_handoff
                    and self._can_park_turn(key, scoped)
                ):
                    self._remember(key, scoped.session)
                    self._detach_voice_turn(scoped, stop_playback=False)
                    self._set_expiry(key, scoped, scoped.session.playback_due)
                    self._watch_satellite(key, scoped)
                    scoped.session.watch_playback_hold()
                    HANDOFF_LOGGER.debug("turn=%s socket held for estimated playback", trace_id)
        except asyncio.CancelledError:
            if key is not None and scoped is not None and scoped.session is not None:
                self._remember(key, scoped.session)
            raise
        finally:
            if scoped is not None and scoped.session is not None and stop_playback is not None:
                HANDOFF_LOGGER.debug(
                    "turn=%s producer exited: completed=%s held=%s",
                    trace_id, scoped.session.completed, scoped.held is not None,
                )
            if scoped is not None and scoped.claiming is not None:
                self._expire_voice_turn(key, scoped.claiming, "claim cancelled")
            if scoped is not None and scoped.held is None and self._scope_turns.get(key) is scoped:
                self._scope_turns.pop(key)

    def hold_voice_turn(self, task: asyncio.Task) -> None:
        """Park an eligible cancelled satellite turn until another run brings speech."""
        for key, turn in self._scope_turns.items():
            if (
                turn.task is not task or key[0] != "device"
                or turn.satellite_id is None or turn.stop_playback is None
            ):
                continue
            if turn.held is not None:
                # A cut during playback uses the interruption window, never extending the hold.
                due = asyncio.get_running_loop().time() + _ABORT_HANDOFF_LIMIT
                if turn.expires is not None and due < turn.expires.when():
                    self._set_expiry(key, turn, due)
                turn.stop_playback()
                return
            connection = self._connections.get(turn.conversation_id)
            if (
                not self._can_park_turn(key, turn)
                or turn.session is None or not turn.session.can_handoff
                or connection is None or connection.session is not turn.session
            ):
                if HANDOFF_LOGGER.isEnabledFor(logging.DEBUG):
                    session = turn.session
                    HANDOFF_LOGGER.debug(
                        "turn=%s cancellation not held: eligible=%s open=%s completed=%s "
                        "mic_ended=%s input_transcribed=%s "
                        "cleanup_pending=%s retiring=%s unloading=%s",
                        turn.trace_id, session is not None and session.can_handoff,
                        session is not None and session.is_open,
                        session is not None and session.completed,
                        session is not None and session._input_ended_at is not None,
                        session is not None and bool(session.user_text),
                        turn.conversation_id in self._cancel_tasks,
                        turn.conversation_id in self._completed_conversations or turn.conversation_id in self._sessions_to_retire,
                        self._unloaded,
                    )
                return
            self._remember(key, turn.session)
            self._detach_voice_turn(turn)
            loop = asyncio.get_running_loop()
            due = min(loop.time() + _ABORT_HANDOFF_LIMIT, turn.session._session_due)
            if turn.session.playback_due is not None:
                due = min(due, turn.session.playback_due)
            self._set_expiry(key, turn, due)
            HANDOFF_LOGGER.debug(
                "turn=%s cancelled socket held: remaining_ms=%.0f",
                turn.trace_id, (turn.expires.when() - loop.time()) * 1000,
            )
            return

    def _can_park_turn(self, key: tuple[str, str, str | None], turn: _ScopedTurn) -> bool:
        return (
            bool(self._expiry) and self._scope_turns.get(key) is turn and not self._unloaded
            and turn.conversation_id not in self._completed_conversations
            and turn.conversation_id not in self._sessions_to_retire
            and turn.conversation_id not in self._cancel_tasks
        )

    def _watch_satellite(self, key: tuple[str, str, str | None], turn: _ScopedTurn) -> None:
        """Release this hold early when Assist reports playback has finished."""
        hass = self.meter.hass
        if not turn.satellite_id or not getattr(hass, "states", None):
            return
        if hass.states.get(turn.satellite_id) is None:
            return  # Clients without a satellite entity use the PCM deadline.

        @callback
        def playback_changed(event) -> None:
            if self._scope_turns.get(key) is not turn or turn.held is None:
                return
            old, new = event.data["old_state"], event.data["new_state"]
            if new is None or new.state == "unavailable" or (
                old is not None and old.state == "responding" and new.state == "idle"
            ):
                self._expire_voice_turn(key, turn, "satellite finished")

        turn.unsubscribe_playback = async_track_state_change_event(
            hass, turn.satellite_id, playback_changed
        )

    def _set_expiry(self, key: tuple[str, str, str | None], turn: _ScopedTurn, due: float) -> None:
        if turn.expires is not None:
            turn.expires.cancel()
        turn.expires = asyncio.get_running_loop().call_at(due, self._expire_voice_turn, key, turn)

    def _detach_voice_turn(self, turn: _ScopedTurn, *, stop_playback: bool = True) -> None:
        turn.held = self._connections.pop(turn.conversation_id)
        if stop_playback:
            turn.stop_playback()
        turn.session.stop_silence()

    def _expire_voice_turn(
        self, key: tuple[str, str, str | None], turn: _ScopedTurn, reason: str = "deadline",
    ) -> None:
        if self._scope_turns.get(key) is turn:
            self._scope_turns.pop(key)
        if turn.expires is not None:
            turn.expires.cancel()
        if turn.unsubscribe_playback is not None:
            turn.unsubscribe_playback()
            turn.unsubscribe_playback = None
        if turn.held is not None:
            HANDOFF_LOGGER.debug("turn=%s held socket closed: %s", turn.trace_id, reason)
            self._close_detached(turn.held)
            turn.held = None

    @staticmethod
    def _close_detached(connection: runtime._LiveConnection) -> None:
        connection.session._begin_close()
        asyncio.create_task(connection.context_manager.__aexit__(None, None, None))

    def _close_held_turns(self, conversation_id: str | None, reason: str) -> None:
        for key, scoped in tuple(self._scope_turns.items()):
            turn = scoped.claiming or scoped
            if turn.held is not None and (
                conversation_id is None or conversation_id in (turn.conversation_id, scoped.conversation_id)
            ):
                self._expire_voice_turn(key, turn, reason)

    def complete_conversation(self, conversation_id: str) -> None:
        super().complete_conversation(conversation_id)
        self._close_held_turns(conversation_id, "conversation completed")

    def retire_session(self, conversation_id: str) -> None:
        super().retire_session(conversation_id)
        self._close_held_turns(conversation_id, "session retired")

    async def async_close(self, conversation_id: str) -> None:
        self._close_held_turns(conversation_id, "conversation close")
        await super().async_close(conversation_id)

    def _remember(self, key: tuple[str, str, str | None], session: OpenAILiveSession) -> None:
        if self._unloaded or not self._expiry or session._history_finalized:
            return
        session._history_finalized = True
        if not session.completed and (session._input_ended_at is None or session._close_reason):
            return
        turn = []
        # An interrupted reply may not have been heard, so keep only the user's input.
        for role, parts in (
            ("user", session.user_text), ("assistant", session.assistant_text if session.completed else ()),
        ):
            text = "".join(parts).strip()
            if text:
                # Bound bytes as well as messages to stay under the 8,192-token seed limit.
                turn.append(_message(role, text.encode()[-_HISTORY_MESSAGE_BYTES:].decode(errors="ignore")))
        if not turn:
            return
        if old := self._history.pop(key, None):
            previous, timer = old
            timer.cancel()
        else:
            previous = deque(maxlen=_HISTORY_TURNS)
            if len(self._history) == _HISTORY_SCOPES:
                self._forget(next(iter(self._history)))
        previous.append(turn)
        timer = asyncio.get_running_loop().call_later(self._expiry, self._forget, key)
        self._history[key] = previous, timer

    def _forget(self, key: tuple[str, str, str | None]) -> None:
        if old := self._history.pop(key, None):
            old[1].cancel()

    async def async_close_all(self) -> None:
        """Close turns and settle billed usage before the entry saves its meter."""
        self._unloaded = True
        self._close_held_turns(None, "integration unload")
        for key in tuple(self._history):
            self._forget(key)
        await super().async_close_all()
        # A start already sent can still be acknowledged within its startup timeout.
        await asyncio.gather(*(startup.wait() for startup in self._sessions.values()))
        await asyncio.gather(
            *(asyncio.shield(session._begin_close()) for session in self._sessions),
            return_exceptions=True,
        )


class OpenAILiveClient:
    """Create on-demand sessions using the entry's session manager."""

    def __init__(
        self, http_session: ClientSession, settings: dict[str, Any],
        session_manager: OpenAILiveSessionManager,
    ) -> None:
        self._http_session = http_session
        self.settings = settings
        self.session_manager = session_manager
        self.meter = session_manager.meter

    @asynccontextmanager
    async def connect(self, config: LiveConfig) -> AsyncIterator[OpenAILiveSession]:
        """Start the Live protocol and gracefully finalize voice usage on exit."""
        manager = self.session_manager
        if manager._unloaded:
            raise OpenAILiveError("GPT Live entry was unloaded")
        async with asyncio.timeout(_START_TIMEOUT):
            ws = await self._http_session.ws_connect(
                _WEBSOCKET_URL,
                headers={"Authorization": f"Bearer {self.settings[CONF_API_KEY]}"},
                timeout=ClientWSTimeout(ws_close=_WS_CLOSE_TIMEOUT),
                heartbeat=15,
            )
        session = OpenAILiveSession(ws, self.meter)
        startup_done = manager._sessions[session] = asyncio.Event()
        try:
            try:
                if manager._unloaded:
                    raise OpenAILiveError("GPT Live entry was unloaded during startup")
                history = manager._history.get(config.history_key) if config.history_key else None
                messages = [message for turn in history[0] for message in turn] if history else []
                async with asyncio.timeout(_START_TIMEOUT):
                    await session.start(config, self.settings, messages)
            finally:
                startup_done.set()
            if manager._unloaded:
                raise OpenAILiveError("GPT Live entry was unloaded during startup")
            yield session
        finally:
            close_task = session._begin_close()
            close_task.add_done_callback(lambda _: manager._sessions.pop(session, None))
            try:
                await asyncio.shield(close_task)
            finally:
                if session.completed and config.history_key:
                    manager._remember(config.history_key, session)


class OpenAILiveSession:
    """Normalize native Live audio and delegated tools for Assist."""

    def __init__(self, ws: ClientWebSocketResponse, meter: UsageMeter) -> None:
        self._ws = ws
        self._meter = meter
        self._started = False
        self._supports_handoff = False
        self._start_attempted = False
        self._finalized = False
        self._close_task: asyncio.Task[list[LiveEvent]] | None = None
        self._close_reason: str | None = None
        self._reader_lock = asyncio.Lock()
        self.estimated_playout_end: Callable[[], float | None] | None = None
        self.playback_due: float | None = None
        self._playback_reader: asyncio.Task[None] | None = None
        self._deadline: asyncio.TimerHandle | None = None
        self._session_due = 0.0
        self._delegation_due: float | None = None
        self._tail_truncated = False
        self._confirmed_usage = False
        self._voice_seconds: int | None = None
        self._web_search_calls: set[str] = set()
        self._tool_calls: dict[tuple[str | None, str | None], dict[str, LiveToolCall]] = {}
        self._seen_calls: set[str] = set()
        self._finished_responses: set[str] = set()
        self._response_delegations: dict[str, str | None] = {}
        # Outstanding work on an interrupted turn can still send billable events.
        self._retired_responses: dict[str, str | None] = {}
        self._retired_unidentified: set[str | None] = set()
        self._retired_ambiguous = False
        self._unidentified_delegations: set[str | None] = set()
        self._accounted_delegations: set[str] = set()
        self._seen_output_items: set[str] = set()
        self._continuations: set[str | None] = set()
        self._ambiguous_backend = False
        self._transcribe_output = False
        self._partial_audio = b""
        self._silence_task: asyncio.Task | None = None
        self._reply_timeout: asyncio.Timeout | None = None
        self._input_ended_at: float | None = None
        self._last_speech: float | None = None
        self._result_due: float | None = None
        self._quiet_pcm = bytearray()
        self._partial_output_sample = b""
        self._discarded_output_byte = 0
        self._input_pcm_bytes = 0
        self._output_pcm_bytes = 0
        self._response_timeout = DEFAULT_RESPONSE_TIMEOUT
        self._first_reply_timeout = OPENAI_LIVE_FIRST_REPLY_TIMEOUT
        self._reply_gap = _REPLY_GAP
        self._delegated_reply_gap = _DELEGATED_REPLY_GAP
        self._last_output_text: float | None = None
        self._speak_typed_input = False
        self._text_only = False
        self._text_parts: list[str] = []
        self._text_result: str | None = None
        self.completed = False
        self._history_finalized = False
        self._handoff = False
        self._awaiting_handoff_input = False
        self._handoff_mic_sent = False
        self._input_transcript_end = 0
        self._handoff_input_start = 0
        self._new_delegations: set[str] = set()
        self._retired_delegations: set[str] = set()
        self.user_text: list[str] = []
        self.assistant_text: list[str] = []

    @property
    def is_open(self) -> bool:
        return self._close_task is None and not self._finalized and not self._ws.closed

    @property
    def can_handoff(self) -> bool:
        return (
            self._supports_handoff and self.is_open and self._input_ended_at is not None
            and bool(self.user_text) and (
                not self.completed or (
                    self.playback_due is not None and asyncio.get_running_loop().time() < self.playback_due
                )
            )
        )

    def stop_silence(self) -> None:
        if self._silence_task is not None:
            self._silence_task.cancel()

    def watch_playback_hold(self) -> None:
        self._playback_reader = asyncio.create_task(self._read_during_playback_hold())

    async def _stop_playback_reader(self) -> None:
        if self._playback_reader is not None:
            self._playback_reader.cancel()
            await asyncio.gather(self._playback_reader, return_exceptions=True)
            self._playback_reader = None

    async def _read_during_playback_hold(self) -> None:
        """Track closure and usage while the old reply is no longer being served."""
        try:
            async with self._reader_lock:
                while self.is_open:
                    event = await self._receive()
                    if event["type"] == "session.output_audio.delta":
                        self._discard_audio(event)
                    elif event["type"] == "session.input_transcript.delta":
                        self._track_input_transcript_time(event)
                    else:
                        self._account_tail_event(event)
            self._begin_close()
        except (OpenAILiveError, OSError, ValueError):
            self._begin_close("GPT Live stopped during playback hold")

    async def start_handoff(self) -> None:
        """Reset per-turn media without resetting the provider or its accounting."""
        await self._stop_playback_reader()
        if self._silence_task is not None:
            await asyncio.gather(self._silence_task, return_exceptions=True)
            self._silence_task = None
        self._ensure_open()
        self._handoff = self._awaiting_handoff_input = True
        self._handoff_mic_sent = False
        self._retired_delegations.update(self._new_delegations)
        self._retired_delegations.update(
            item for item in (
                self._unidentified_delegations | self._accounted_delegations
                | set(self._response_delegations.values()) | self._continuations
            ) if item is not None
        )
        # The old tool worker was cancelled. Its continuation may never arrive.
        # Keep response IDs for late usage reports, not as work for this turn.
        self._retired_responses.update(self._response_delegations)
        self._retired_unidentified.update(self._unidentified_delegations)
        self._retired_ambiguous |= self._ambiguous_backend
        self._response_delegations.clear()
        self._unidentified_delegations.clear()
        self._ambiguous_backend = False
        self._continuations.clear()
        self._new_delegations.clear()
        self._tool_calls.clear()
        self._discarded_output_byte ^= len(self._partial_output_sample)
        self._partial_audio = self._partial_output_sample = b""
        self._quiet_pcm.clear()
        self._input_ended_at = self._last_speech = self._last_output_text = self._result_due = None
        self.estimated_playout_end = self.playback_due = None
        self.completed = False
        self._delegation_due = None
        self._schedule_deadline()
        self._history_finalized = False
        self.user_text.clear()
        self.assistant_text.clear()

    async def start(
        self, config: LiveConfig, settings: dict[str, Any], messages: list[dict[str, Any]]
    ) -> None:
        self._supports_handoff = config.model == OPENAI_LIVE_MODEL
        self._transcribe_output = config.transcribe_output
        self._speak_typed_input = config.speak_typed_input
        self._response_timeout = float(settings.get(CONF_RESPONSE_TIMEOUT, DEFAULT_RESPONSE_TIMEOUT))
        self._first_reply_timeout = float(
            settings.get(CONF_FIRST_REPLY_TIMEOUT, OPENAI_LIVE_FIRST_REPLY_TIMEOUT)
        )
        self._reply_gap = float(settings.get(CONF_REPLY_PAUSE, _REPLY_GAP))
        self._delegated_reply_gap = float(settings.get(CONF_REPLY_PAUSE, _DELEGATED_REPLY_GAP))
        web_search = settings.get(CONF_WEB_SEARCH, False)
        tools = [
            {
                "type": "function",
                "name": tool.name,
                "description": tool.description,
                "parameters": _openai_parameters(tool.parameters or {}),
                "strict": False,
            }
            for tool in config.tools
        ]
        if web_search:
            tools.append({"type": "web_search"})
        instructions = f"{config.system_instruction}\n\n{OPENAI_LIVE_DELEGATION_INSTRUCTION}"
        if any(tool.name == "keep_listening" for tool in config.tools):
            instructions += OPENAI_LIVE_FOLLOW_UP_INSTRUCTION
        if web_search:
            instructions += OPENAI_LIVE_SEARCH_INSTRUCTION
        responses = {
            "model": settings.get(CONF_BACKEND_MODEL) or OPENAI_LIVE_BACKEND_MODEL,
            "instructions": "\n\n".join(filter(None, (
                OPENAI_LIVE_BACKEND_INSTRUCTION,
                config.backend_context,
                settings.get(CONF_BACKEND_INSTRUCTIONS),
            ))),
            "tools": tools,
            "tool_choice": "auto",
            "parallel_tool_calls": False,
        }
        if effort := settings.get(CONF_THINKING_LEVEL):
            responses["reasoning"] = {"effort": effort}
        self._meter.reserve_live_start()
        self._start_attempted = True
        await self._send("session.start", session={
            "model": config.model,
            "instructions": instructions,
            "input": messages,
            "store": False,
            "audio": {"format": {"type": "audio/pcm", "rate": 24000}, "output": {"voice": config.voice}},
            "speech_eagerness": settings.get(CONF_SPEECH_EAGERNESS, "medium"),
            "delegation": {"type": "responses", "responses": responses},
        })
        event = await self._receive()
        if event["type"] != "session.started":
            raise OpenAILiveError(f"Expected session.started, got {event['type']}")
        self._started = True
        self._session_due = asyncio.get_running_loop().time() + runtime.TURN_SCOPED_SESSION_TIMEOUT
        self._schedule_deadline()

    async def send_audio(self, audio: bytes) -> None:
        audio = self._partial_audio + audio
        aligned = len(audio) - len(audio) % 4
        self._partial_audio = audio[aligned:]
        if aligned:
            await self._send("session.input_audio.append", audio=base64.b64encode(
                resample_16k_to_24k(audio[:aligned])
            ).decode("ascii"))
            self._input_pcm_bytes += aligned
            self._handoff_mic_sent = True

    async def end_audio(self) -> None:
        """Keep the Live timeline advancing after Assist stops forwarding its mic."""
        self._ensure_open()
        if len(self._partial_audio) >= 2:
            await self.send_audio(b"\x00\x00")
        if self._silence_task is None:
            self._silence_task = asyncio.create_task(self._send_silence())
        self._input_ended_at = asyncio.get_running_loop().time()
        self._schedule_reply_gap()

    async def _send_silence(self) -> None:
        try:
            while self.is_open:
                await self._send("session.input_audio.append", audio=_SILENCE)
                await asyncio.sleep(_SILENCE_INTERVAL)
        except Exception:
            if self.is_open:
                _LOGGER.debug("Could not keep the GPT Live audio timeline advancing", exc_info=True)
                self._begin_close("GPT Live input audio stopped")

    async def send_text(self, text: str) -> None:
        self.user_text.append(text)
        await self._send("response.item.create", item=_message("user", text))
        # Live's thinking append has a 500-token limit. Keep long input
        # unmodified on the Responses path rather than truncating it.
        prompt = f"The caller typed {json.dumps(text, ensure_ascii=False)}. Reply aloud now."
        if self._speak_typed_input and len(prompt.encode()) <= 500:
            await self._send("session.thinking.append", delegation_id=None, content=prompt)
        else:
            self._text_only = not self._speak_typed_input
            self._begin_delegation()
            await self._send("response.create")
        await self.end_audio()

    async def send_tool_responses(self, responses: list[LiveToolResponse]) -> None:
        for result in responses:
            await self._send("response.item.create", item={
                "type": "function_call_output",
                "call_id": result.call_id,
                "output": json.dumps(result.response, separators=(",", ":")),
            })
        await self._send("response.create")

    def _waiting_for_speech(self) -> bool:
        """Has the microphone ended without any recognized input or reply?"""
        return (
            self._input_ended_at is not None
            and self._last_speech is None
            and self._result_due is None
            and self._delegation_due is None
            and not any(part.strip() for part in self.user_text)
            and not any(part.strip() for part in self.assistant_text)
        )

    def _schedule_reply_gap(self) -> None:
        if self._reply_timeout is None or self._reply_timeout.expired():
            return
        due = None
        if self._close_task is not None:
            due = asyncio.get_running_loop().time()
        elif self._delegation_due is None and self._input_ended_at is not None:
            if self._result_due is not None:
                # The backend can finish while Assist is still draining the microphone.
                due = max(self._result_due, self._input_ended_at + self._delegated_reply_gap)
            elif self._last_speech is not None:
                due = max(
                    self._input_ended_at, self._last_speech, self._last_output_text or 0
                ) + self._reply_gap
            else:
                timeout = self._response_timeout
                # A transcript alone can be background conversation. Bound the
                # wait from mic end, even when further input deltas arrive.
                if self._input_pcm_bytes and self._last_output_text is None:
                    timeout = min(timeout, self._first_reply_timeout)
                if self._waiting_for_speech():
                    timeout = min(timeout, _NO_SPEECH_TIMEOUT)
                due = self._input_ended_at + timeout
        self._reply_timeout.reschedule(due)

    def _begin_delegation(self) -> None:
        if self._delegation_due is None:
            self._delegation_due = asyncio.get_running_loop().time() + _DELEGATION_TIMEOUT
            self._schedule_deadline()

    def _schedule_deadline(self) -> None:
        if self._deadline is not None:
            self._deadline.cancel()
        due = self._session_due
        reason = "GPT Live session reached its time limit"
        if self._delegation_due is not None and self._delegation_due < due:
            due = self._delegation_due
            reason = "GPT Live delegated work did not finish in time"
        self._deadline = asyncio.get_running_loop().call_at(due, self._begin_close, reason)

    async def receive(self) -> AsyncIterator[LiveEvent]:
        """Keep reading until the spoken reply trails off and delegation is idle."""
        while self._close_task is None:
            try:
                # Scope the timeout to the socket read: consumers can pause
                # this generator while running tools or buffering playback.
                async with self._reader_lock:
                    async with asyncio.timeout(None) as self._reply_timeout:
                        self._schedule_reply_gap()
                        if (due := self._reply_timeout.when()) is not None and due <= asyncio.get_running_loop().time():
                            raise TimeoutError
                        event = await self._receive()
            except TimeoutError:
                self._reply_timeout = None
                reason = None
                if self._result_due is not None:
                    reason = "GPT Live did not speak the delegated result in time"
                elif self._waiting_for_speech():
                    # End a false wake like an empty microphone turn. Still settle usage.
                    self._begin_close()
                    break
                elif self._last_speech is None:
                    reason = "GPT Live did not produce speech in time"
                if (
                    reason is None and self.estimated_playout_end is not None and self.can_handoff
                    and (playout_end := self.estimated_playout_end()) is not None
                ):
                    now = asyncio.get_running_loop().time()
                    # shortcut: PCM timing estimates playout until Assist provides a reply-scoped finish signal.
                    due = min(now + _PLAYBACK_HOLD_LIMIT, self._session_due, playout_end + _PLAYBACK_MARGIN)
                    if now < due and not self._meter.blocked(continuation=True):
                        self.playback_due = due
                        self.completed = True
                        self.stop_silence()
                        yield LiveEvent(turn_complete=True)
                        return
                self._begin_close(reason, collect_media=reason is None)
                break
            finally:
                self._reply_timeout = None

            event_type = event["type"]
            if self._awaiting_handoff_input:
                # shortcut: quarantine PCM until replacement speech is recognized;
                # use a definitive media boundary if Live exposes one.
                if (
                    event_type == "session.input_transcript.delta" and event["delta"].strip()
                    and self._handoff_mic_sent
                    and type(start_ms := event.get("start_ms")) is int
                    and start_ms >= self._input_transcript_end
                ):
                    self._awaiting_handoff_input = False
                    self._handoff_input_start = start_ms
                elif event_type in _MEDIA_EVENTS:
                    if event_type == "session.output_audio.delta":
                        self._discard_audio(event)
                    continue
            if (
                self._handoff and event_type in ("session.input_transcript.delta", "session.output_transcript.delta")
                and type(start_ms := event.get("start_ms")) is int
                and start_ms < self._handoff_input_start
            ):
                continue
            if media := self._media_event(event):
                paused_at = asyncio.get_running_loop().time()
                yield media
                # Time spent waiting for local playback is not server silence.
                paused_for = asyncio.get_running_loop().time() - paused_at
                if self._last_speech is not None:
                    self._last_speech += paused_for
                if self._result_due is not None:
                    self._result_due += paused_for
            elif event_type == "session.delegation.created":
                delegation = event["delegation"]
                if self._handoff:
                    if (
                        self._awaiting_handoff_input
                        or type(offset := event.get("offset_ms")) is not int
                        or offset < self._handoff_input_start
                    ):
                        self._retired_delegations.add(delegation["id"])
                    if delegation["id"] not in self._retired_delegations:
                        self._new_delegations.add(delegation["id"])
                self._delegation_created(
                    delegation, closing=self._handoff and delegation["id"] not in self._new_delegations
                )
            elif event_type == "response.event":
                response = event["event"]
                response_id = response.get("response", {}).get("id") or response.get("response_id")
                delegation_id = event.get("delegation_id") or self._response_delegations.get(response_id)
                if calls := self._response_event(
                    event, closing=self._handoff and delegation_id not in self._new_delegations
                ):
                    yield LiveEvent(tool_calls=calls)
                if self._text_result is not None:
                    self._begin_close()
                    break
            elif event_type == "session.closed":
                self._track_voice(event)
                raise OpenAILiveError(f"GPT Live session ended: {event['reason']}")
            elif event_type == "session.usage.updated":
                self._track_voice(event)

        assert self._close_task is not None
        tail = await asyncio.shield(self._close_task)
        if self._close_reason:
            raise OpenAILiveError(self._close_reason)
        for event in tail:
            yield event
        if self._text_result:
            self.assistant_text = [self._text_result]
            yield LiveEvent(text=self._text_result)
        elif self._text_only and self.assistant_text:
            yield LiveEvent(text="".join(self.assistant_text))
        self.completed = not self._tail_truncated
        yield LiveEvent(turn_complete=True)

    def _discard_audio(self, event: dict[str, Any]) -> None:
        discarded = base64.b64decode(event["delta"], validate=True)
        self._output_pcm_bytes += len(discarded)
        self._discarded_output_byte ^= len(discarded) % 2

    def _track_input_transcript_time(self, event: dict[str, Any]) -> None:
        if type(end_ms := event.get("end_ms")) is int:
            self._input_transcript_end = max(self._input_transcript_end, end_ms)

    def _media_event(self, event: dict[str, Any]) -> LiveEvent | None:
        if event["type"] == "session.output_audio.delta":
            audio = base64.b64decode(event["delta"], validate=True)
            self._output_pcm_bytes += len(audio)
            if self._discarded_output_byte and audio:
                # The first byte after the cut may finish a discarded PCM sample.
                audio = audio[1:]
                self._discarded_output_byte = 0
            # Keep PCM16 samples intact even when a delta ends mid-sample.
            audio = self._partial_output_sample + audio
            samples = len(audio) // 2
            audio, self._partial_output_sample = audio[:samples * 2], audio[samples * 2:]
            if not samples or sum(
                sample * sample for (sample,) in struct.iter_unpack("<h", audio)
            ) < samples * _OUTPUT_RMS_FLOOR ** 2:
                if self._last_speech is not None:
                    # Buffered audio can arrive faster than the wall clock.
                    seconds = max(OPENAI_LIVE_REPLY_PAUSE, self._reply_gap)
                    room = int(seconds * 24000) * 2 - len(self._quiet_pcm)
                    self._quiet_pcm.extend(audio[:room])
                return None
            self._last_speech = asyncio.get_running_loop().time()
            self._result_due = None
            if self._quiet_pcm:
                audio = bytes(self._quiet_pcm) + audio
                self._quiet_pcm.clear()
            return LiveEvent(audio=audio)
        if event["type"] == "session.input_transcript.delta":
            self._track_input_transcript_time(event)
            self.user_text.append(event["delta"])
            return LiveEvent(input_transcript=event["delta"])
        if event["type"] == "session.output_transcript.delta":
            if event["delta"].strip():
                self._last_output_text = asyncio.get_running_loop().time()
                if self._result_due is not None:
                    self._result_due = self._last_output_text + self._delegated_reply_gap
            self.assistant_text.append(event["delta"])
            if self._transcribe_output and not self._text_only:
                return LiveEvent(output_transcript=event["delta"])
        return None

    def _delegation_created(self, delegation: dict[str, Any], *, closing: bool = False) -> None:
        delegation_id = delegation["id"]
        if self._handoff and delegation_id not in self._new_delegations:
            if response_id := delegation.get("response_id"):
                if response_id not in self._finished_responses:
                    self._retired_responses[response_id] = delegation_id
            else:
                self._retired_unidentified.add(delegation_id)
            return
        if response_id := delegation.get("response_id"):
            if response_id in self._finished_responses:
                return
            self._response_delegations[response_id] = delegation_id
        else:
            self._unidentified_delegations.add(delegation_id)
        self._accounted_delegations.discard(delegation_id)
        if not closing:
            self._begin_delegation()

    def _take_response_calls(self, response_id: str, delegation_id: str | None) -> list[LiveToolCall]:
        """Resolve anonymous items only when this is their sole possible response."""
        self._response_delegations.pop(response_id, None)
        calls = self._tool_calls.pop((response_id, None), {})
        for candidate in {delegation_id, None} & self._unidentified_delegations:
            unassigned = self._tool_calls.pop((None, candidate), {})
            self._unidentified_delegations.discard(candidate)
            if candidate is None:
                ambiguous = (
                    bool(self._response_delegations)
                    or bool(self._unidentified_delegations - {delegation_id})
                    or bool(self._continuations - {delegation_id, None})
                )
            else:
                ambiguous = any(
                    known in (candidate, None) for known in self._response_delegations.values()
                )
            if ambiguous:
                self._ambiguous_backend = True
            else:
                calls.update(unassigned)
        return [call for call_id, call in calls.items() if call_id not in self._seen_calls]

    def _account_retired_response(
        self, event: dict[str, Any], response_id: str | None, delegation_id: str | None
    ) -> None:
        """Settle old usage without dispatching calls or touching active deadlines."""
        if response_id in self._finished_responses:
            return
        kind = event["type"]
        if kind in _TERMINAL_RESPONSES:
            self._finished_responses.add(response_id)
            self._retired_responses.pop(response_id, None)
            self._retired_unidentified.discard(delegation_id)
            self._meter.record_live_backend(event["response"])
            if delegation_id is not None:
                self._accounted_delegations.add(delegation_id)
            return
        if kind == "response.output_item.done":
            item = event["item"]
            if item["type"] == "web_search_call":
                self._web_search_calls.add(item["id"])
            item_id = item.get("id") or item.get("call_id")
            if item_id and item_id in self._seen_output_items:
                return
            if item_id:
                self._seen_output_items.add(item_id)
        elif kind not in ("response.created", "response.in_progress"):
            return
        if response_id is not None:
            self._retired_responses[response_id] = delegation_id
        elif delegation_id not in self._accounted_delegations:
            self._retired_unidentified.add(delegation_id)

    def _response_event(self, envelope: dict[str, Any], *, closing: bool = False) -> list[LiveToolCall]:
        event = envelope["event"]
        event_type = event["type"]
        response_id = event.get("response", {}).get("id") or event.get("response_id")
        delegation_id = envelope.get("delegation_id") or self._response_delegations.get(response_id)
        if self._handoff and (
            response_id in self._retired_responses or delegation_id not in self._new_delegations
        ):
            self._account_retired_response(
                event, response_id, self._retired_responses.get(response_id) or delegation_id
            )
            return []
        if event_type in ("response.created", "response.in_progress"):
            if response_id in self._finished_responses:
                return []
            if delegation_id is not None:
                self._accounted_delegations.discard(delegation_id)
            self._response_delegations[event["response"]["id"]] = delegation_id
            if not closing:
                self._begin_delegation()
        elif self._text_only and event_type == "response.output_text.delta":
            self._text_parts.append(event["delta"])
        elif event_type == "response.output_item.done":
            item = event["item"]
            if item["type"] == "web_search_call":
                self._web_search_calls.add(item["id"])
            item_id = item.get("id") or item.get("call_id") or envelope.get("event_id")
            if item_id:
                if item_id in self._seen_output_items:
                    return []
                self._seen_output_items.add(item_id)
            if response_id is None and delegation_id is None and len(self._response_delegations) == 1:
                only_response, known_delegation = next(iter(self._response_delegations.items()))
                if not (
                    self._unidentified_delegations - {known_delegation, None}
                    or self._continuations - {known_delegation}
                ):
                    response_id, delegation_id = only_response, known_delegation
            if response_id in self._finished_responses or (
                response_id is None and delegation_id in self._accounted_delegations
            ):
                return []
            if response_id is not None:
                self._response_delegations[response_id] = delegation_id
                if delegation_id is not None:
                    self._accounted_delegations.discard(delegation_id)
            else:
                self._unidentified_delegations.add(delegation_id)
            if not closing:
                self._begin_delegation()
            if not closing and item["type"] == "function_call" and item["call_id"] not in self._seen_calls:
                # A known Responses ID owns its calls even when the Live ID
                # is absent or only disclosed on the terminal envelope.
                key = (response_id, None) if response_id is not None else (None, delegation_id)
                self._tool_calls.setdefault(key, {})[item["call_id"]] = LiveToolCall(
                    item["name"], item["call_id"], _decode_arguments(item["arguments"])
                )
        elif event_type in _TERMINAL_RESPONSES:
            response = event["response"]
            if response["id"] in self._finished_responses:
                return []
            if delegation_id is None and not (self._response_delegations.keys() - {response_id}):
                candidates = (self._unidentified_delegations - {None}) | self._continuations
                if len(candidates) == 1:
                    candidate = next(iter(candidates))
                    # The current response is not a competing response. A
                    # named continuation is stronger evidence than an unrelated item.
                    if response_id not in self._response_delegations or candidate in self._continuations:
                        delegation_id = candidate
            self._finished_responses.add(response["id"])
            calls = self._take_response_calls(response["id"], delegation_id)
            self._meter.record_live_backend(response)
            self._continuations.discard(delegation_id)
            if not (self._response_delegations or self._unidentified_delegations):
                self._continuations.discard(None)
            if not closing and event_type == "response.completed" and calls:
                self._seen_calls.update(call.call_id for call in calls if call.call_id is not None)
                self._text_parts.clear()
                self._continuations.add(delegation_id)
                self._begin_delegation()
                return calls
            if delegation_id is not None:
                self._accounted_delegations.add(delegation_id)
            if not closing and not (
                self._response_delegations or self._unidentified_delegations or self._continuations
            ):
                if self._ambiguous_backend:
                    self._begin_close("GPT Live could not correlate delegated work")
                    return []
                self._delegation_due = None
                self._schedule_deadline()
                if self._text_only and event_type == "response.completed" and self._text_parts:
                    self._text_result = "".join(self._text_parts)
                else:
                    self._result_due = asyncio.get_running_loop().time() + self._delegated_reply_gap
        return []

    def _track_voice(self, event: dict[str, Any]) -> None:
        seconds = event.get("usage", {}).get("seconds")
        if type(seconds) is int and seconds >= 0:
            self._voice_seconds = seconds
            self._confirmed_usage = event["type"] == "session.closed"
        self._finalized = event["type"] == "session.closed"

    def _account_tail_event(self, event: dict[str, Any]) -> None:
        if event["type"] in ("session.usage.updated", "session.closed"):
            self._track_voice(event)
        elif event["type"] == "session.delegation.created":
            self._delegation_created(event["delegation"], closing=True)
        elif event["type"] == "response.event":
            self._response_event(event, closing=True)

    def _begin_close(
        self, reason: str | None = None, *, collect_media: bool = False
    ) -> asyncio.Task[list[LiveEvent]]:
        if self._close_task is None:
            self._close_reason = reason
            if self._deadline is not None:
                self._deadline.cancel()
            self._close_task = asyncio.create_task(self._finish(collect_media))
            self._schedule_reply_gap()
        return self._close_task

    async def _finish(self, collect_media: bool) -> list[LiveEvent]:
        """Drain the socket without waiting for playback to take the final media."""
        try:
            await self._stop_playback_reader()
            if self._silence_task is not None:
                self._silence_task.cancel()
                await asyncio.gather(self._silence_task, return_exceptions=True)
            tail: list[LiveEvent] = []
            if not self._started or self._finalized or self._ws.closed:
                return tail
            remaining_media = _FINAL_MEDIA_BUDGET
            try:
                loop = asyncio.get_running_loop()
                due = loop.time() + _FINAL_USAGE_TIMEOUT
                async with asyncio.timeout_at(due), self._reader_lock:
                    await self._ws.send_json({"type": "session.close"})
                    while not self._finalized and loop.time() < due:
                        event = await self._receive(ignore_error=True)
                        if collect_media and event["type"] in _MEDIA_EVENTS:
                            remaining_media -= 128 + len(event["delta"].encode())
                            if remaining_media < 0:
                                # shortcut: cap the tail; revisit if normal finalization reaches it.
                                _LOGGER.warning("GPT Live final media exceeded the buffer limit")
                                self._tail_truncated = True
                                collect_media = False
                            elif media := self._media_event(event):
                                tail.append(media)
                        else:
                            self._account_tail_event(event)
            except (TimeoutError, OpenAILiveError, OSError):
                _LOGGER.debug("GPT Live did not confirm session finalization", exc_info=True)
            return tail
        finally:
            try:
                async with asyncio.timeout(_WS_CLOSE_TIMEOUT):
                    await self._ws.close()
            except TimeoutError:
                _LOGGER.debug("GPT Live WebSocket close timed out")
            finally:
                if self._start_attempted:
                    if self._started and self._input_pcm_bytes and self._last_speech is None:
                        _LOGGER.warning(
                            "GPT Live produced no audible PCM: microphone_bytes=%d "
                            "provider_pcm_bytes=%d backend_responses=%d; %s",
                            self._input_pcm_bytes,
                            self._output_pcm_bytes,
                            len(self._finished_responses),
                            self._close_reason or "session ended before speech",
                        )
                    if (
                        self._response_delegations or self._unidentified_delegations
                        or self._ambiguous_backend or self._retired_responses
                        or self._retired_unidentified or self._retired_ambiguous
                    ):
                        self._meter.record_unfinished_live_backend()
                    self._meter.record_live_session(
                        self._voice_seconds, self._confirmed_usage,
                        len(self._seen_calls), len(self._web_search_calls),
                    )

    def _ensure_open(self) -> None:
        if not self.is_open:
            raise OpenAILiveError(self._close_reason or "GPT Live session is closing")

    async def _send(self, event_type: str, **fields: Any) -> None:
        self._ensure_open()
        await self._ws.send_json({"type": event_type, **fields})

    async def _receive(self, *, ignore_error: bool = False) -> dict[str, Any]:
        message = await self._ws.receive()
        if message.type != WSMsgType.TEXT:
            raise OpenAILiveError(f"GPT Live WebSocket stopped: {message.type.name}")
        event = json.loads(message.data)
        if event["type"] == "error" and not ignore_error:
            error = event["error"]
            raise OpenAILiveError(str(error.get("message") or error.get("code") or "Live API error"))
        return event

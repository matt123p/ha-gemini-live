"""Runtime state for persistent live-model conversations and pipeline turns."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
import hashlib
import json
import logging
from time import monotonic
from typing import Any, NamedTuple
from uuid import uuid4
from weakref import WeakValueDictionary

from homeassistant.core import Context, HomeAssistant

from .live import LiveClient, LiveConfig, LiveSession
from .meter import BudgetExceeded, MeteredTurn, UsageMeter
from .speech_gate import SpeechProfile
from .utils import PCMStreamResampler

_LOGGER = logging.getLogger(__name__)

# Upper bound for audio buffered between the live model and Home Assistant's
# TTS consumer (~200 ms of 16 kHz 16-bit mono PCM). Keeping this small means a
# barge-in interruption discards very little unplayed audio, so the assistant
# stops quickly. The producer is paused while the buffer is full instead of
# racing ahead of playback.
AUDIO_STREAM_MAX_BUFFER_BYTES = 6400

# Closing a provider websocket can stall when the server never answers the
# close handshake. A follow-up turn of the same conversation waits for that
# close, so it must be bounded or the next question hangs indefinitely.
SESSION_CLOSE_TIMEOUT = 3.0
TURN_SCOPED_SESSION_TIMEOUT = 120.0


@dataclass(slots=True)
class PipelineTurn:
    """A live-model turn waiting for later pipeline stages."""

    conversation_id: str
    user_text: str
    assistant_text: str
    audio: bytes | AudioStream
    assistant_text_stream: TextStream | None = None
    complete_conversation: bool = False
    speech_profile: SpeechProfile | None = None
    tts_token: str | None = None
    on_cancel: Callable[[asyncio.CancelledError], None] | None = None


class AudioStream:
    """Buffer one live-model audio response for the TTS stage.

    Once the consumer attaches, the producer (the live-session receive loop)
    pauses in ``add_chunk`` whenever the buffer is full. Transcribed turns
    may buffer audio before playback starts so the transcript can reach TTS
    without a deadlock. On barge-in, ``interrupt`` can cancel the response
    before much stale audio has been handed to Home Assistant's media
    pipeline. There is a single producer per stream.
    """

    def __init__(
        self,
        on_cancel: Callable[[], None] | None = None,
        max_buffer_bytes: int = AUDIO_STREAM_MAX_BUFFER_BYTES,
        pause_before_consumer: bool = True,
        estimate_playout: bool = False,
    ) -> None:
        """Initialize an audio stream."""
        self._queue: asyncio.Queue[tuple[bytes, int | None] | None] = asyncio.Queue()
        self.sample_rate: int | None = None
        self._finished = False
        self._on_cancel = on_cancel
        self._max_buffer_bytes = max(1, max_buffer_bytes)
        self._buffered_bytes = 0
        self._estimate_playout = estimate_playout
        self._estimated_end = 0.0
        # With a streamed transcript, Home Assistant only starts the TTS stage
        # (the consumer) once enough text has arrived. Pausing the producer
        # before then would stop that text from ever arriving, so such streams
        # apply backpressure only after the consumer has attached.
        self._backpressure = pause_before_consumer
        self._can_produce = asyncio.Event()
        self._can_produce.set()
        self._interrupt_callbacks: set[Callable[[], None]] = set()

    async def add_chunk(self, chunk: bytes, sample_rate: int | None = None) -> None:
        """Add one PCM audio chunk, pausing while the buffer is full.

        Backpressure keeps the queued output small so a barge-in
        interruption discards little audio and Home Assistant stops
        playback almost immediately.
        """
        if not chunk or self._finished:
            return
        while (
            self._backpressure
            and self._buffered_bytes >= self._max_buffer_bytes
            and not self._finished
        ):
            self._can_produce.clear()
            await self._can_produce.wait()
        if self._finished:
            return
        self._buffered_bytes += len(chunk)
        self.sample_rate = sample_rate or self.sample_rate
        self._queue.put_nowait((chunk, self.sample_rate))

    def finish(self) -> None:
        """Signal that no more audio chunks will arrive."""
        if not self._finished:
            self._finished = True
            self._queue.put_nowait(None)
            self._can_produce.set()

    def interrupt(self, *, discard_finished: bool = False) -> None:
        """Discard queued audio without ending the stream.

        Removes PCM that Home Assistant has not consumed yet so a replacement
        response can follow in the same stream. It doesn't change whether the
        stream is finished or trigger the cancellation callback.
        """
        if self._finished and not discard_finished:
            return

        self.sample_rate = None
        for callback in tuple(self._interrupt_callbacks):
            callback()

        discarded_chunks = 0
        discarded_bytes = 0
        while True:
            try:
                chunk = self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if chunk is not None:
                discarded_chunks += 1
                discarded_bytes += len(chunk[0])
        self._buffered_bytes = 0
        if self._finished:
            self._queue.put_nowait(None)
        self._can_produce.set()
        if discarded_chunks:
            _LOGGER.debug(
                "Interrupted audio stream: discarded %d queued chunks (%d bytes)",
                discarded_chunks,
                discarded_bytes,
            )

    def subscribe_interrupt(self, callback: Callable[[], None]) -> Callable[[], None]:
        """Subscribe to discontinuities in the streamed response audio."""
        self._interrupt_callbacks.add(callback)

        def unsubscribe() -> None:
            self._interrupt_callbacks.discard(callback)

        return unsubscribe

    def estimated_playout_end(self) -> float:
        """Estimate playout from native PCM delivered to or queued for HA."""
        if self._buffered_bytes and self.sample_rate:
            return max(monotonic(), self._estimated_end) + self._buffered_bytes / (2 * self.sample_rate)
        return self._estimated_end

    async def async_chunks(self, output_rate: int | None = None) -> AsyncGenerator[bytes]:
        """Convert native PCM only once the consumer knows its playback rate."""
        converter = PCMStreamResampler(output_rate) if output_rate else None
        unsubscribe = self.subscribe_interrupt(converter.reset) if converter else None
        consumed = False
        self._backpressure = True
        try:
            while (item := await self._queue.get()) is not None:
                chunk, rate = item
                self._buffered_bytes -= len(chunk)
                if self._estimate_playout and rate:
                    self._estimated_end = max(monotonic(), self._estimated_end) + len(chunk) / (2 * rate)
                if self._buffered_bytes < self._max_buffer_bytes:
                    self._can_produce.set()
                if converter:
                    chunk = converter.process(chunk, rate or output_rate)
                if chunk:
                    yield chunk
            consumed = True
            if converter and (tail := converter.flush()):
                yield tail
        finally:
            if unsubscribe:
                unsubscribe()
            if not consumed and self._on_cancel is not None:
                self._on_cancel()


class TextStream:
    """Buffer one live-model response transcript for the conversation stage."""

    def __init__(self) -> None:
        """Initialize a text stream."""
        self._queue: asyncio.Queue[str | None] = asyncio.Queue()
        self._parts: list[str] = []
        self._finished = False

    @property
    def text(self) -> str:
        """Return all transcript text received so far."""
        return "".join(self._parts)

    def add_chunk(self, chunk: str) -> None:
        """Add one transcript chunk."""
        if chunk and not self._finished:
            self._parts.append(chunk)
            self._queue.put_nowait(chunk)

    def finish(self) -> None:
        """Signal that no more transcript chunks will arrive."""
        if not self._finished:
            self._finished = True
            self._queue.put_nowait(None)

    async def async_chunks(self) -> AsyncGenerator[str]:
        """Yield buffered and future transcript chunks."""
        while (chunk := await self._queue.get()) is not None:
            yield chunk


TURN_STORE_LIMIT = 20
HANDOFF_TIMEOUT = 120.0


@dataclass(eq=False, slots=True)
class _Handoff:
    """One unclaimed pipeline result, identified by instance even for repeated text."""

    key: PipelineTurn | str
    audio: bytes | AudioStream


class TurnStore:
    """Bound unclaimed results across the conversation and TTS stages."""

    def __init__(self) -> None:
        self._pending: dict[_Handoff, asyncio.TimerHandle] = {}

    def _add(self, item: _Handoff) -> None:
        if len(self._pending) >= TURN_STORE_LIMIT:
            self._discard(next(iter(self._pending)))
        self._pending[item] = asyncio.get_running_loop().call_later(
            HANDOFF_TIMEOUT, self._discard, item
        )

    def _take(self, item: _Handoff) -> None:
        """Transfer ownership to the next stage without interrupting playback."""
        self._pending.pop(item).cancel()

    def _discard(self, item: _Handoff) -> None:
        self._take(item)
        if isinstance(item.audio, AudioStream):
            item.audio.finish()
        if isinstance(item.key, PipelineTurn) and item.key.assistant_text_stream:
            item.key.assistant_text_stream.finish()

    def clear(self) -> None:
        """Release all unclaimed results and timers on unload."""
        for item in tuple(self._pending):
            self._discard(item)

    def add_voice_turn(self, turn: PipelineTurn) -> None:
        """Replace an abandoned turn from the same conversation."""
        for item in tuple(self._pending):
            if (
                isinstance(item.key, PipelineTurn)
                and item.key.conversation_id == turn.conversation_id
            ):
                self._discard(item)
        self._add(_Handoff(turn, turn.audio))

    def take_voice_turn(
        self, conversation_id: str, user_text: str
    ) -> PipelineTurn | None:
        """Match both conversation and transcript."""
        for item in self._pending:
            turn = item.key
            if (
                isinstance(turn, PipelineTurn)
                and turn.conversation_id == conversation_id
                and turn.user_text == user_text
            ):
                self._take(item)
                return turn
        return None

    def add_audio(self, assistant_text: str, audio: bytes | AudioStream) -> None:
        """Store one response's audio for the TTS stage."""
        if audio:
            self._add(_Handoff(assistant_text, audio))

    def take_audio(self, assistant_text: str) -> bytes | AudioStream | None:
        """Take the oldest audio response matching the TTS message."""
        for item in self._pending:
            if item.key == assistant_text:
                self._take(item)
                return item.audio
        return None


@dataclass(slots=True)
class _LiveConnection:
    """An open live-model connection."""

    context_manager: Any
    session: Any
    config_signature: str
    turn_complete: bool = False
    follow_up_profile: SpeechProfile | None = None
    device_id: str | None = None


@dataclass(slots=True)
class _Prewarm:
    """A connection reserved for the next turn from a device."""

    task: asyncio.Task[_LiveConnection | None]
    deadline: float
    expiry: asyncio.TimerHandle


class LiveSessionManager:
    """Own one live-model connection per Home Assistant conversation."""

    def __init__(
        self, meter: UsageMeter | None = None, *, close_after_turn: bool = False
    ) -> None:
        """Initialize the manager."""
        self.meter = meter
        self.close_after_turn = close_after_turn
        self._connections: dict[str, _LiveConnection] = {}
        self._closed_turn_profiles: dict[str, tuple[float, SpeechProfile]] = {}
        self._completed_conversations: set[str] = set()
        self._sessions_to_retire: set[str] = set()
        self._listen_requested: set[str] = set()
        self._conversation_locks: WeakValueDictionary[str, asyncio.Lock] = (
            WeakValueDictionary()
        )
        self._cleanup_registered: set[str] = set()
        self._active_turn_tasks: dict[str, asyncio.Task[Any]] = {}
        self._cancel_tasks: dict[str, asyncio.Task[Any]] = {}
        self._prewarm_tasks: dict[str, _Prewarm] = {}
        self._prewarm_cleanup: set[asyncio.Task[None]] = set()

    def has_device_session(self, device_id: str) -> bool:
        """Check whether the device already has a reusable connection."""
        return any(
            connection.device_id == device_id
            and conversation_id not in self._completed_conversations
            and conversation_id not in self._sessions_to_retire
            and self._is_open(connection.session)
            for conversation_id, connection in self._connections.items()
        )

    def async_prewarm_device(
        self,
        device_id: str,
        connect_coro_factory: Callable[
            [], Awaitable[tuple[LiveClient, LiveConfig]]
        ],
        ttl: float = 8.0,
    ) -> None:
        """Start a speculative connection without sending any turn data."""
        if device_id in self._prewarm_tasks:
            return
        loop = asyncio.get_running_loop()
        deadline = loop.time() + ttl

        async def connect() -> _LiveConnection | None:
            try:
                async with asyncio.timeout_at(deadline):
                    if self.meter and not self.meter.duration_billed:
                        self.meter.check()
                    client, config = await connect_coro_factory()
                    return await self._async_connect(
                        client,
                        config,
                        self._config_signature(config),
                        device_id,
                    )
            except Exception:  # noqa: BLE001
                _LOGGER.debug(
                    "Could not preconnect for device %s", device_id, exc_info=True
                )
                return None

        task = loop.create_task(connect(), name=f"live-model preconnect {device_id}")
        expiry = loop.call_at(deadline, self._discard_prewarm_in_background, device_id)
        self._prewarm_tasks[device_id] = _Prewarm(task, deadline, expiry)

    def _pop_prewarm(self, device_id: str) -> _Prewarm | None:
        slot = self._prewarm_tasks.pop(device_id, None)
        if slot is not None:
            slot.expiry.cancel()
        return slot

    async def async_discard_prewarm(self, device_id: str) -> None:
        """Cancel an unused connection attempt or close its open session."""
        if slot := self._pop_prewarm(device_id):
            await self._async_close_prewarm(device_id, slot)

    async def _async_close_prewarm(self, device_id: str, slot: _Prewarm) -> None:
        slot.task.cancel()
        (connection,) = await asyncio.gather(slot.task, return_exceptions=True)
        if isinstance(connection, _LiveConnection):
            await self._async_exit(connection, device_id)

    def _discard_prewarm_in_background(self, device_id: str) -> None:
        if slot := self._pop_prewarm(device_id):
            self._schedule_prewarm_cleanup(device_id, slot)

    def _schedule_prewarm_cleanup(self, device_id: str, slot: _Prewarm) -> None:
        task = asyncio.create_task(self._async_close_prewarm(device_id, slot))
        self._prewarm_cleanup.add(task)
        task.add_done_callback(self._prewarm_cleanup.discard)

    async def _async_take_prewarm(
        self, device_id: str, signature: str
    ) -> _LiveConnection | None:
        if (slot := self._prewarm_tasks.get(device_id)) is None:
            return None
        if asyncio.get_running_loop().time() >= slot.deadline:
            self._discard_prewarm_in_background(device_id)
            return None
        self._pop_prewarm(device_id)
        try:
            # A stalled speculative handshake must not block a real turn for the TTL.
            async with asyncio.timeout(1.0):
                connection = await asyncio.shield(slot.task)
        except TimeoutError:
            self._schedule_prewarm_cleanup(device_id, slot)
            return None
        except asyncio.CancelledError:
            self._schedule_prewarm_cleanup(device_id, slot)
            raise
        if connection is None:
            return None
        if (
            asyncio.get_running_loop().time() < slot.deadline
            and connection.config_signature == signature
            and self._is_open(connection.session)
        ):
            _LOGGER.debug("Reusing wake-word preconnect for device %s", device_id)
            return connection
        self._schedule_prewarm_cleanup(device_id, slot)
        return None

    async def _async_connect(
        self,
        client: LiveClient,
        config: LiveConfig,
        signature: str,
        device_id: str | None,
    ) -> _LiveConnection:
        context_manager = client.connect(config)
        session = await context_manager.__aenter__()
        if self.meter and not self.meter.duration_billed:
            self.meter.add(connections=1)
        return _LiveConnection(
            context_manager=context_manager,
            session=session,
            config_signature=signature,
            device_id=device_id,
        )

    @asynccontextmanager
    async def acquire(
        self,
        conversation_id: str,
        client: LiveClient | Callable[[], Awaitable[LiveClient]],
        config: LiveConfig,
        *,
        device_id: str | None = None,
    ) -> AsyncIterator[LiveSession]:
        """Yield the conversation's open session, reconnecting when necessary."""
        signature = self._config_signature(config)
        conversation_lock = self._lock_for(conversation_id)
        async with conversation_lock:
            if self.meter and not self.meter.duration_billed:
                try:
                    self.meter.check()
                except BudgetExceeded:
                    self.complete_conversation(conversation_id)
                    if old := self._connections.get(conversation_id):
                        await self._async_close(conversation_id, old)
                    raise
            connection = self._connections.get(conversation_id)
            if connection and (
                connection.config_signature != signature
                or not self._is_open(connection.session)
            ):
                await self._async_close(conversation_id, connection)
                connection = None
            if connection is None:
                if device_id is not None:
                    connection = await self._async_take_prewarm(device_id, signature)
                if connection is None:
                    if callable(client):
                        client = await client()
                    connection = await self._async_connect(
                        client, config, signature, device_id
                    )
                self._connections[conversation_id] = connection
                _LOGGER.info(
                    "Opened live-model session for conversation %s with config %s",
                    conversation_id,
                    signature[:12],
                )
            elif device_id is not None:
                connection.device_id = device_id
                self._discard_prewarm_in_background(device_id)

            current_task = asyncio.current_task()
            connection.turn_complete = False
            if current_task is not None:
                self._active_turn_tasks[conversation_id] = current_task
            turn = MeteredTurn(connection.session, self.meter) if self.meter else None
            try:
                # Bound the paid session even if activity keeps resetting
                # the inactivity timeout or a local tool never returns.
                async with asyncio.timeout(
                    TURN_SCOPED_SESSION_TIMEOUT if self.close_after_turn else None
                ):
                    yield turn or connection.session
            except BudgetExceeded:
                self.complete_conversation(conversation_id)
                raise
            except asyncio.CancelledError:
                # Barge-in listeners outlive the model's response. Stopping
                # that idle listener for the next pipeline must preserve the
                # session and its conversation history.
                if not self.close_after_turn and not connection.turn_complete:
                    await self._async_close(conversation_id, connection)
                raise
            except Exception:
                await self._async_close(conversation_id, connection)
                raise
            finally:
                if turn:
                    turn.finish()
                if self._active_turn_tasks.get(conversation_id) is current_task:
                    self._active_turn_tasks.pop(conversation_id, None)
                if (
                    self.close_after_turn
                    or conversation_id in self._completed_conversations
                    or conversation_id in self._sessions_to_retire
                ):
                    await self._async_close(conversation_id, connection)
                    self._sessions_to_retire.discard(conversation_id)

    async def async_close_all(self) -> None:
        """Close every open Live connection."""
        if self.close_after_turn:
            await asyncio.gather(*(
                self._async_cancel_active_turn(conversation_id)
                for conversation_id in tuple(self._active_turn_tasks)
            ))
        await self.async_close_prewarms()
        for conversation_id, connection in list(self._connections.items()):
            await self._async_close(conversation_id, connection)
        self._completed_conversations.clear()
        self._sessions_to_retire.clear()
        self._closed_turn_profiles.clear()

    async def async_close_prewarms(self) -> None:
        """Cancel and close all unclaimed preconnects."""
        for device_id in list(self._prewarm_tasks):
            self._discard_prewarm_in_background(device_id)
        await asyncio.gather(*self._prewarm_cleanup)

    def complete_conversation(self, conversation_id: str) -> None:
        """Mark a conversation complete and retire its session after the turn."""
        self.set_follow_up_profile(conversation_id, None)
        self._completed_conversations.add(conversation_id)

    def set_follow_up_profile(
        self, conversation_id: str, profile: SpeechProfile | None
    ) -> None:
        """Arm only the next requested follow-up on this live connection."""
        if self.close_after_turn:
            self._closed_turn_profiles.pop(conversation_id, None)
            if profile:
                if len(self._closed_turn_profiles) == TURN_STORE_LIMIT:
                    self._closed_turn_profiles.pop(next(iter(self._closed_turn_profiles)))
                self._closed_turn_profiles[conversation_id] = (
                    monotonic() + HANDOFF_TIMEOUT, profile
                )
        elif connection := self._connections.get(conversation_id):
            connection.follow_up_profile = profile

    def follow_up_profile(
        self, conversation_id: str, device_id: str | None
    ) -> SpeechProfile | None:
        """Do not transfer microphone calibration between devices."""
        if self.close_after_turn:
            expires, profile = self._closed_turn_profiles.get(conversation_id, (0, None))
            if monotonic() >= expires:
                self._closed_turn_profiles.pop(conversation_id, None)
                return None
        else:
            connection = self._connections.get(conversation_id)
            profile = connection.follow_up_profile if connection else None
        return profile if profile and profile.device_id == device_id else None

    def retire_session(self, conversation_id: str) -> None:
        """Retire a failed session without ending the HA conversation."""
        self._sessions_to_retire.add(conversation_id)

    def set_turn_complete(self, conversation_id: str, complete: bool = True) -> None:
        """Track whether the provider is idle and safe to reuse after cancellation."""
        if connection := self._connections.get(conversation_id):
            connection.turn_complete = complete

    def is_turn_complete(self, conversation_id: str) -> bool:
        """Return whether the current provider response has finished."""
        connection = self._connections.get(conversation_id)
        return connection is not None and connection.turn_complete

    def reset_conversation(self, conversation_id: str) -> None:
        """Reset completed conversation status for a new user input."""
        self.set_follow_up_profile(conversation_id, None)
        self._completed_conversations.discard(conversation_id)
        self._listen_requested.discard(conversation_id)

    async def async_prepare_for_new_turn(self, conversation_id: str) -> bool:
        """Finish pending cancellation and stop an overlapping provider turn."""
        cancelled = False
        if cancel_task := self._cancel_tasks.get(conversation_id):
            await asyncio.shield(cancel_task)
            cancelled = True
        return await self._async_cancel_active_turn(conversation_id) or cancelled

    async def _async_cancel_active_turn(self, conversation_id: str) -> bool:
        """Stop the previous provider listener before starting another turn."""
        task = self._active_turn_tasks.get(conversation_id)
        if task is None or task.done() or task is asyncio.current_task():
            return False
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        return True

    def cancel_conversation(self, hass: HomeAssistant, conversation_id: str) -> None:
        """Retire provider context after its audio consumer is cancelled."""
        existing_task = self._cancel_tasks.get(conversation_id)
        if existing_task is not None and not existing_task.done():
            return

        async def cancel_and_close() -> None:
            await self._async_cancel_active_turn(conversation_id)
            await self.async_close(conversation_id)

        task = hass.async_create_task(
            cancel_and_close(),
            f"cancel live-model conversation {conversation_id}",
        )
        self._cancel_tasks[conversation_id] = task

        def cancellation_done(completed_task: asyncio.Task[Any]) -> None:
            if self._cancel_tasks.get(conversation_id) is completed_task:
                self._cancel_tasks.pop(conversation_id, None)

        task.add_done_callback(cancellation_done)

    def should_continue_conversation(
        self, conversation_id: str, *, only_after_question: bool = False
    ) -> bool:
        """Return whether Home Assistant should keep listening.

        With only_after_question, keep listening only when the model asked to
        (keep_listening) during the current turn.
        """
        if conversation_id in self._completed_conversations:
            return False
        if only_after_question:
            return conversation_id in self._listen_requested
        return True

    def request_listen(self, conversation_id: str) -> None:
        """Keep listening after the current reply (the model asked a question)."""
        self._listen_requested.add(conversation_id)

    def register_chat_session(
        self,
        hass: HomeAssistant,
        chat_session: Any,
    ) -> None:
        """Close the Live connection when Home Assistant expires the chat."""
        conversation_id = chat_session.conversation_id
        if conversation_id in self._cleanup_registered:
            return
        self._cleanup_registered.add(conversation_id)

        def close_live_session() -> None:
            self._cleanup_registered.discard(conversation_id)
            hass.async_create_task(
                self.async_close(conversation_id),
                f"close live-model conversation {conversation_id}",
            )

        chat_session.async_on_cleanup(close_live_session)

    async def async_close(self, conversation_id: str) -> None:
        """Close one conversation's Live connection and discard its state."""
        async with self._lock_for(conversation_id):
            connection = self._connections.get(conversation_id)
            if connection is not None:
                await self._async_close(conversation_id, connection)
            self._completed_conversations.discard(conversation_id)
            self._sessions_to_retire.discard(conversation_id)
            self._listen_requested.discard(conversation_id)
            self._closed_turn_profiles.pop(conversation_id, None)

    def _lock_for(self, conversation_id: str) -> asyncio.Lock:
        """Return the serialization lock for a conversation."""
        lock = self._conversation_locks.get(conversation_id)
        if lock is None:
            lock = asyncio.Lock()
            self._conversation_locks[conversation_id] = lock
        return lock

    @staticmethod
    def _is_open(session: Any) -> bool:
        """Return whether the SDK's websocket is still open, when observable."""
        if isinstance(is_open := getattr(session, "is_open", None), bool):
            return is_open
        websocket = getattr(session, "_ws", None)
        if getattr(websocket, "closed", False):
            return False
        state = getattr(websocket, "state", None)
        state_name = getattr(state, "name", None)
        return state_name is None or state_name == "OPEN"

    @staticmethod
    def _config_signature(config: LiveConfig) -> str:
        """Return a stable signature for settings fixed when a Live session opens."""
        payload = json.dumps(
            asdict(config),
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    async def _async_close(
        self,
        conversation_id: str,
        connection: _LiveConnection,
    ) -> None:
        """Close a connection if it is still the active one."""
        if self._connections.get(conversation_id) is not connection:
            return
        self._connections.pop(conversation_id, None)
        await self._async_exit(connection, conversation_id)

    @staticmethod
    async def _async_exit(connection: _LiveConnection, session_id: str) -> None:
        """Bound the provider's WebSocket close handshake."""
        try:
            async with asyncio.timeout(SESSION_CLOSE_TIMEOUT):
                await connection.context_manager.__aexit__(None, None, None)
        except TimeoutError:
            _LOGGER.warning(
                "Closing live-model session for conversation %s timed out; "
                "abandoning it so the next turn can start",
                session_id,
            )
        except Exception:  # noqa: BLE001
            _LOGGER.debug(
                "Error closing live-model session for conversation %s",
                session_id,
                exc_info=True,
            )


def new_conversation_id() -> str:
    """Return an integration-owned ID when Home Assistant did not supply one."""
    return uuid4().hex


def _pipeline_runs(hass: HomeAssistant):
    """Yield the active Assist runs and their debug events."""
    from homeassistant.components.assist_pipeline.pipeline import KEY_ASSIST_PIPELINE  # noqa: PLC0415

    if pipeline_data := hass.data.get(KEY_ASSIST_PIPELINE):
        for runs in pipeline_data.pipeline_runs._pipeline_runs.values():
            for run in runs.values():
                if debug := pipeline_data.pipeline_debug.get(run.pipeline.id, {}).get(run.id):
                    yield run, debug.events


def active_intent_tts_token(
    hass: HomeAssistant, context: Context | None, conversation_id: str
) -> str | None:
    """Find a typed Assist turn's TTS stream; unrelated chat has no stream."""
    from homeassistant.components.assist_pipeline import PipelineEventType  # noqa: PLC0415

    if context is None:
        return None
    tokens = []
    try:
        for run, events in _pipeline_runs(hass):
            if run.context is not context:
                continue
            token = None
            active = False
            for event in events:
                if event.type == PipelineEventType.RUN_START and event.data:
                    token = (event.data.get("tts_output") or {}).get("token")
                elif event.type == PipelineEventType.INTENT_START and event.data:
                    active = event.data.get("conversation_id") == conversation_id
                elif event.type in (PipelineEventType.INTENT_END, PipelineEventType.ERROR, PipelineEventType.RUN_END):
                    active = False
            if token and active:
                tokens.append(token)
    except AttributeError:
        return None
    return tokens[0] if len(tokens) == 1 else None


class PipelineContext(NamedTuple):
    """Assist settings associated with a single voice turn."""

    conversation_id: str
    device_id: str | None = None
    context: Context | None = None
    tts_token: str | None = None
    satellite_id: str | None = None
    tts_language: str | None = None


def active_pipeline_context(
    hass: HomeAssistant,
    stt_entity_id: str,
) -> PipelineContext:
    """Resolve the active STT run's identifiers, context and TTS settings.

    Home Assistant keeps these on PipelineRun but does not currently pass them
    through SpeechMetadata. The device ID is the same one Home Assistant
    forwards to the conversation agent, so the LLM API can resolve the
    satellite's area. The guarded introspection can be removed when the
    public STT API exposes a pipeline or conversation identifier.

    Home Assistant emits STT_START immediately before entering the configured
    STT provider, without yielding to another pipeline run. The most recently
    started candidate is therefore the run making this call, even when an
    older run is still active.
    """
    try:
        from homeassistant.components.assist_pipeline import PipelineEventType  # noqa: PLC0415

        candidates: list[tuple[str, PipelineContext]] = []
        for run, events in _pipeline_runs(hass):
            conversation_id: str | None = None
            tts_token: str | None = None
            device_id = getattr(run, "_device_id", None)
            stt_started: str | None = None
            stt_ended = False
            for event in events:
                if event.type == PipelineEventType.RUN_START and event.data:
                    conversation_id = event.data.get("conversation_id")
                    tts_token = (event.data.get("tts_output") or {}).get("token")
                elif event.type == PipelineEventType.STT_START:
                    stt_started = (
                        event.timestamp
                        if event.data and event.data.get("engine") == stt_entity_id
                        else None
                    )
                    stt_ended = False
                elif event.type in (
                    PipelineEventType.STT_END,
                    PipelineEventType.RUN_END,
                    PipelineEventType.ERROR,
                ):
                    stt_ended = True
            if conversation_id and stt_started and not stt_ended:
                context = getattr(run, "context", None)
                candidate = PipelineContext(
                    conversation_id=conversation_id,
                    device_id=device_id,
                    context=context if isinstance(context, Context) else None,
                    tts_token=tts_token,
                    satellite_id=getattr(run, "satellite_id", None),
                    tts_language=getattr(run.pipeline, "tts_language", None),
                )
                candidates.append((stt_started, candidate))
        if candidates:
            return max(candidates, key=lambda candidate: candidate[0])[1]
    except Exception:  # noqa: BLE001
        _LOGGER.debug(
            "Could not resolve active pipeline conversation ID",
            exc_info=True,
        )

    conversation_id = new_conversation_id()
    _LOGGER.warning(
        "Home Assistant did not expose the active STT conversation ID; "
        "using temporary conversation %s",
        conversation_id,
    )
    return PipelineContext(conversation_id)

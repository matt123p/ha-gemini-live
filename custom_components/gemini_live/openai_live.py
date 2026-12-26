"""GPT-Live primary WebSocket and Responses delegation for one Assist turn."""

from __future__ import annotations

import asyncio
import base64
from collections import OrderedDict, deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import json
import logging
from typing import Any

from aiohttp import ClientSession, ClientWebSocketResponse, ClientWSTimeout, WSMsgType

from .const import (
    CONF_API_KEY,
    CONF_LIVE_BACKEND_INSTRUCTIONS,
    CONF_LIVE_BACKEND_MODEL,
    CONF_LIVE_CONTEXT_EXPIRY,
    CONF_LIVE_REASONING_EFFORT,
    CONF_LIVE_SPEECH_EAGERNESS,
    CONF_LIVE_WEB_SEARCH,
    OPENAI_LIVE_BACKEND_MODEL,
    OPENAI_LIVE_CONTEXT_EXPIRY,
)
from .live import LiveConfig, LiveEvent, LiveToolCall, LiveToolResponse
from .meter import UsageMeter
from .openai import _decode_arguments, _openai_parameters
from .utils import resample_16k_to_24k

_LOGGER = logging.getLogger(__name__)
_LIVE_URL = "wss://api.openai.com/v1/live/sessions"
_START_TIMEOUT = 10
_FINAL_USAGE_TIMEOUT = 2
_FINAL_MEDIA_BUDGET = 1024 * 1024  # Encoded media bytes plus per-event overhead.
_MEDIA_EVENTS = {
    "session.output_audio.delta", "session.input_transcript.delta", "session.output_transcript.delta"
}
# shortcut: Live has no end-of-speech event; replace this gap if OpenAI adds one.
_REPLY_GAP = 1.2
_DELEGATED_REPLY_GAP = 3.0
_SILENCE_INTERVAL = 0.1
_SILENCE = base64.b64encode(bytes(4800)).decode("ascii")  # 100 ms of 24 kHz PCM16
_HISTORY_SCOPES = 32
_HISTORY_TURNS = 8
_HISTORY_MESSAGE_BYTES = 480
_BACKEND_INSTRUCTIONS = (
    "You support a Home Assistant voice conversation. Use the available Home "
    "Assistant tools for device status and actions. Ask for clarification when "
    "needed and report success only after a tool confirms it. Return concise "
    "facts or the next question for the voice assistant to communicate."
)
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


class OpenAILiveClient:
    """Create on-demand sessions, sharing bounded, in-memory transcript history."""

    def __init__(
        self, http_session: ClientSession, settings: dict[str, Any], meter: UsageMeter
    ) -> None:
        self._http_session = http_session
        self.settings = settings
        self.meter = meter
        self._unloaded = False
        self._expiry = settings.get(CONF_LIVE_CONTEXT_EXPIRY, OPENAI_LIVE_CONTEXT_EXPIRY)
        self._history: OrderedDict[
            tuple[str, str, str | None], tuple[deque, asyncio.TimerHandle]
        ] = OrderedDict()

    @asynccontextmanager
    async def connect(self, config: LiveConfig) -> AsyncIterator[OpenAILiveSession]:
        """Start the Live protocol and gracefully finalize voice usage on exit."""
        if self._unloaded:
            raise OpenAILiveError("GPT Live entry was unloaded")
        async with asyncio.timeout(_START_TIMEOUT):
            ws = await self._http_session.ws_connect(
                _LIVE_URL,
                headers={"Authorization": f"Bearer {self.settings[CONF_API_KEY]}"},
                timeout=ClientWSTimeout(ws_close=0.5),
                heartbeat=15,
            )
        session = OpenAILiveSession(ws, self.meter)
        try:
            if self._unloaded:
                raise OpenAILiveError("GPT Live entry was unloaded during startup")
            history = self._history.get(config.history_key) if config.history_key else None
            messages = [message for turn in history[0] for message in turn] if history else []
            async with asyncio.timeout(_START_TIMEOUT):
                await session.start(config, self.settings, messages)
            if self._unloaded:
                raise OpenAILiveError("GPT Live entry was unloaded during startup")
            yield session
        finally:
            try:
                await session.close()
            finally:
                if session.completed and config.history_key and not self._unloaded:
                    self._remember(config.history_key, session)

    def _remember(self, key: tuple[str, str, str | None], session: OpenAILiveSession) -> None:
        if not self._expiry:
            return
        turn = []
        for role, parts in (("user", session.user_text), ("assistant", session.assistant_text)):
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

    def unload(self) -> None:
        """Stop admitting new sessions and drop transcript text and timers."""
        self._unloaded = True
        for key in tuple(self._history):
            self._forget(key)


class OpenAILiveSession:
    """Normalize native Live audio and delegated tools for Assist."""

    def __init__(self, ws: ClientWebSocketResponse, meter: UsageMeter) -> None:
        self._ws = ws
        self._meter = meter
        self._started = False
        self._start_attempted = False
        self._finalized = False
        self._close_deadline: float | None = None
        self._tail_truncated = False
        self._confirmed_usage = False
        self._voice_seconds: int | None = None
        self._web_search_calls: set[str] = set()
        self._tool_calls: dict[str | None, dict[str, LiveToolCall]] = {}
        self._seen_calls: set[str] = set()
        self._finished_responses: set[str] = set()
        self._response_delegations: dict[str, str | None] = {}
        self._active_delegations: set[str | None] = set()
        self._transcribe_output = False
        self._partial_audio = b""
        self._silence_task: asyncio.Task | None = None
        self._reply_timeout: asyncio.Timeout | None = None
        self._has_audio = False
        self._awaiting_spoken_result = False
        self._reply_activity = 0.0
        self.completed = False
        self.user_text: list[str] = []
        self.assistant_text: list[str] = []

    @property
    def is_open(self) -> bool:
        return not self._finalized and not self._ws.closed

    async def start(
        self, config: LiveConfig, settings: dict[str, Any], messages: list[dict[str, Any]]
    ) -> None:
        self._transcribe_output = config.transcribe_output
        web_search = settings.get(CONF_LIVE_WEB_SEARCH, False)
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
        instructions = (
            f"{config.system_instruction}\n\n"
            "Delegate Home Assistant actions, state lookups, and requests to end or "
            "continue listening to the backend. Let the backend use its tools; wait for "
            "its result before reporting an outcome. Keep quiet until there is a request "
            "and avoid spoken progress acknowledgments or filler."
        )
        if any(tool.name == "keep_listening" for tool in config.tools):
            instructions += (
                " When you need the caller to answer a question, delegate opening "
                "the follow-up listening turn before asking the question."
            )
        if web_search:
            instructions += " Delegate requests that need up-to-date web information."
        responses = {
            "model": settings.get(CONF_LIVE_BACKEND_MODEL) or OPENAI_LIVE_BACKEND_MODEL,
            "instructions": "\n\n".join(filter(None, (
                _BACKEND_INSTRUCTIONS,
                config.backend_context,
                settings.get(CONF_LIVE_BACKEND_INSTRUCTIONS),
            ))),
            "tools": tools,
            "tool_choice": "auto",
            "parallel_tool_calls": False,
        }
        if effort := settings.get(CONF_LIVE_REASONING_EFFORT):
            responses["reasoning"] = {"effort": effort}
        self._meter.reserve_live_start()
        self._start_attempted = True
        await self._send("session.start", session={
            "model": config.model,
            "instructions": instructions,
            "input": messages,
            "store": False,
            "audio": {"format": {"type": "audio/pcm", "rate": 24000}, "output": {"voice": config.voice}},
            "speech_eagerness": settings.get(CONF_LIVE_SPEECH_EAGERNESS, "medium"),
            "delegation": {"type": "responses", "responses": responses},
        })
        event = await self._receive()
        if event["type"] != "session.started":
            raise OpenAILiveError(f"Expected session.started, got {event['type']}")
        self._started = True

    async def send_audio(self, audio: bytes) -> None:
        audio = self._partial_audio + audio
        aligned = len(audio) - len(audio) % 4
        self._partial_audio = audio[aligned:]
        if aligned:
            await self._send("session.input_audio.append", audio=base64.b64encode(
                resample_16k_to_24k(audio[:aligned])
            ).decode("ascii"))

    async def end_audio(self) -> None:
        """Keep the Live timeline advancing after Assist stops forwarding its mic."""
        if len(self._partial_audio) >= 2:
            await self.send_audio(b"\x00\x00")
        if self._silence_task is None:
            self._silence_task = asyncio.create_task(self._send_silence())
        self._reply_activity = asyncio.get_running_loop().time()
        self._schedule_reply_gap()

    async def _send_silence(self) -> None:
        try:
            while self.is_open:
                await self._send("session.input_audio.append", audio=_SILENCE)
                await asyncio.sleep(_SILENCE_INTERVAL)
        except Exception:
            _LOGGER.debug("Could not keep the GPT-Live audio timeline advancing", exc_info=True)
            await self._ws.close()

    async def send_text(self, text: str) -> None:
        self.user_text.append(text)
        await self._send("response.item.create", item=_message("user", text))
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

    def _schedule_reply_gap(self) -> None:
        if self._reply_timeout is None:
            return
        done_enough = self._silence_task and self._has_audio and not self._active_delegations
        gap = _DELEGATED_REPLY_GAP if self._awaiting_spoken_result else _REPLY_GAP
        self._reply_timeout.reschedule(
            self._reply_activity + gap if done_enough else None
        )

    async def receive(self) -> AsyncIterator[LiveEvent]:
        """Keep reading until the spoken reply trails off and delegation is idle."""
        while self.is_open:
            try:
                # Scope the timeout to the socket read: consumers can pause
                # this generator while running tools or buffering playback.
                async with asyncio.timeout(None) as self._reply_timeout:
                    self._schedule_reply_gap()
                    event = await self._receive()
            except TimeoutError:
                tail = await self._finish()
                if not self._finalized:
                    # A lost close acknowledgement must not leave the
                    # transport running while the audio consumer is stalled.
                    await self._ws.close()
                for trailing in tail:
                    yield trailing
                self.completed = not self._tail_truncated
                yield LiveEvent(turn_complete=True)
                return
            finally:
                self._reply_timeout = None

            event_type = event["type"]
            if event_type != "session.usage.updated":
                self._reply_activity = asyncio.get_running_loop().time()
            if media := self._media_event(event):
                yield media
            elif event_type == "session.delegation.created":
                delegation = event["delegation"]
                self._active_delegations.add(delegation["id"])
                if response_id := delegation.get("response_id"):
                    self._response_delegations[response_id] = delegation["id"]
            elif event_type == "response.event":
                if calls := self._response_event(event):
                    yield LiveEvent(tool_calls=calls)
            elif event_type == "session.closed":
                self._track_voice(event)
                raise OpenAILiveError(f"GPT-Live session ended: {event['reason']}")
            elif event_type == "session.usage.updated":
                self._track_voice(event)

    def _media_event(self, event: dict[str, Any]) -> LiveEvent | None:
        if event["type"] == "session.output_audio.delta":
            audio = base64.b64decode(event["delta"], validate=True)
            if audio:
                self._has_audio = True
                self._awaiting_spoken_result = False
            return LiveEvent(audio=audio)
        if event["type"] == "session.input_transcript.delta":
            self.user_text.append(event["delta"])
            return LiveEvent(input_transcript=event["delta"])
        if event["type"] == "session.output_transcript.delta":
            self.assistant_text.append(event["delta"])
            if self._transcribe_output:
                return LiveEvent(output_transcript=event["delta"])
        return None

    def _response_event(self, envelope: dict[str, Any], *, closing: bool = False) -> list[LiveToolCall]:
        event = envelope["event"]
        event_type = event["type"]
        response_id = event.get("response", {}).get("id")
        delegation_id = envelope.get("delegation_id") or self._response_delegations.get(response_id)
        if delegation_id is None and len(self._active_delegations) == 1:
            delegation_id = next(iter(self._active_delegations))
        if event_type == "response.created":
            self._response_delegations[event["response"]["id"]] = delegation_id
            self._active_delegations.add(delegation_id)
        elif event_type == "response.output_item.done":
            item = event["item"]
            if item["type"] == "web_search_call":
                self._web_search_calls.add(item["id"])
            elif not closing and item["type"] == "function_call" and item["call_id"] not in self._seen_calls:
                self._tool_calls.setdefault(delegation_id, {})[item["call_id"]] = LiveToolCall(
                    item["name"], item["call_id"], _decode_arguments(item["arguments"])
                )
        elif event_type in _TERMINAL_RESPONSES:
            response = event["response"]
            if response["id"] in self._finished_responses:
                return []
            self._finished_responses.add(response["id"])
            self._response_delegations.pop(response["id"], None)
            if event_type == "response.completed" or isinstance(response.get("usage"), dict):
                self._meter.record_live_backend(response)
            calls = self._tool_calls.pop(delegation_id, {})
            if not closing and event_type == "response.completed" and calls:
                self._seen_calls.update(calls)
                return list(calls.values())
            self._active_delegations.discard(delegation_id)
            # The audio heard so far could have been only an acknowledgment.
            # Allow time for Live to begin speaking the backend's final result.
            self._awaiting_spoken_result = True
        return []

    def _track_voice(self, event: dict[str, Any]) -> None:
        seconds = event.get("usage", {}).get("seconds")
        if type(seconds) is int and seconds >= 0:
            self._voice_seconds = seconds
            self._confirmed_usage = event["type"] == "session.closed"
        self._finalized = event["type"] == "session.closed"

    async def _finish(self, *, collect_media: bool = True) -> list[LiveEvent]:
        """Drain the socket without waiting for playback to take the final media."""
        if self._silence_task is not None:
            self._silence_task.cancel()
            await asyncio.gather(self._silence_task, return_exceptions=True)
        tail: list[LiveEvent] = []
        if not self._started or not self.is_open:
            return tail
        remaining_media = _FINAL_MEDIA_BUDGET
        try:
            if self._close_deadline is None:
                self._close_deadline = asyncio.get_running_loop().time() + _FINAL_USAGE_TIMEOUT
                async with asyncio.timeout_at(self._close_deadline):
                    await self._send("session.close")
            while not self._finalized and asyncio.get_running_loop().time() < self._close_deadline:
                async with asyncio.timeout_at(self._close_deadline):
                    event = await self._receive(ignore_error=True)
                if event["type"] in ("session.usage.updated", "session.closed"):
                    self._track_voice(event)
                elif event["type"] == "response.event":
                    self._response_event(event, closing=True)
                elif collect_media and event["type"] in _MEDIA_EVENTS:
                    remaining_media -= 128 + len(event["delta"].encode())
                    if remaining_media < 0:
                        # shortcut: cap the buffered tail; revisit if normal finalization reaches it.
                        _LOGGER.warning("GPT-Live final media exceeded the buffer limit")
                        self._tail_truncated = True
                        collect_media = False
                    elif media := self._media_event(event):
                        tail.append(media)
        except (TimeoutError, OpenAILiveError, OSError):
            _LOGGER.debug("GPT-Live did not confirm session finalization", exc_info=True)
        return tail

    async def close(self) -> None:
        """Finalize interrupted turns too, without retaining media nobody played."""
        try:
            await self._finish(collect_media=False)
        finally:
            try:
                await self._ws.close()
            finally:
                if self._start_attempted:
                    self._meter.record_live_session(
                        self._voice_seconds, self._confirmed_usage,
                        len(self._seen_calls), len(self._web_search_calls),
                    )

    async def _send(self, event_type: str, **fields: Any) -> None:
        await self._ws.send_json({"type": event_type, **fields})

    async def _receive(self, *, ignore_error: bool = False) -> dict[str, Any]:
        message = await self._ws.receive()
        if message.type != WSMsgType.TEXT:
            raise OpenAILiveError(f"GPT-Live WebSocket stopped: {message.type.name}")
        event = json.loads(message.data)
        if event["type"] == "error" and not ignore_error:
            error = event["error"]
            raise OpenAILiveError(str(error.get("message") or error.get("code") or "Live API error"))
        return event

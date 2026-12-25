"""QwenCloud Omni Realtime WebSocket adapter for the shared live pipeline.

Protocol: https://docs.qwencloud.com/api-reference/real-time-multimodal/client-events
Audio is raw mono PCM16: 16 kHz input, 24 kHz output.

The same adapter serves the international QwenCloud endpoint and the China
mainland endpoint; they differ only in the WebSocket URL.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
from collections.abc import AsyncIterator
import json
import logging
import re
from time import monotonic
from typing import Any
from uuid import uuid4

from aiohttp import ClientSession, ClientWebSocketResponse, WSMsgType

from .const import (
    CONF_FLOOR,
    DEFAULT_SILENCE_FLOOR,
    QWEN_REALTIME_URL,
    qwen_supports_tools,
)
from .live import LiveConfig, LiveEvent, LiveToolCall, LiveToolResponse
from .meter import Tracker


class QwenRealtimeError(Exception):
    """A Qwen protocol, connection, or model error."""


class QwenRealtimeClient:
    """Create configured sessions using Home Assistant's HTTP session."""

    def __init__(
        self,
        session: ClientSession,
        api_key: str,
        url: str = QWEN_REALTIME_URL,
    ) -> None:
        self._session = session
        self._api_key = api_key
        self._url = url

    def connect(self, config: LiveConfig) -> _QwenConnect:
        if not qwen_supports_tools(config.model):
            raise QwenRealtimeError(
                "Unsupported Qwen model: select a function-calling Omni Realtime model"
            )
        connection = _QwenConnect(self._session, self._api_key, self._url, config)
        connection.diagnose = getattr(self, "diagnose", False)
        return connection


class _QwenConnect:
    def __init__(
        self,
        http_session: ClientSession,
        api_key: str,
        url: str,
        config: LiveConfig,
    ) -> None:
        self._http_session = http_session
        self._api_key = api_key
        self._url = url
        self._config = config
        self._session: QwenRealtimeSession | None = None

    async def __aenter__(self) -> QwenRealtimeSession:
        websocket = await self._http_session.ws_connect(
            self._url,
            params={"model": self._config.model},
            headers={"Authorization": f"Bearer {self._api_key}"},
            heartbeat=20,
        )
        self._session = QwenRealtimeSession(websocket)
        self._session.diagnose = getattr(self, "diagnose", False)
        try:
            async with asyncio.timeout(15):
                await self._session.async_configure(self._config)
        except BaseException:
            await self._session.async_close()
            raise
        return self._session

    async def __aexit__(self, *_exc: Any) -> None:
        if self._session is not None:
            await self._session.async_close()


class QwenRealtimeSession(Tracker):
    """Translate Qwen events without exposing its protocol to the pipeline."""

    def __init__(self, websocket: ClientWebSocketResponse) -> None:
        self._ws = websocket
        self._support_barge_in = False
        self._transcribe_output = True
        self._done: set[str] = set()
        self._calls: set[str] = set()
        self._sent: set[str] = set()
        self._audio = False
        self._spoken = ""
        self._spoken_at = 0.0
        self._active_samples = 0
        self._rounds = 0

    @property
    def is_open(self) -> bool:
        return not self._ws.closed

    async def async_configure(self, config: LiveConfig) -> None:
        self._support_barge_in = config.support_barge_in
        self._transcribe_output = config.transcribe_output
        if not qwen_supports_tools(config.model):
            raise QwenRealtimeError(
                "Unsupported Qwen model: select a function-calling Omni Realtime model"
            )
        settings: dict[str, Any] = {
            "modalities": ["text", "audio"],
            "instructions": config.system_instruction,
            "input_audio_transcription": {"model": "qwen3-asr-flash-realtime"},
            "turn_detection": {
                "type": "semantic_vad",
                "threshold": 0.5,
                "silence_duration_ms": 800,
            }
            if config.support_barge_in
            else None,
        }
        if config.model.startswith("qwen3.8-"):
            settings["audio"] = {
                "input": {
                    "format": {
                        "type": "pcm",
                        "sample_rate": 16000,
                        "sample_format": "s16le",
                        "channels": 1,
                        "packing": "interleaved",
                        "channel_layout": "mono",
                    }
                },
                "output": {
                    "voice": config.voice,
                    "format": {"type": "pcm", "sample_rate": 24000},
                },
            }
        else:
            settings.update(
                voice=config.voice, input_audio_format="pcm", output_audio_format="pcm"
            )
        if config.tools:
            settings["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        **(
                            {"parameters": _parameters(tool.parameters)}
                            if tool.parameters
                            else {}
                        ),
                    },
                }
                for tool in config.tools
            ]
        if getattr(self, "diagnose", False):
            logging.getLogger(__name__).info(
                "Qwen session: instruction_chars=%d tools=%d tools_json_chars=%d",
                len(config.system_instruction),
                len(config.tools),
                len(
                    json.dumps(
                        settings.get("tools", []),
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                ),
            )
        await self._send({"type": "session.update", "session": settings})
        while True:
            event = await self._receive_event()
            if event.get("type") == "session.updated":
                return
            if event.get("type") == "error":
                raise _error(event)

    async def send_audio(self, audio: bytes) -> None:
        self.voice_turn = True
        self.ensure_budget()
        if not self._support_barge_in and self.meter is not None:
            self._audio = True
            if self._active_samples < 160:
                threshold = self.meter.c.get(CONF_FLOOR, DEFAULT_SILENCE_FLOOR)
                self._active_samples += sum(
                    abs(v) >= threshold
                    for v in memoryview(audio[: len(audio) // 2 * 2]).cast("h")
                )
        # The shared STT stage already supplies 16 kHz PCM. Do not resample it.
        await self._send(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(audio).decode("ascii"),
            }
        )

    async def end_audio(self) -> bool | None:
        if not self._support_barge_in:
            if self.meter is not None:
                # Drop near-silent captures so background noise does not
                # trigger a paid response.
                if not self._audio:
                    return False
                self._audio = False
                active = self._active_samples
                self._active_samples = 0
                if active < 160:
                    return False
            self.ensure_budget()
            await self._send({"type": "input_audio_buffer.commit"})
            self.begin()
            await self._send({"type": "response.create"})
        return None

    async def send_text(self, text: str) -> None:
        self.voice_turn = False
        self.ensure_budget()
        await self._send(
            {
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": text}],
                },
            }
        )
        self.begin()
        await self._send({"type": "response.create"})

    async def send_tool_responses(self, responses: list[LiveToolResponse]) -> None:
        responses = list(
            {x.call_id: x for x in responses if x.call_id not in self._sent}.values()
        )
        if responses:
            self.ensure_budget()
        for result in responses:
            if not result.call_id:
                raise QwenRealtimeError("Qwen tool response has no call ID")
            self._sent.add(result.call_id)
            await self._send(
                {
                    "type": "conversation.item.create",
                    "item": {
                        "type": "function_call_output",
                        "call_id": result.call_id,
                        "output": json.dumps(
                            result.response, ensure_ascii=False, separators=(",", ":")
                        ),
                    },
                }
            )
        if responses:
            self.begin()
            await self._send({"type": "response.create"})

    async def receive(self) -> AsyncIterator[LiveEvent]:
        self._rounds = 0
        deferred = None
        has_transcript = False
        pending: dict[str, LiveToolCall] = {}
        interruptions = 0
        interrupted = False
        transcript_streamed = False
        while True:
            event = await self._receive_event()
            kind = event.get("type")
            if kind != "response.done" and event.get("response_id") in self._done:
                continue
            if kind == "response.done":
                rid = event.get("response", {}).get("id") or event.get("event_id")
                if rid:
                    if rid in self._done:
                        continue
                    self._done.add(rid)
            self.observe(event)
            if (
                kind == "error"
                or kind == "conversation.item.input_audio_transcription.failed"
            ):
                raise _error(event)
            if (
                kind
                in ("response.audio_transcript.delta", "response.audio_transcript.done")
                and not interrupted
            ):
                if kind.endswith(".done") and event.get("transcript"):
                    self._spoken = event["transcript"][-256:]
                elif kind.endswith(".delta"):
                    self._spoken = (self._spoken + event.get("delta", ""))[-256:]
                self._spoken_at = monotonic()
            if kind == "response.created":
                interrupted = False
                transcript_streamed = False
            elif kind == "response.audio.delta" and not interrupted:
                try:
                    audio = base64.b64decode(event.get("delta", ""), validate=True)
                except (ValueError, binascii.Error) as exc:
                    raise QwenRealtimeError("Invalid Qwen response audio") from exc
                if audio:
                    yield LiveEvent(audio=audio)
            elif kind == "response.text.delta" and not interrupted:
                yield LiveEvent(text=event.get("delta", ""))
            elif (
                kind == "response.audio_transcript.delta"
                and not interrupted
                and self._transcribe_output
            ):
                transcript_streamed = True
                yield LiveEvent(output_transcript=event.get("delta", ""))
            elif (
                kind == "response.audio_transcript.done"
                and not interrupted
                and self._transcribe_output
                and not transcript_streamed
            ):
                yield LiveEvent(output_transcript=event.get("transcript", ""))
            elif kind == "conversation.item.input_audio_transcription.completed":
                if transcript := event.get("transcript"):
                    # Exact recent long playback echoes only. Short interruptions stay valid.
                    normalized = re.sub(r"[\W_]+", "", transcript).casefold()
                    if (
                        len(normalized) >= 8
                        and monotonic() - self._spoken_at < 2
                        and normalized
                        == re.sub(r"[\W_]+", "", self._spoken).casefold()
                    ):
                        yield LiveEvent(no_speech=True)
                        return
                    has_transcript = True
                    yield LiveEvent(input_transcript=transcript)
                    if deferred:
                        yield LiveEvent(tool_calls=deferred)
                        deferred = None
            elif kind == "input_audio_buffer.speech_started" and self._support_barge_in:
                pending.clear()
                deferred = None
                interruptions += 1
                if interruptions > 6:
                    raise QwenRealtimeError("Too many speech starts in one pipeline")
                has_transcript = False
                if not interrupted:
                    interrupted = True
                    yield LiveEvent(interrupted=True, user_activity_started=True)
            elif kind == "input_audio_buffer.speech_stopped" and self._support_barge_in:
                yield LiveEvent(user_activity_stopped=True)
            elif kind == "response.function_call_arguments.done":
                call = _tool_call(event)
                pending[call.call_id] = call
            elif (
                kind == "response.output_item.done"
                and event.get("item", {}).get("type") == "function_call"
            ):
                call = _tool_call(event["item"])
                pending[call.call_id] = call
            elif kind == "response.done":
                response = event.get("response", {})
                status = response.get("status")
                if status == "cancelled" and self._support_barge_in:
                    pending.clear()
                    if not interrupted:
                        interrupted = True
                        yield LiveEvent(interrupted=True)
                    continue
                if status not in (None, "completed"):
                    raise QwenRealtimeError(
                        str(response.get("status_details") or f"Qwen response {status}")
                    )
                if interrupted:
                    pending.clear()
                    continue
                for item in response.get("output", []):
                    if item.get("type") == "function_call":
                        call = _tool_call(item)
                        pending[call.call_id] = call
                if pending:
                    calls = [v for k, v in pending.items() if k not in self._calls]
                    self._calls.update(pending)
                    if not calls:
                        pending.clear()
                        continue
                    self._rounds += 1
                    if self._rounds > 6:
                        raise QwenRealtimeError("Tool round limit")
                    pending.clear()
                    if getattr(self, "voice_turn", False) and not has_transcript:
                        deferred = calls
                    else:
                        yield LiveEvent(tool_calls=calls)
                else:
                    yield LiveEvent(turn_complete=True)

    async def async_close(self) -> None:
        if not self._ws.closed:
            await self._ws.close()

    async def _send(self, event: dict[str, Any]) -> None:
        if event.get("type") == "response.create":
            self.ensure_budget()
        await self._ws.send_json({"event_id": f"event_{uuid4().hex}", **event})

    async def _receive_event(self) -> dict[str, Any]:
        message = await self._ws.receive()
        if message.type == WSMsgType.TEXT:
            try:
                event = json.loads(message.data)
            except (TypeError, json.JSONDecodeError) as exc:
                raise QwenRealtimeError("Invalid Qwen event JSON") from exc
            if isinstance(event, dict):
                return event
            raise QwenRealtimeError("Invalid Qwen event object")
        if message.type == WSMsgType.ERROR:
            raise QwenRealtimeError(
                "Qwen WebSocket transport error"
            ) from self._ws.exception()
        raise QwenRealtimeError(
            f"Qwen Realtime connection closed or unexpected message ({message.type})"
        )


def _parameters(schema: dict[str, Any]) -> dict[str, Any]:
    """Represent HA's top-level schema unions as a function parameter object.

    As in the OpenAI adapter, HA remains responsible for validating the selected
    tool's complete schema when executing the call.
    """
    combinators = ("oneOf", "anyOf", "allOf")
    result = {
        key: value
        for key, value in schema.items()
        if key not in (*combinators, "enum", "const", "not")
    }
    properties = dict(result.get("properties", {}))
    required = set(result.get("required", ()))
    for keyword in combinators:
        for branch in schema.get(keyword, ()):
            if not isinstance(branch, dict):
                continue
            properties.update(branch.get("properties", {}))
            if keyword == "allOf":
                required.update(branch.get("required", ()))
    result.update(type="object", properties=properties)
    if required:
        result["required"] = sorted(required)
    else:
        result.pop("required", None)
    return result


def _tool_call(item: dict[str, Any]) -> LiveToolCall:
    try:
        arguments = json.loads(item.get("arguments") or "{}")
    except (TypeError, json.JSONDecodeError) as exc:
        raise QwenRealtimeError("Invalid Qwen tool arguments") from exc
    if (
        not isinstance(arguments, dict)
        or not item.get("call_id")
        or not item.get("name")
    ):
        raise QwenRealtimeError("Invalid Qwen function call")
    return LiveToolCall(name=item["name"], call_id=item["call_id"], arguments=arguments)


def _error(event: dict[str, Any]) -> QwenRealtimeError:
    error = event.get("error", {})
    return QwenRealtimeError(
        str(error.get("message") or error.get("code") or "Qwen Realtime request failed")
    )

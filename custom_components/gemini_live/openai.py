"""OpenAI Realtime adapter for the provider-neutral live contract."""

from __future__ import annotations

import asyncio
import base64
from collections.abc import AsyncIterator
import json
import logging
from typing import Any
from urllib.parse import urlsplit

from aiohttp import ClientSession, ClientWebSocketResponse, WSMsgType

from .live import LiveConfig, LiveEvent, LiveToolCall, LiveToolResponse
from .utils import resample_16k_to_24k

_REALTIME_URL = "wss://api.openai.com/v1/realtime"
_TRANSCRIPTION_MODEL = "gpt-live-transcribe"
_TOP_LEVEL_SCHEMA_COMBINATORS = ("oneOf", "anyOf", "allOf")
_OUTPUT_SAMPLE_RATE = 24000
_UPGRADE_TIMEOUT = 15
_CONFIGURE_TIMEOUT = 15
_HANDLED_EVENT_TYPES = frozenset(
    {
        "error",
        "response.output_audio.delta",
        "response.output_audio_transcript.delta",
        "response.done",
        "input_audio_buffer.speech_started",
        "input_audio_buffer.speech_stopped",
        "conversation.item.input_audio_transcription.completed",
    }
)

_LOGGER = logging.getLogger(__name__)


class RealtimeEndpointError(ValueError):
    """A custom realtime endpoint or its credentials are unusable."""


class OpenAIRealtimeError(Exception):
    """An error event returned by the OpenAI Realtime API.

    ``stage`` names the phase that failed so callers can tell a transport
    upgrade, a rejected session update and a streaming error apart.
    """

    def __init__(
        self,
        message: str,
        *,
        stage: str = "stream",
        code: Any = None,
        param: Any = None,
    ) -> None:
        super().__init__(message)
        self.stage = stage
        self.code = code
        self.param = param


def resolve_realtime_endpoint(endpoint: str | None) -> str | None:
    """Return a validated custom endpoint, or ``None`` for the cloud URL.

    The value is the complete WebSocket URL the adapter connects to. It is
    only normalized and checked, never rewritten, so a destination cannot pick
    up the cloud API key or an invented path.
    """
    if endpoint is None:
        return None
    value = endpoint.strip()
    if not value:
        return None
    if any(character.isspace() or ord(character) < 32 for character in value):
        raise RealtimeEndpointError("The realtime endpoint must not contain whitespace")
    parts = urlsplit(value)
    if parts.scheme not in {"ws", "wss"}:
        raise RealtimeEndpointError(
            "The realtime endpoint must start with ws:// or wss://"
        )
    if not parts.hostname:
        raise RealtimeEndpointError("The realtime endpoint must include a host")
    if parts.username or parts.password:
        raise RealtimeEndpointError(
            "The realtime endpoint must not embed credentials"
        )
    if parts.query or parts.fragment:
        raise RealtimeEndpointError(
            "The realtime endpoint must not include a query or fragment"
        )
    try:
        port = parts.port
    except ValueError as err:
        raise RealtimeEndpointError(
            "The realtime endpoint has an invalid port"
        ) from err
    if port is not None and not 0 < port < 65536:
        raise RealtimeEndpointError("The realtime endpoint has an invalid port")
    return value


def validate_endpoint_settings(
    *, endpoint: str | None, api_key: str | None, bearer_token: str | None
) -> dict[str, str]:
    """Return field-keyed errors for an endpoint and its credentials.

    A custom endpoint may be anonymous or use its own bearer token; it never
    falls back to the cloud API key. The cloud endpoint requires that key and
    does not accept a custom bearer.
    """
    errors: dict[str, str] = {}
    try:
        resolved = resolve_realtime_endpoint(endpoint)
    except RealtimeEndpointError:
        errors["base_url"] = "invalid_endpoint"
        return errors
    token = (bearer_token or "").strip()
    key = (api_key or "").strip()
    if resolved is None:
        if token:
            errors["bearer_token"] = "bearer_requires_endpoint"
        elif not key:
            errors["api_key"] = "api_key_required"
    return errors


def _openai_parameters(schema: dict[str, Any]) -> dict[str, Any]:
    """Return a function parameter schema accepted by OpenAI Realtime.

    Home Assistant can generate a union of object schemas for an Assist tool.
    OpenAI rejects schema combinators at the root of function parameters, so
    expose the union of their properties as one object instead. Validation still
    happens in Home Assistant when the tool is called.
    """
    parameters = {
        key: value
        for key, value in schema.items()
        if key not in (*_TOP_LEVEL_SCHEMA_COMBINATORS, "enum", "const", "not")
    }
    properties = dict(parameters.get("properties", {}))
    required = set(parameters.get("required", ()))

    for keyword in _TOP_LEVEL_SCHEMA_COMBINATORS:
        for subschema in schema.get(keyword, ()):
            if not isinstance(subschema, dict):
                continue
            properties.update(subschema.get("properties", {}))
            if keyword == "allOf":
                required.update(subschema.get("required", ()))

    parameters["type"] = "object"
    parameters["properties"] = properties
    if required:
        parameters["required"] = sorted(required)
    else:
        parameters.pop("required", None)
    return parameters


class OpenAIRealtimeClient:
    """Create normalized sessions backed by an OpenAI Realtime WebSocket."""

    def __init__(
        self,
        session: ClientSession,
        api_key: str | None = None,
        *,
        base_url: str | None = None,
        bearer_token: str | None = None,
    ) -> None:
        """Create the adapter.

        ``base_url`` repoints the WebSocket at a server that implements the
        same realtime protocol, such as a local MLX or llama.cpp bridge.
        ``bearer_token`` replaces the API key in the Authorization header, and
        an empty token sends no Authorization header at all so unauthenticated
        local servers work.
        """
        self._session = session
        endpoint = resolve_realtime_endpoint(base_url)
        token = (bearer_token or "").strip()
        key = (api_key or "").strip()
        if endpoint is None:
            if token:
                raise RealtimeEndpointError(
                    "A bearer token requires a custom realtime endpoint"
                )
            if not key:
                raise RealtimeEndpointError(
                    "The OpenAI Realtime cloud endpoint requires an API key"
                )
            # Only the cloud key authorizes the cloud destination.
            self._api_key = key
            self._url = _REALTIME_URL
        else:
            # A custom destination never inherits the cloud API key.
            self._api_key = token
            self._url = endpoint

    def connect(self, config: LiveConfig) -> _OpenAIConnect:
        return _OpenAIConnect(self._session, self._api_key, config, self._url)


class _OpenAIConnect:
    def __init__(
        self,
        http_session: ClientSession,
        api_key: str,
        config: LiveConfig,
        url: str = _REALTIME_URL,
    ) -> None:
        self._http_session = http_session
        self._api_key = api_key
        self._config = config
        self._url = url
        self._session: OpenAIRealtimeSession | None = None

    async def __aenter__(self) -> OpenAIRealtimeSession:
        try:
            async with asyncio.timeout(_UPGRADE_TIMEOUT):
                websocket = await self._http_session.ws_connect(
                    self._url,
                    params=(
                        {"model": self._config.model}
                        if self._config.model
                        else None
                    ),
                    headers=(
                        {"Authorization": f"Bearer {self._api_key}"}
                        if self._api_key
                        else None
                    ),
                    heartbeat=20,
                )
        except TimeoutError as err:
            raise OpenAIRealtimeError(
                f"Realtime upgrade timed out after {_UPGRADE_TIMEOUT:g}s",
                stage="upgrade",
            ) from err
        self._session = OpenAIRealtimeSession(
            websocket,
            support_barge_in=self._config.support_barge_in,
        )
        try:
            async with asyncio.timeout(_CONFIGURE_TIMEOUT):
                await self._session.async_configure(self._config)
        except TimeoutError as err:
            await self._session.async_close()
            raise OpenAIRealtimeError(
                "Realtime configure timed out after "
                f"{_CONFIGURE_TIMEOUT:g}s waiting for session.updated",
                stage="configure",
            ) from err
        except BaseException:
            await self._session.async_close()
            raise
        return self._session

    async def __aexit__(self, *_exc: Any) -> None:
        if self._session is not None:
            await self._session.async_close()


class OpenAIRealtimeSession:
    """Translate OpenAI client/server events to the neutral contract."""

    def __init__(
        self,
        websocket: ClientWebSocketResponse,
        support_barge_in: bool = False,
    ) -> None:
        self._ws = websocket
        self._support_barge_in = support_barge_in
        self._transcribe_output = False
        self._tool_calls_seen: set[str] = set()
        self._unseen_event_types: set[str] = set()

    @property
    def is_open(self) -> bool:
        return not self._ws.closed

    def _check_echoed_audio(self, event: dict[str, Any]) -> None:
        """Fail only on an explicit contradictory audio echo.

        A missing echo says nothing about support, so only a present, numeric
        output rate that is not the 24 kHz this adapter assumes is an error.
        """
        session = event.get("session")
        if not isinstance(session, dict):
            return
        audio = session.get("audio")
        if not isinstance(audio, dict):
            return
        output = audio.get("output")
        if not isinstance(output, dict):
            return
        audio_format = output.get("format")
        if not isinstance(audio_format, dict):
            return
        rate = audio_format.get("rate")
        if isinstance(rate, int) and rate != _OUTPUT_SAMPLE_RATE:
            raise OpenAIRealtimeError(
                f"Realtime server echoed a {rate} Hz output format; "
                f"this adapter assumes {_OUTPUT_SAMPLE_RATE} Hz PCM",
                stage="configure",
            )

    async def async_configure(self, config: LiveConfig) -> None:
        self._transcribe_output = config.transcribe_output
        tools = []
        for declaration in config.tools:
            tool: dict[str, Any] = {
                "type": "function",
                "name": declaration.name,
                "description": declaration.description,
            }
            if declaration.parameters:
                tool["parameters"] = _openai_parameters(declaration.parameters)
            tools.append(tool)

        if self._support_barge_in:
            # Server VAD owns turn detection and automatically creates a
            # replacement response when new speech interrupts the model.
            turn_detection: dict[str, Any] | None = {
                "type": "server_vad",
                "create_response": True,
                "interrupt_response": True,
                "prefix_padding_ms": 300,
                "silence_duration_ms": 500,
            }
        else:
            turn_detection = None

        await self._send({
            "type": "session.update",
            "session": {
                "type": "realtime",
                "model": config.model,
                "output_modalities": ["audio"],
                "instructions": config.system_instruction,
                "audio": {
                    "input": {
                        "format": {"type": "audio/pcm", "rate": 24000},
                        "turn_detection": turn_detection,
                        "transcription": {"model": _TRANSCRIPTION_MODEL},
                    },
                    "output": {
                        "format": {"type": "audio/pcm", "rate": 24000},
                        "voice": config.voice,
                    },
                },
                "tools": tools,
                "tool_choice": "auto",
            },
        })
        while True:
            event = await self._receive_event()
            event_type = event.get("type")
            if event_type == "session.updated":
                self._check_echoed_audio(event)
                return
            if event_type == "error":
                raise _error_from_event(event, stage="configure")

    async def send_audio(self, audio: bytes) -> None:
        await self._send({
            "type": "input_audio_buffer.append",
            "audio": base64.b64encode(resample_16k_to_24k(audio)).decode("ascii"),
        })

    async def end_audio(self) -> None:
        if self._support_barge_in:
            # Server VAD owns commits and response creation while barge-in is
            # enabled; the input stream simply stays open until it ends.
            return

        await self._send({"type": "input_audio_buffer.commit"})
        await self._send({"type": "response.create"})

    async def send_text(self, text: str) -> None:
        await self._send({
            "type": "conversation.item.create",
            "item": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": text}],
            },
        })
        await self._send({"type": "response.create"})

    async def send_tool_responses(self, responses: list[LiveToolResponse]) -> None:
        for result in responses:
            await self._send({
                "type": "conversation.item.create",
                "item": {
                    "type": "function_call_output",
                    "call_id": result.call_id,
                    "output": json.dumps(result.response, separators=(",", ":")),
                },
            })
        await self._send({"type": "response.create"})

    async def receive(self) -> AsyncIterator[LiveEvent]:
        interruption_active = False
        while True:
            event = await self._receive_event()
            event_type = event.get("type")
            if (
                event_type not in _HANDLED_EVENT_TYPES
                and event_type not in self._unseen_event_types
            ):
                self._unseen_event_types.add(event_type)
                _LOGGER.debug("Unhandled realtime event type: %s", event_type)
            if event_type == "error":
                raise _error_from_event(event)
            if event_type == "response.output_audio.delta":
                audio = base64.b64decode(event.get("delta", ""), validate=True)
                if audio and interruption_active:
                    interruption_active = False
                yield LiveEvent(audio=audio)
            elif event_type == "input_audio_buffer.speech_started":
                if self._support_barge_in and not interruption_active:
                    interruption_active = True
                    yield LiveEvent(
                        user_activity_started=True,
                        interrupted=True,
                    )
            elif event_type == "input_audio_buffer.speech_stopped":
                if self._support_barge_in:
                    yield LiveEvent(user_activity_stopped=True)
            elif (
                self._transcribe_output
                and event_type == "response.output_audio_transcript.delta"
            ):
                yield LiveEvent(output_transcript=event.get("delta", ""))
            elif event_type == "conversation.item.input_audio_transcription.completed":
                if transcript := event.get("transcript"):
                    yield LiveEvent(input_transcript=transcript)
            elif event_type == "response.done":
                response = event.get("response", {})
                status = response.get("status")
                if self._support_barge_in and status == "cancelled":
                    # Server VAD interrupted the current generation; a
                    # replacement response is created automatically.
                    yield LiveEvent(interrupted=True)
                    continue
                if status == "failed":
                    raise OpenAIRealtimeError(
                        str(
                            response.get("status_details")
                            or "Realtime response failed"
                        )
                    )
                calls = []
                has_function_calls = False
                for item in response.get("output", []):
                    if item.get("type") != "function_call":
                        continue
                    has_function_calls = True
                    call_id = item.get("call_id", "")
                    if call_id in self._tool_calls_seen:
                        continue
                    self._tool_calls_seen.add(call_id)
                    calls.append(LiveToolCall(
                        name=item.get("name", ""),
                        call_id=call_id,
                        arguments=_decode_arguments(item.get("arguments")),
                    ))
                if calls:
                    yield LiveEvent(tool_calls=calls)
                elif not has_function_calls:
                    yield LiveEvent(turn_complete=True)

    async def async_close(self) -> None:
        if not self._ws.closed:
            await self._ws.close()

    async def _send(self, event: dict[str, Any]) -> None:
        await self._ws.send_json(event)

    async def _receive_event(self) -> dict[str, Any]:
        message = await self._ws.receive()
        if message.type == WSMsgType.TEXT:
            return json.loads(message.data)
        if message.type in {WSMsgType.CLOSE, WSMsgType.CLOSED, WSMsgType.CLOSING}:
            raise OpenAIRealtimeError(
                "OpenAI Realtime connection closed",
                code=getattr(self._ws, "close_code", None),
            )
        if message.type == WSMsgType.ERROR:
            raise OpenAIRealtimeError(str(self._ws.exception()))
        raise OpenAIRealtimeError(f"Unexpected WebSocket message: {message.type}")


def _decode_arguments(value: Any) -> dict[str, Any]:
    try:
        decoded = json.loads(value or "{}")
    except (TypeError, json.JSONDecodeError):
        return {"json": str(value)}
    return decoded if isinstance(decoded, dict) else {"json": decoded}


def _error_from_event(
    event: dict[str, Any], *, stage: str = "stream"
) -> OpenAIRealtimeError:
    error = event.get("error", event)
    code = error.get("code") or error.get("type")
    param = error.get("param")
    message = str(
        error.get("message") or error.get("code") or "OpenAI Realtime error"
    )
    if code or param:
        # Bounded identifiers only; the server's free text is already above.
        message = f"{message} (code={code or 'unknown'}, param={param or 'unknown'})"
    return OpenAIRealtimeError(message, stage=stage, code=code, param=param)

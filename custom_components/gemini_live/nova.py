"""Amazon Nova Sonic over Bedrock's bidirectional event stream."""

from __future__ import annotations

import asyncio
import base64
import binascii
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager, suppress
import json
import logging
from time import monotonic
from typing import Any
from uuid import uuid4

from homeassistant.core import HomeAssistant

from .const import (
    CONF_AWS_ACCESS_KEY_ID,
    CONF_AWS_REGION,
    CONF_AWS_SECRET_ACCESS_KEY,
    CONF_AWS_SESSION_TOKEN,
)
from .live import LiveConfig, LiveEvent, LiveToolCall, LiveToolResponse

_LOGGER = logging.getLogger(__name__)
_SETUP_TIMEOUT = 15
_CLOSE_TIMEOUT = 2
# Reopen inactive streams and rotate them before Bedrock's stream time limit.
_IDLE_TIMEOUT = 20
_STREAM_MAX_AGE = 7 * 60
_SILENCE_INTERVAL = 0.032
_SILENCE_FRAME = bytes(1024)
_TEXT_CONFIGURATION = {"mediaType": "text/plain"}
_AUDIO_CONFIGURATION = {
    "mediaType": "audio/lpcm",
    "sampleSizeBits": 16,
    "channelCount": 1,
    "encoding": "base64",
    "audioType": "SPEECH",
}


class NovaBedrockError(Exception):
    """An Amazon Nova transport or protocol error."""


def _load_sdk() -> tuple[Any, ...]:
    """Import the streaming SDK on demand in Home Assistant's executor."""
    from aws_sdk_bedrock_runtime import (
        AsyncBedrockRuntimeClient,
        AsyncBedrockRuntimeConfig,
    )
    from aws_sdk_bedrock_runtime.models import (
        BidirectionalInputPayloadPart,
        InvokeModelWithBidirectionalStreamInputChunk,
        InvokeModelWithBidirectionalStreamOutputChunk,
    )
    from smithy_http.aio.crt import AWSCRTHTTPClient

    return (
        AsyncBedrockRuntimeClient,
        AsyncBedrockRuntimeConfig,
        AWSCRTHTTPClient,
        BidirectionalInputPayloadPart,
        InvokeModelWithBidirectionalStreamInputChunk,
        InvokeModelWithBidirectionalStreamOutputChunk,
    )


class NovaBedrockClient:
    """Create AWS-authenticated sessions for Amazon Nova Sonic."""

    def __init__(self, hass: HomeAssistant, settings: Mapping[str, Any]) -> None:
        self._hass = hass
        self._region = settings[CONF_AWS_REGION]
        self._access_key = settings[CONF_AWS_ACCESS_KEY_ID]
        self._secret_key = settings[CONF_AWS_SECRET_ACCESS_KEY]
        self._session_token = settings.get(CONF_AWS_SESSION_TOKEN) or None

    @asynccontextmanager
    async def connect(self, config: LiveConfig) -> AsyncIterator[NovaBedrockSession]:
        """Open and close a model stream using the official AWS event transport."""
        (
            client_type,
            config_type,
            transport_type,
            payload_type,
            input_chunk_type,
            output_chunk_type,
        ) = await self._hass.async_add_executor_job(_load_sdk)
        async with asyncio.timeout(_SETUP_TIMEOUT):
            aws_config = await config_type.resolve(
                region=self._region,
                transport=transport_type(),
                aws_access_key_id=self._access_key,
                aws_secret_access_key=self._secret_key,
                aws_session_token=self._session_token,
            )

        async with client_type(config=aws_config) as client:
            async with asyncio.timeout(_SETUP_TIMEOUT):
                stream = await client.invoke_model_with_bidirectional_stream(
                    model_id=config.model
                )
            output_ready: asyncio.Task | None = None

            async def send(payload: bytes) -> None:
                await stream.input_stream.send(
                    input_chunk_type(value=payload_type(bytes_=payload))
                )

            async def read() -> AsyncIterator[bytes]:
                nonlocal output_ready
                output_ready = asyncio.create_task(stream.await_output())
                _, output = await asyncio.shield(output_ready)
                if output is None:
                    raise NovaBedrockError("Bedrock did not open an output stream")
                async for event in output:
                    if not isinstance(event, output_chunk_type):
                        raise NovaBedrockError(
                            f"Unexpected Bedrock stream event: {type(event).__name__}"
                        )
                    if event.value.bytes_:
                        yield event.value.bytes_

            session = NovaBedrockSession(send, read(), config)
            try:
                async with asyncio.timeout(_SETUP_TIMEOUT):
                    await session.async_configure()
                yield session
            finally:
                with suppress(Exception):
                    async with asyncio.timeout(_CLOSE_TIMEOUT):
                        await session.async_close()
                try:
                    async with asyncio.timeout(_CLOSE_TIMEOUT):
                        await stream.input_stream.close()
                        await stream.close()
                except Exception:
                    _LOGGER.debug(
                        "Could not close the Bedrock event stream", exc_info=True
                    )
                finally:
                    if output_ready is not None:
                        output_ready.cancel()
                        await asyncio.gather(output_ready, return_exceptions=True)


class NovaBedrockSession:
    """Translate Nova audio, transcript, and tool events for the Assist pipeline."""

    def __init__(
        self,
        send: Callable[[bytes], Awaitable[None]],
        output: AsyncIterator[bytes],
        config: LiveConfig,
    ) -> None:
        self._send = send
        self._output = output
        self._config = config
        self._prompt_name = uuid4().hex
        self._audio_name: str | None = None
        self._opened = monotonic()
        self._last_activity = self._opened
        self._open = True
        self._prompt_started = False
        self._voice_turn = False
        self._completed = False
        self._silence_task: asyncio.Task[None] | None = None
        self._pending_read: asyncio.Future[bytes] | None = None
        self._write_lock = asyncio.Lock()
        self._text_blocks: dict[str, tuple[str, str | None]] = {}
        self._pending_tools: dict[str, LiveToolCall] = {}
        self._interrupted = False

    @property
    def is_open(self) -> bool:
        now = monotonic()
        return (
            self._open
            and now - self._last_activity < _IDLE_TIMEOUT
            and now - self._opened < _STREAM_MAX_AGE
        )

    async def async_configure(self) -> None:
        await self._emit(
            "sessionStart",
            inferenceConfiguration={"maxTokens": 1024, "topP": 0.9, "temperature": 0.7},
        )
        prompt: dict[str, Any] = {
            "textOutputConfiguration": _TEXT_CONFIGURATION,
            "audioOutputConfiguration": {
                **_AUDIO_CONFIGURATION,
                "sampleRateHertz": 24000,
                "voiceId": self._config.voice,
            },
        }
        if self._config.tools:
            prompt["toolUseOutputConfiguration"] = {"mediaType": "application/json"}
            prompt["toolConfiguration"] = {
                "tools": [
                    {
                        "toolSpec": {
                            "name": tool.name,
                            "description": tool.description,
                            "inputSchema": {
                                "json": json.dumps(
                                    tool.parameters
                                    or {"type": "object", "properties": {}}
                                )
                            },
                        }
                    }
                    for tool in self._config.tools
                ]
            }
        await self._prompt_event("promptStart", **prompt)
        self._prompt_started = True
        if self._config.system_instruction:
            await self._send_text_block("SYSTEM", self._config.system_instruction)

    async def send_audio(self, audio: bytes) -> None:
        async with self._write_lock:
            if not self._voice_turn:
                self._completed = False
                self._voice_turn = True
            await self._start_audio()
            await self._send_audio_frame(audio)

    async def end_audio(self) -> None:
        self._voice_turn = False
        if not self._completed:
            self._start_silence()

    async def send_text(self, text: str) -> None:
        async with self._write_lock:
            self._completed = False
            await self._start_audio()
            await self._send_audio_frame(_SILENCE_FRAME)
            await self._send_text_block("USER", text)
        self._start_silence()

    async def send_tool_responses(self, responses: list[LiveToolResponse]) -> None:
        async with self._write_lock:
            for result in responses:
                if not result.call_id:
                    raise NovaBedrockError("Nova tool response has no tool-use ID")
                content_name = uuid4().hex
                await self._prompt_event(
                    "contentStart",
                    contentName=content_name,
                    type="TOOL",
                    role="TOOL",
                    interactive=False,
                    toolResultInputConfiguration={
                        "toolUseId": result.call_id,
                        "type": "TEXT",
                        "textInputConfiguration": _TEXT_CONFIGURATION,
                    },
                )
                await self._prompt_event(
                    "toolResult",
                    contentName=content_name,
                    content=json.dumps(result.response),
                )
                await self._prompt_event("contentEnd", contentName=content_name)

    async def receive(self) -> AsyncIterator[LiveEvent]:
        """Yield normalized events while retaining stream state across turns."""
        try:
            while True:
                if self._pending_read is None:
                    self._pending_read = asyncio.ensure_future(anext(self._output))
                # Assist can stop an idle barge-in listener while retaining its session.
                payload = await asyncio.shield(self._pending_read)
                self._pending_read = None
                self._last_activity = monotonic()
                try:
                    events = json.loads(payload)["event"]
                    for kind, event in events.items():
                        if (result := self._translate(kind, event)) is not None:
                            yield result
                except (
                    KeyError,
                    TypeError,
                    AttributeError,
                    ValueError,
                    binascii.Error,
                ) as exc:
                    raise NovaBedrockError(
                        "Invalid event from Amazon Nova Sonic"
                    ) from exc
        except StopAsyncIteration as exc:
            self._open = False
            raise NovaBedrockError("Amazon Nova Sonic closed the stream") from exc
        except Exception:
            self._open = False
            raise

    def _translate(self, kind: str, event: dict[str, Any]) -> LiveEvent | None:
        content_id = event.get("contentId")
        if kind == "completionStart":
            self._interrupted = False
        elif kind == "contentStart" and event.get("type") == "TEXT":
            fields = event.get("additionalModelFields") or {}
            if isinstance(fields, str):
                fields = json.loads(fields)
            self._text_blocks[content_id] = (
                event["role"],
                fields.get("generationStage"),
            )
        elif kind == "textOutput":
            return self._translate_text(content_id, event["content"])
        elif kind == "audioOutput":
            if not self._interrupted and (
                audio := base64.b64decode(event["content"], validate=True)
            ):
                return LiveEvent(audio=audio)
        elif kind == "toolUse":
            arguments = event.get("content") or {}
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            if not isinstance(arguments, dict) or not event.get("toolUseId"):
                raise ValueError("Invalid Nova tool call")
            self._pending_tools[content_id] = LiveToolCall(
                event["toolName"], event["toolUseId"], arguments
            )
        elif kind == "contentEnd":
            self._text_blocks.pop(content_id, None)
            if call := self._pending_tools.pop(content_id, None):
                return LiveEvent(tool_calls=[call])
            if event.get("stopReason") == "INTERRUPTED":
                return self._interrupt()
        elif kind == "completionEnd":
            if event.get("stopReason") == "INTERRUPTED":
                return self._interrupt()
            if (
                event.get("stopReason") not in ("TOOL_USE", "PARTIAL_TURN")
                and not self._interrupted
            ):
                self._completed = True
                self._text_blocks.clear()
                self._pending_tools.clear()
                return LiveEvent(turn_complete=True)
        return None

    def _translate_text(self, content_id: str | None, content: str) -> LiveEvent | None:
        if content.lstrip().startswith("{"):
            with suppress(json.JSONDecodeError):
                if json.loads(content).get("interrupted") is True:
                    return self._interrupt()
        role, stage = self._text_blocks.get(content_id, (None, None))
        if not content or stage == "SPECULATIVE":
            return None
        if role == "USER":
            return LiveEvent(input_transcript=content)
        if (
            role == "ASSISTANT"
            and self._config.transcribe_output
            and not self._interrupted
        ):
            return LiveEvent(output_transcript=content)
        return None

    def _interrupt(self) -> LiveEvent | None:
        if self._interrupted:
            return None
        self._interrupted = True
        self._pending_tools.clear()
        return LiveEvent(interrupted=True, user_activity_started=True)

    async def async_close(self) -> None:
        """Stop synthetic audio and close every open protocol scope."""
        if self._silence_task is not None:
            self._silence_task.cancel()
            await asyncio.gather(self._silence_task, return_exceptions=True)
        if self._pending_read is not None:
            self._pending_read.cancel()
            await asyncio.gather(self._pending_read, return_exceptions=True)
            self._pending_read = None
        was_open, self._open = self._open, False
        if was_open:
            if self._audio_name is not None:
                await self._prompt_event("contentEnd", contentName=self._audio_name)
            if self._prompt_started:
                await self._prompt_event("promptEnd")
            await self._emit("sessionEnd")

    def _start_silence(self) -> None:
        if not self._completed and (
            self._silence_task is None or self._silence_task.done()
        ):
            self._silence_task = asyncio.create_task(self._keep_audio_active())

    async def _keep_audio_active(self) -> None:
        # Nova uses its own endpointer and requires an audio stream for typed input.
        # Silence bridges the gap after Assist stops forwarding microphone audio.
        try:
            while self._open and not self._completed and not self._voice_turn:
                async with self._write_lock:
                    if self._completed or self._voice_turn:
                        return
                    await self._send_audio_frame(_SILENCE_FRAME)
                await asyncio.sleep(_SILENCE_INTERVAL)
        except Exception:
            self._open = False
            _LOGGER.debug("Could not keep Nova's audio stream active", exc_info=True)

    async def _start_audio(self) -> None:
        if self._audio_name is None:
            content_name = uuid4().hex
            await self._prompt_event(
                "contentStart",
                contentName=content_name,
                type="AUDIO",
                role="USER",
                interactive=True,
                audioInputConfiguration={
                    **_AUDIO_CONFIGURATION,
                    "sampleRateHertz": 16000,
                },
            )
            self._audio_name = content_name

    async def _send_audio_frame(self, audio: bytes) -> None:
        await self._prompt_event(
            "audioInput",
            contentName=self._audio_name,
            content=base64.b64encode(audio).decode("ascii"),
        )

    async def _send_text_block(self, role: str, text: str) -> None:
        name = uuid4().hex
        await self._prompt_event(
            "contentStart",
            contentName=name,
            type="TEXT",
            role=role,
            interactive=role == "USER",
            textInputConfiguration=_TEXT_CONFIGURATION,
        )
        await self._prompt_event("textInput", contentName=name, content=text)
        await self._prompt_event("contentEnd", contentName=name)

    async def _prompt_event(self, event: str, **data: Any) -> None:
        await self._emit(event, promptName=self._prompt_name, **data)

    async def _emit(self, event: str, **data: Any) -> None:
        await self._send(json.dumps({"event": {event: data}}).encode())
        self._last_activity = monotonic()

"""Regression coverage for Amazon Nova Sonic's Bedrock stream and setup."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import voluptuous as vol
from homeassistant.const import CONF_LLM_HASS_API

from gemini_live.config_flow import GeminiLiveConfigFlow, _provider_schema
from gemini_live.const import (
    CONF_API_KEY,
    CONF_AWS_ACCESS_KEY_ID,
    CONF_AWS_REGION,
    CONF_AWS_SECRET_ACCESS_KEY,
    CONF_AWS_SESSION_TOKEN,
    CONF_MODEL,
    CONF_PROVIDER,
    CONF_TRANSCRIBE_NOVA,
    CONF_VOICE,
    NOVA_DEFAULT_MODEL,
    NOVA_DEFAULT_VOICE,
    PROVIDER_NOVA,
)
from gemini_live.live import (
    LiveConfig,
    LiveEvent,
    LiveTool,
    LiveToolCall,
    LiveToolResponse,
)
from gemini_live.nova import NovaBedrockClient, NovaBedrockError, NovaBedrockSession


def _event(kind, **data):
    return json.dumps({"event": {kind: data}}).encode()


async def test_nova_client_uses_the_aws_sdk_event_types(monkeypatch):
    sdk = pytest.importorskip("aws_sdk_bedrock_runtime")
    from aws_sdk_bedrock_runtime.models import (
        BidirectionalOutputPayloadPart,
        InvokeModelWithBidirectionalStreamInputChunk,
        InvokeModelWithBidirectionalStreamOutputChunk,
    )

    async def output():
        yield InvokeModelWithBidirectionalStreamOutputChunk(
            value=BidirectionalOutputPayloadPart(bytes_=_event("completionEnd"))
        )

    class Stream:
        input_stream = SimpleNamespace(send=AsyncMock(), close=AsyncMock())
        closed = False

        async def close(self):
            self.closed = True

        async def await_output(self):
            return None, output()

    stream = Stream()
    invoke = AsyncMock(return_value=stream)
    monkeypatch.setattr(
        sdk.AsyncBedrockRuntimeClient, "invoke_model_with_bidirectional_stream", invoke
    )
    hass = SimpleNamespace(async_add_executor_job=asyncio.to_thread)
    client = NovaBedrockClient(
        hass,
        {
            CONF_AWS_ACCESS_KEY_ID: "test-id",
            CONF_AWS_SECRET_ACCESS_KEY: "secret",
            CONF_AWS_SESSION_TOKEN: "token",
            CONF_AWS_REGION: "eu-north-1",
        },
    )
    config = LiveConfig(NOVA_DEFAULT_MODEL, "amy", "Assist")
    async with client.connect(config) as session:
        assert await anext(session.receive()) == LiveEvent(turn_complete=True)
    invoke.assert_awaited_once_with(model_id=NOVA_DEFAULT_MODEL)
    first_event = stream.input_stream.send.await_args_list[0].args[0]
    assert isinstance(first_event, InvokeModelWithBidirectionalStreamInputChunk)
    assert "sessionStart" in json.loads(first_event.value.bytes_)["event"]
    assert stream.closed


async def test_nova_setup_saves_bedrock_credentials_and_assist_selection(monkeypatch):
    monkeypatch.setattr(
        "gemini_live.config_flow.llm.async_get_apis",
        lambda hass: [SimpleNamespace(id="assist", name="Assist")],
    )
    flow = GeminiLiveConfigFlow()
    flow.hass = SimpleNamespace()
    flow.context = {"source": "user"}
    flow.flow_id = "test"
    flow.handler = "gemini_live"

    provider_form = await flow.async_step_user()
    provider_data = provider_form["data_schema"]({CONF_PROVIDER: PROVIDER_NOVA})
    form = await flow.async_step_user(provider_data)
    schema = form["data_schema"]
    fields = {marker.schema: field for marker, field in schema.schema.items()}
    assert CONF_API_KEY not in fields
    assert fields[CONF_AWS_SECRET_ACCESS_KEY].config["type"] == "password"
    assert fields[CONF_AWS_SESSION_TOKEN].config["type"] == "password"
    assert CONF_TRANSCRIBE_NOVA in fields

    credentials = {
        CONF_AWS_ACCESS_KEY_ID: "test-id",
        CONF_AWS_SECRET_ACCESS_KEY: "secret",
    }
    with pytest.raises(vol.Invalid):
        schema({**credentials, CONF_AWS_REGION: "us-test-1"})

    data = schema(
        {**credentials, CONF_AWS_REGION: "eu-north-1", CONF_AWS_SESSION_TOKEN: "token"}
    )
    result = await flow.async_step_provider(data)
    assert result["title"] == "Amazon Nova Sonic"
    assert result["data"][CONF_MODEL] == NOVA_DEFAULT_MODEL
    assert result["data"][CONF_VOICE] == NOVA_DEFAULT_VOICE
    assert result["data"][CONF_LLM_HASS_API] == ["assist"]

    options_schema = _provider_schema(PROVIDER_NOVA, result["data"], flow.hass)
    assert options_schema({})[CONF_AWS_REGION] == "eu-north-1"
    assert options_schema({CONF_AWS_SESSION_TOKEN: ""})[CONF_AWS_SESSION_TOKEN] == ""


async def test_nova_voice_text_and_tool_results_share_one_stream():
    send = AsyncMock()
    tool_call = LiveToolCall("HassTurnOn", "tool-1", {"name": "Study"})

    async def response():
        yield _event("contentStart", contentId="user", type="TEXT", role="USER")
        yield _event("textOutput", contentId="user", content="Turn on the study")
        yield _event("contentEnd", contentId="user")
        yield _event(
            "toolUse",
            contentId="tool",
            toolUseId=tool_call.call_id,
            toolName=tool_call.name,
            content=json.dumps(tool_call.arguments),
        )
        yield _event("contentEnd", contentId="tool", stopReason="TOOL_USE")
        yield _event("completionEnd", stopReason="TOOL_USE")
        yield _event(
            "contentStart",
            contentId="preview",
            type="TEXT",
            role="ASSISTANT",
            additionalModelFields='{"generationStage":"SPECULATIVE"}',
        )
        yield _event("textOutput", contentId="preview", content="Turning it on")
        yield _event("audioOutput", content="AAABAA==")
        yield _event(
            "contentStart",
            contentId="final",
            type="TEXT",
            role="ASSISTANT",
            additionalModelFields='{"generationStage":"FINAL"}',
        )
        yield _event("textOutput", contentId="final", content="Done.")
        yield _event("completionEnd", stopReason="END_TURN")
        yield _event("audioOutput", content="AAABAA==")
        yield _event("completionEnd", stopReason="END_TURN")

    config = LiveConfig(
        NOVA_DEFAULT_MODEL,
        "amy",
        "Use HA tools",
        tools=[LiveTool("HassTurnOn", "Turn on")],
    )
    session = NovaBedrockSession(send, response(), config)
    await session.async_configure()
    await session.send_audio(b"\x01\x00")
    await session.end_audio()
    await asyncio.sleep(0)
    async with asyncio.timeout(2):
        voice_events = []
        async for event in session.receive():
            voice_events.append(event)
            if event.tool_calls:
                await session.send_tool_responses(
                    [LiveToolResponse("HassTurnOn", "tool-1", {"ok": True})]
                )
            if event.turn_complete:
                break
        await session.send_text("What did you do?")
        typed_events = []
        async for event in session.receive():
            typed_events.append(event)
            if event.turn_complete:
                break
    await session.async_close()
    assert not session.is_open
    assert voice_events == [
        LiveEvent(input_transcript="Turn on the study"),
        LiveEvent(tool_calls=[tool_call]),
        LiveEvent(audio=b"\x00\x00\x01\x00"),
        LiveEvent(output_transcript="Done."),
        LiveEvent(turn_complete=True),
    ]
    assert typed_events == [
        LiveEvent(audio=b"\x00\x00\x01\x00"),
        LiveEvent(turn_complete=True),
    ]

    frames = [json.loads(call.args[0])["event"] for call in send.await_args_list]
    assert list(frames[0]) == ["sessionStart"]
    prompt = frames[1]["promptStart"]
    assert prompt["audioOutputConfiguration"]["sampleRateHertz"] == 24000
    assert prompt["audioOutputConfiguration"]["voiceId"] == "amy"
    tool = prompt["toolConfiguration"]["tools"][0]["toolSpec"]
    assert json.loads(tool["inputSchema"]["json"]) == {
        "type": "object",
        "properties": {},
    }
    opened = [frame["contentStart"] for frame in frames if "contentStart" in frame]
    assert [frame["role"] for frame in opened] == ["SYSTEM", "USER", "TOOL", "USER"]
    assert opened[1]["audioInputConfiguration"]["sampleRateHertz"] == 16000
    assert opened[2]["toolResultInputConfiguration"]["toolUseId"] == "tool-1"
    assert opened[3]["interactive"]
    assert [list(frame)[0] for frame in frames[-3:]] == [
        "contentEnd",
        "promptEnd",
        "sessionEnd",
    ]
    assert all(
        data["promptName"] == prompt["promptName"]
        for frame in frames[1:-1]
        for data in frame.values()
    )


async def test_nova_interruption_discards_cancelled_audio_and_waits_for_replacement():
    async def response():
        yield _event("textOutput", contentId="signal", content='{"interrupted":true}')
        yield _event("audioOutput", content="AAABAA==")
        yield _event("completionEnd", stopReason="INTERRUPTED")
        yield _event("completionStart")
        yield _event("audioOutput", content="AgA=")
        yield _event("completionEnd", stopReason="END_TURN")

    config = LiveConfig(NOVA_DEFAULT_MODEL, "amy", "Assist", support_barge_in=True)
    session = NovaBedrockSession(AsyncMock(), response(), config)
    events = []
    async for event in session.receive():
        events.append(event)
        if event.turn_complete:
            break
    assert events == [
        LiveEvent(interrupted=True, user_activity_started=True),
        LiveEvent(audio=b"\x02\x00"),
        LiveEvent(turn_complete=True),
    ]


async def test_nova_unexpected_end_marks_stream_closed():
    async def response():
        yield _event("completionStart")

    config = LiveConfig(NOVA_DEFAULT_MODEL, "amy", "Assist")
    session = NovaBedrockSession(AsyncMock(), response(), config)
    with pytest.raises(NovaBedrockError, match="closed the stream"):
        await anext(session.receive())
    assert not session.is_open


async def test_cancelling_a_listener_preserves_the_open_nova_stream():
    reading = asyncio.Event()
    ready = asyncio.Event()

    async def response():
        reading.set()
        await ready.wait()
        yield _event("completionEnd", stopReason="END_TURN")

    config = LiveConfig(NOVA_DEFAULT_MODEL, "amy", "Assist")
    session = NovaBedrockSession(AsyncMock(), response(), config)
    async with asyncio.timeout(2):
        listener = asyncio.ensure_future(anext(session.receive()))
        await reading.wait()
        listener.cancel()
        with pytest.raises(asyncio.CancelledError):
            await listener
        ready.set()
        assert await anext(session.receive()) == LiveEvent(turn_complete=True)
    assert session.is_open
    await session.async_close()

"""Verify the documented OpenAI Live protocol without a paid connection."""

import asyncio
import base64
import contextlib
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import shutil
import struct
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from aiohttp import ClientTimeout, HttpVersion10, WSMsgType, web
from aiohttp.test_utils import TestClient, TestServer
from homeassistant.components.assist_pipeline import PipelineEventType
from homeassistant.components.assist_pipeline.default_pipeline import _DefaultPipelineProcessor
from homeassistant.components import conversation as ha_conversation, ffmpeg
from homeassistant.components.conversation.chat_log import current_chat_log
from homeassistant.components import tts as ha_tts
from homeassistant.core import Context
from homeassistant.helpers import chat_session
import pytest

from gemini_live import async_setup_entry, async_unload_entry
from gemini_live.config_flow import _provider_schema
from gemini_live.const import (
    CONF_KEEP_SESSION_DURING_PLAYBACK,
    DOMAIN,
    GEMINI_SESSION_MANAGER_KEY,
    OPENAI_SYSTEM_INSTRUCTION,
    PROVIDER_OPENAI,
    PROVIDER_OPENAI_LIVE,
)
from gemini_live.conversation import GPTLiveConversationAgent
from gemini_live.live import LiveConfig, LiveTool, LiveToolResponse
from gemini_live.meter import BudgetExceeded, USAGE_OPTIONS, UsageMeter
from gemini_live.openai_live import (
    HANDOFF_LOGGER,
    OpenAILiveClient,
    OpenAILiveError,
    OpenAILiveSessionManager,
    voice_history_key,
)
from gemini_live.runtime import AudioStream, LiveSessionManager, active_pipeline_context
from gemini_live.stt import GPTLiveSTT
from gemini_live.tts import GPTLiveTTS
from gemini_live.utils import (
    PCMStreamResampler,
    pcm_to_wav,
    resample_16k_to_24k,
    resample_24k_to_16k,
)
from test_follow_up_handoff import RecordingChatLog
from test_runtime import _hass_with_pipeline_runs, _pipeline_run
from test_stt_barge_in import FakeHass, MicStream, _bind_client, _make_entity, _metadata


@pytest.fixture(autouse=True)
def _stub_budget_notifications(monkeypatch):
    monkeypatch.setattr("gemini_live.meter.persistent_notification.async_create", Mock())


PCM = b"\x00\x04" * 3200
AUDIO_BUFFER_FILL_PCM = b"\x00\x04" * 4800
AUDIO = base64.b64encode(PCM).decode()
QUIET_PCM = b"\x10\x00" * 800
QUIET = base64.b64encode(QUIET_PCM).decode()


class LiveSocket:
    """Queue documented server events; answer start and close on demand."""

    def __init__(self, *, final_seconds=4, start_error=False, acknowledge_start=True):
        self.sent = []
        self.closed = False
        self.transport_closed = asyncio.Event()
        self.started = asyncio.Event()
        self.close_sent = asyncio.Event()
        self.frames = asyncio.Queue()
        self.final_seconds = final_seconds
        self.start_error = start_error
        self.acknowledge_start = acknowledge_start
        self.trailing = []

    def push(self, event_type, **fields):
        self.frames.put_nowait(SimpleNamespace(
            type=WSMsgType.TEXT, data=json.dumps({"type": event_type, **fields}),
        ))

    def backend(self, event_type, *, delegation_id="delegate-1", **fields):
        self.push("response.event", delegation_id=delegation_id, event={"type": event_type, **fields})

    async def send_json(self, event):
        self.sent.append(event)
        if event["type"] == "session.start":
            if self.start_error:
                self.push("error", error={"message": "Bad session configuration"})
            elif self.acknowledge_start:
                self.push("session.started", session={"id": "live-1"})
            self.started.set()
        if event["type"] == "session.close":
            self.close_sent.set()
            for event_type, fields in self.trailing:
                self.push(event_type, **fields)
            if self.final_seconds is not None:
                self.push("session.closed", reason="close_requested", usage={"seconds": self.final_seconds})

    async def receive(self):
        return await self.frames.get()

    async def close(self):
        self.closed = True
        self.transport_closed.set()


def _client(*sockets, budget=None, **options):
    settings = {"api_key": "test-key", "provider": PROVIDER_OPENAI_LIVE, **options}
    entry = SimpleNamespace(
        entry_id="live", title="GPT Live", data=settings, options={USAGE_OPTIONS: budget or {}},
    )
    meter = UsageMeter(SimpleNamespace(config=SimpleNamespace(currency="USD")), entry, Mock(), {})
    http = SimpleNamespace(ws_connect=AsyncMock(side_effect=sockets))
    return OpenAILiveClient(http, settings, OpenAILiveSessionManager(meter, settings)), http


def _config(**kwargs):
    return LiveConfig("gpt-live-1.2", "marin", "Speak briefly.", **kwargs)


def test_provider_forms_keep_live_and_realtime_distinct():
    live = _provider_schema(PROVIDER_OPENAI_LIVE)({"api_key": "key"})
    assert live["model"] == "gpt-live-1.2"
    assert live["voice"] == "marin"
    assert live["backend_model"] == "gpt-6-luna"
    assert live["speech_eagerness"] == "medium"
    assert not live["web_search"]
    assert live[CONF_KEEP_SESSION_DURING_PLAYBACK] is False
    assert _provider_schema(PROVIDER_OPENAI_LIVE)({
        "api_key": "key", CONF_KEEP_SESSION_DURING_PLAYBACK: True,
    })[CONF_KEEP_SESSION_DURING_PLAYBACK] is True
    assert live["reply_pause"] == 5
    assert live["first_reply_timeout"] == 10
    assert "enable_announcements" not in live
    assert not GPTLiveTTS.can_synthesize_text
    assert "support_barge_in" not in live
    realtime = _provider_schema(PROVIDER_OPENAI)({"api_key": "key"})
    assert realtime["model"].startswith("gpt-realtime")
    assert CONF_KEEP_SESSION_DURING_PLAYBACK not in realtime
    assert "backend_model" not in realtime
    assert "reply_pause" not in realtime and "first_reply_timeout" not in realtime


async def test_entry_creates_separate_adapters_for_stt_and_conversation(monkeypatch):
    http = SimpleNamespace(ws_connect=AsyncMock())
    for module in ("gemini_live.conversation", "gemini_live.stt"):
        monkeypatch.setattr(f"{module}.async_get_clientsession", lambda _hass: http)
    store = SimpleNamespace(async_load=AsyncMock(return_value=None), async_save=AsyncMock())
    monkeypatch.setattr("gemini_live.usage_store", lambda *_: store)
    hass = FakeHass()
    hass.config = SimpleNamespace(currency="USD")
    hass.config_entries = SimpleNamespace(
        async_forward_entry_setups=AsyncMock(), async_unload_platforms=AsyncMock(return_value=True),
    )
    entry = SimpleNamespace(
        entry_id="test-entry", title="GPT Live",
        data={"provider": PROVIDER_OPENAI_LIVE, "api_key": "test-key"}, options={},
        async_on_unload=Mock(), add_update_listener=Mock(),
    )
    assert await async_setup_entry(hass, entry)
    try:
        speech = GPTLiveSTT(entry)
        speech.hass = hass
        agent = GPTLiveConversationAgent(hass, entry)
        voice_client = await speech._async_create_client("test-key")
        text_client = await agent._async_create_client("test-key")
        assert voice_client is not text_client
        manager = hass.data[DOMAIN][entry.entry_id][GEMINI_SESSION_MANAGER_KEY]
        assert voice_client.session_manager is text_client.session_manager is manager
        http.ws_connect.assert_not_called()
    finally:
        assert await async_unload_entry(hass, entry)


async def test_live_wire_configuration_and_native_audio():
    ws = LiveSocket()
    client, http = _client(
        ws, backend_model="gpt-6-sol", backend_instructions="Ask for confirmation.",
        speech_eagerness="low", thinking_level="high", web_search=True,
    )
    tool = LiveTool("HassTurnOn", "Turn on a light", {"type": "object"})
    async with client.connect(_config(tools=[tool], backend_context="Use the satellite's area.")) as live:
        await live.send_audio(PCM[:1])
        await live.send_audio(PCM[1:])
        ws.push("session.output_audio.delta", delta=AUDIO)
        assert (await anext(live.receive())).audio == PCM
    assert ws.closed
    assert http.ws_connect.call_args.args == ("wss://api.openai.com/v1/live/sessions",)
    assert http.ws_connect.call_args.kwargs["headers"] == {"Authorization": "Bearer test-key"}
    assert "params" not in http.ws_connect.call_args.kwargs
    assert [event["type"] for event in ws.sent] == [
        "session.start", "session.input_audio.append", "session.close",
    ]
    assert len(base64.b64decode(ws.sent[1]["audio"])) == len(PCM) * 3 // 2
    session = ws.sent[0]["session"]
    assert session["model"] == "gpt-live-1.2"
    assert session["audio"] == {"format": {"type": "audio/pcm", "rate": 24000}, "output": {"voice": "marin"}}
    assert session["speech_eagerness"] == "low"
    assert session["store"] is False
    assert "Ask for confirmation." not in session["instructions"]
    delegation = session["delegation"]
    assert delegation["type"] == "responses"
    assert delegation["responses"]["model"] == "gpt-6-sol"
    assert delegation["responses"]["reasoning"] == {"effort": "high"}
    assert "Use the satellite's area." in delegation["responses"]["instructions"]
    assert "Ask for confirmation." in delegation["responses"]["instructions"]
    function, web = delegation["responses"]["tools"]
    assert function["name"] == "HassTurnOn" and function["strict"] is False
    assert web == {"type": "web_search"}


async def test_acknowledgement_does_not_close_before_delegated_tools_and_spoken_result(monkeypatch):
    monkeypatch.setattr("gemini_live.openai_live._REPLY_GAP", 0.02)
    monkeypatch.setattr("gemini_live.openai_live._DELEGATED_REPLY_GAP", 0.2)
    ws = LiveSocket(final_seconds=11)
    client, _ = _client(ws)
    usage = {"input_tokens": 9, "output_tokens": 1, "total_tokens": 10,
             "input_tokens_details": {"cached_tokens": 4}}
    async with client.connect(_config()) as live, contextlib.aclosing(live.receive()) as events:
        await live.end_audio()
        ws.push("session.delegation.created", delegation={
            "id": "delegate-1", "target": "responses", "response_id": "response-1",
        })
        ws.push("session.output_audio.delta", delta=AUDIO)
        assert (await anext(events)).audio == PCM
        call = asyncio.create_task(anext(events))
        done, _ = await asyncio.wait({call}, timeout=0.05)
        assert not done

        ws.backend("response.output_item.done", item={
            "type": "function_call", "name": "HassTurnOn",
            "call_id": "call-1", "arguments": '{"name":"desk lamp"}',
        })
        ws.backend("response.completed", response={"id": "response-1", "usage": usage, "output": []})
        tool, = (await asyncio.wait_for(call, 1)).tool_calls
        assert tool.arguments == {"name": "desk lamp"}
        await live.send_tool_responses([LiveToolResponse(tool.name, tool.call_id, {"success": True})])
        tool_commands = [cmd for cmd in ws.sent if cmd["type"].startswith("response.")]
        assert tool_commands == [
            {"type": "response.item.create", "item": {
                "type": "function_call_output", "call_id": "call-1", "output": '{"success":true}',
            }},
            {"type": "response.create"},
        ]
        reply = asyncio.create_task(anext(events))
        ws.backend("response.completed", response={"id": "response-1", "usage": usage})
        done, _ = await asyncio.wait({reply}, timeout=0.05)
        assert not done  # Repeated terminal events must not clear the pending continuation.

        ws.backend("response.created", response={"id": "response-2"})
        ws.backend("response.output_item.done", item={"type": "web_search_call", "id": "search-1"})
        ws.backend("response.output_item.done", item={"type": "web_search_call", "id": "search-1"})
        ws.backend("response.completed", delegation_id=None, response={"id": "response-2", "usage": usage})
        done, _ = await asyncio.wait({reply}, timeout=0.05)
        assert not done
        ws.push("session.output_audio.delta", delta=AUDIO)
        ws.push("session.usage.updated", usage={"seconds": 5})
        ws.push("session.usage.updated", usage={"seconds": 7})
        assert (await asyncio.wait_for(reply, 1)).audio == PCM
        assert (await asyncio.wait_for(anext(events), 1)).turn_complete
    snapshot = client.meter.snapshot()
    assert snapshot["voice_seconds"] == snapshot["day_voice_seconds"] == 11
    assert snapshot["day_delegated_responses"] == 2
    assert snapshot["day_delegated_tokens"] == snapshot["day_tokens"] == 20
    assert snapshot["day_delegated_cached"] == 8
    assert snapshot["function_calls"] == snapshot["web_search_calls"] == 1
    assert snapshot["unconfirmed_sessions"] == 0


async def test_graceful_close_is_bounded_and_preserves_partial_usage(monkeypatch):
    monkeypatch.setattr("gemini_live.openai_live._FINAL_USAGE_TIMEOUT", 0.02)
    ws = LiveSocket(final_seconds=None)
    client, _ = _client(ws)
    async with client.connect(_config()):
        ws.push("session.usage.updated", usage={"seconds": 1})
        ws.push("error", error={"code": "unrelated_pending_event"})
        ws.backend("response.completed", response={"id": "late", "usage": {"total_tokens": 3}})
        ws.push("session.usage.updated", usage={"seconds": 3})
    assert ws.closed and ws.close_sent.is_set()
    assert client.meter.snapshot()["day_voice_seconds"] == 3
    assert client.meter.snapshot()["day_delegated_tokens"] == 3
    assert client.meter.snapshot()["day_unconfirmed_sessions"] == 1


@pytest.mark.parametrize("final_seconds", [17, None])
async def test_close_drains_trailing_audio_despite_slow_playback(monkeypatch, final_seconds):
    monkeypatch.setattr("gemini_live.openai_live._REPLY_GAP", 0.01)
    monkeypatch.setattr("gemini_live.openai_live._FINAL_USAGE_TIMEOUT", 0.02)
    ws, next_ws = LiveSocket(final_seconds=final_seconds), LiveSocket()
    last_pcm = b"\x00\x08" * 3200
    ws.trailing = [
        ("session.output_audio.delta", {"delta": AUDIO}),
        ("session.output_transcript.delta", {"delta": " world."}),
        ("session.output_audio.delta", {"delta": base64.b64encode(last_pcm).decode()}),
        ("session.usage.updated", {"usage": {"seconds": 5}}),
    ]
    client, _ = _client(ws, next_ws)
    config = _config(history_key=voice_history_key("chat", "kitchen", None))
    try:
        async with client.connect(config) as live:
            await live.end_audio()
            ws.push("session.output_audio.delta", delta=AUDIO)
            ws.push("session.output_transcript.delta", delta="Hello")
            events = []
            async for event in live.receive():
                events.append(event)
                if event.audio and ws.close_sent.is_set():
                    # Mimic a playback sink taking longer than the entire
                    # finalization deadline to accept the first tail chunk.
                    if final_seconds is None:
                        assert ws.closed
                    await asyncio.sleep(0.05)
            assert events[-1].turn_complete
            assert b"".join(event.audio for event in events[:-1] if event.audio) == PCM * 2 + last_pcm
            assert "".join(event.output_transcript for event in events[:-1] if event.output_transcript) == "Hello world."
        snapshot = client.meter.snapshot()
        assert snapshot["voice_seconds"] == (final_seconds or 5)
        assert snapshot["unconfirmed_sessions"] == int(final_seconds is None)
        async with client.connect(config):
            assert next_ws.sent[0]["session"]["input"][0]["content"][0]["text"] == "Hello world."
    finally:
        await client.session_manager.async_close_all()


async def test_final_media_limit_still_drains_billed_usage(monkeypatch):
    monkeypatch.setattr("gemini_live.openai_live._REPLY_GAP", 0.01)
    monkeypatch.setattr("gemini_live.openai_live._FINAL_MEDIA_BUDGET", len(AUDIO) + 128)
    ws = LiveSocket(final_seconds=17)
    ws.trailing = [("session.output_audio.delta", {"delta": AUDIO})] * 2
    client, _ = _client(ws)
    async with client.connect(_config()) as live:
        await live.end_audio()
        ws.push("session.output_audio.delta", delta=AUDIO)
        events = [event async for event in live.receive()]
        assert events[-1].turn_complete
        assert [event.audio for event in events if event.audio] == [PCM, PCM]
    assert client.meter.snapshot()["voice_seconds"] == 17
    assert client.meter.snapshot()["unconfirmed_sessions"] == 0


async def test_only_one_satellite_can_start_with_one_budget_slot_left():
    sockets = [LiveSocket(), LiveSocket()]
    client, _ = _client(*sockets, budget={"limit_day_requests": 1})
    manager = client.session_manager

    async def turn(chat):
        async with manager.acquire(chat, client, _config()) as live:
            await live.send_audio(PCM)
            await asyncio.sleep(0)

    results = await asyncio.gather(turn("kitchen"), turn("bedroom"), return_exceptions=True)
    assert sum(result is None for result in results) == 1
    assert sum(isinstance(result, BudgetExceeded) for result in results) == 1
    assert sum(event["type"] == "session.start" for ws in sockets for event in ws.sent) == 1
    assert client.meter.snapshot()["day_requests"] == client.meter.snapshot()["day_connections"] == 1


async def test_sent_start_with_lost_ack_still_consumes_budget(monkeypatch):
    monkeypatch.setattr("gemini_live.openai_live._START_TIMEOUT", 0.02)
    ws, retry = LiveSocket(acknowledge_start=False), LiveSocket()
    client, _ = _client(ws, retry, budget={"limit_day_requests": 1})
    with pytest.raises(TimeoutError):
        async with client.connect(_config()):
            pytest.fail("No session acknowledgement arrived")
    assert ws.closed
    assert [event["type"] for event in ws.sent] == ["session.start"]
    assert client.meter.snapshot()["day_requests"] == 1
    assert client.meter.snapshot()["day_unconfirmed_sessions"] == 1
    with pytest.raises(BudgetExceeded):
        async with client.connect(_config()):
            pytest.fail("The sent start used the last budget slot")
    assert not retry.sent


@pytest.mark.parametrize("startup", ["active", "delayed_ack", "lost_ack"])
async def test_unload_saves_usage_for_starting_and_active_sessions(monkeypatch, startup):
    monkeypatch.setattr("gemini_live.openai_live._START_TIMEOUT", 0.1)
    ws = LiveSocket(acknowledge_start=startup == "active", final_seconds=8)
    client, _ = _client(ws)
    hass, entity, manager, turns = _voice_pipeline(client, monkeypatch)
    hass.config_entries = SimpleNamespace(async_unload_platforms=AsyncMock(return_value=True))
    unload_started = asyncio.Event()
    close_all = manager.async_close_all

    async def close_manager():
        unload_started.set()
        await close_all()

    monkeypatch.setattr(manager, "async_close_all", close_manager)
    saved = []

    async def save(data):
        saved.append(deepcopy(data))

    client.meter.store.async_save = save
    result = _start_voice(entity)
    try:
        await asyncio.wait_for(ws.started.wait(), 1)
        async with asyncio.TaskGroup() as tasks:
            unload = tasks.create_task(asyncio.wait_for(async_unload_entry(hass, entity.entry), 1))
            if startup == "delayed_ack":
                await asyncio.wait_for(unload_started.wait(), 1)
                assert not saved
                ws.push("session.started", session={"id": "live-1"})
        assert unload.result()
        assert ws.closed
        assert saved[0]["day"]["requests"] == 1
        assert saved[0]["day"]["unconfirmed_sessions"] == int(startup == "lost_ack")
        if startup != "lost_ack":
            assert saved[0]["day"]["voice_seconds"] == 8
        with pytest.raises(OpenAILiveError, match="unloaded"):
            async with client.connect(_config()):
                pytest.fail("Unload must stop admission")
    finally:
        await result
        await close_all()
        turns.clear()


@pytest.mark.parametrize("usage", [None, {"input_tokens": 2, "input_tokens_details": [1]}])
async def test_missing_completed_response_usage_blocks_token_budget(usage):
    ws = LiveSocket()
    client, _ = _client(ws, budget={"limit_day_tokens": 10})
    async with client.connect(_config()):
        ws.backend("response.completed", response={"id": "missing", "usage": usage})
        ws.backend("response.completed", response={"id": "missing", "usage": usage})
    assert client.meter.snapshot()["day_delegated_responses"] == 1
    assert client.meter.snapshot()["unconfirmed_sessions"] == 0
    assert client.meter.data["day"]["missing_tokens"] is True
    with pytest.raises(BudgetExceeded):
        client.meter.check()


async def test_valid_backend_total_survives_malformed_details():
    ws = LiveSocket(final_seconds=8)
    client, _ = _client(ws, budget={"limit_day_tokens": 10})
    async with client.connect(_config()):
        ws.backend("response.completed", response={
            "id": "usage", "usage": {"total_tokens": 10, "output_tokens_details": [1]},
        })
    usage = client.meter.snapshot()
    assert usage["day_delegated_tokens"] == 10
    assert usage["voice_seconds"] == 8
    assert usage["unconfirmed_sessions"] == 0
    with pytest.raises(BudgetExceeded):
        client.meter.check()


async def test_overlapping_backend_responses_hand_off_a_call_only_once():
    ws = LiveSocket()
    client, _ = _client(ws)
    async with client.connect(_config()) as live, contextlib.aclosing(live.receive()) as events:
        for key in ("first", "second"):
            ws.backend("response.created", delegation_id=key, response={"id": key})
            ws.backend("response.output_item.done", delegation_id=key, response_id=key, item={
                "type": "function_call", "name": "HassTurnOn", "id": key,
                "call_id": "same-call", "arguments": "{}",
            })
        for key in ("first", "second"):
            ws.backend("response.completed", delegation_id=key, response={"id": key})
        ws.push("session.output_audio.delta", delta=AUDIO)
        first = await asyncio.wait_for(anext(events), 1)
        assert [call.call_id for call in first.tool_calls] == ["same-call"]
        second = await asyncio.wait_for(anext(events), 1)
        assert second.audio == PCM and not second.tool_calls


async def test_late_delegation_created_does_not_restart_completed_work(monkeypatch):
    monkeypatch.setattr("gemini_live.openai_live._REPLY_GAP", 0.01)
    ws = LiveSocket()
    client, _ = _client(ws)
    async with client.connect(_config()) as live, contextlib.aclosing(live.receive()) as events:
        await live.end_audio()
        ws.backend("response.completed", response={"id": "finished", "usage": {"total_tokens": 2}})
        ws.push("session.delegation.created", delegation={
            "id": "delegate-1", "target": "responses", "response_id": "finished",
        })
        ws.push("session.output_audio.delta", delta=AUDIO)
        assert (await asyncio.wait_for(anext(events), 1)).audio == PCM
        assert (await asyncio.wait_for(anext(events), 0.2)).turn_complete


async def test_start_rejection_closes_transport_without_sending_input():
    ws = LiveSocket(start_error=True)
    client, _ = _client(ws)
    with pytest.raises(OpenAILiveError, match="Bad session configuration"):
        async with client.connect(_config()):
            pytest.fail("A rejected session must never reach the pipeline")
    assert ws.closed
    assert [cmd["type"] for cmd in ws.sent] == ["session.start"]


async def test_transcripts_survive_new_ha_ids_but_stay_scoped_and_expire(monkeypatch):
    monkeypatch.setattr("gemini_live.openai_live._REPLY_GAP", 0.01)
    sockets = [LiveSocket() for _ in range(5)]
    client, http = _client(*sockets, context_expiry=0.15)
    next_client = OpenAILiveClient(http, client.settings, client.session_manager)
    first_key = voice_history_key("expired HA chat", "kitchen", "alice")
    new_key = voice_history_key("new HA chat", "kitchen", "alice")
    try:
        async with client.connect(_config(history_key=first_key, transcribe_output=False)) as live:
            await live.end_audio()
            sockets[0].push("session.input_transcript.delta", delta="The lamp")
            sockets[0].push("session.input_transcript.delta", delta=" is blue.")
            sockets[0].push("session.output_audio.delta", delta=AUDIO)
            sockets[0].push("session.output_transcript.delta", delta="Got it.")
            events = [event async for event in live.receive()]
            assert events[-1].turn_complete
            assert not any(event.output_transcript for event in events)
        for key in (
            new_key,
            voice_history_key("new HA chat", "bedroom", "alice"),
            voice_history_key("new HA chat", "kitchen", "bob"),
        ):
            async with next_client.connect(_config(history_key=key)):
                pass
        assert sockets[1].sent[0]["session"]["input"] == [
            {"role": "user", "type": "message", "content": [{"type": "input_text", "text": "The lamp is blue."}]},
            {"role": "assistant", "type": "message", "content": [{"type": "output_text", "text": "Got it."}]},
        ]
        assert sockets[2].sent[0]["session"]["input"] == sockets[3].sent[0]["session"]["input"] == []
        await asyncio.sleep(0.16)
        async with next_client.connect(_config(history_key=new_key)):
            pass
        assert sockets[4].sent[0]["session"]["input"] == []
    finally:
        await client.session_manager.async_close_all()


@pytest.mark.parametrize(("transcribe_output", "follow_up_timeout"), [(False, 0.03), (True, 0.03), (False, 0)])
async def test_standard_assist_handoff_closes_live_but_drains_audio_and_preserves_follow_up(
    monkeypatch, transcribe_output, follow_up_timeout,
):
    monkeypatch.setattr("gemini_live.openai_live._REPLY_GAP", 0.02)
    ws = LiveSocket()
    client, http = _client(ws)
    hass, entity, manager, turns = _voice_pipeline(
        client, monkeypatch, follow_up_only_after_question=True,
        follow_up_timeout=follow_up_timeout, transcribe=transcribe_output,
        keep_session_during_playback=False,
    )
    monkeypatch.setattr(
        "gemini_live.stt.active_pipeline_context",
        lambda *_: ("chat", "kitchen", None, None, "assist_satellite.kitchen", None),
    )
    assert entity.audio_processing.requires_external_vad
    mic = MicStream()
    pending = asyncio.create_task(entity.async_process_audio_stream(_metadata(), mic.chunks()))
    mic.put(bytes(len(PCM)))
    await asyncio.sleep(0)
    http.ws_connect.assert_not_called()
    mic.put(PCM)
    mic.close()
    await asyncio.wait_for(ws.started.wait(), 1)
    settings = ws.sent[0]["session"]
    assert settings["instructions"].startswith(OPENAI_SYSTEM_INSTRUCTION)
    assert any(
        tool["name"] == "keep_listening" for tool in settings["delegation"]["responses"]["tools"]
    ) == bool(follow_up_timeout)
    assert ("delegate opening" in settings["instructions"]) == bool(follow_up_timeout)
    ws.push("session.input_transcript.delta", delta="Turn on a lamp")
    ws.push("session.output_audio.delta", delta=AUDIO)
    ws.backend("response.output_item.done", item={
        "type": "function_call", "call_id": "listen",
        "name": "keep_listening", "arguments": "{}",
    })
    ws.backend("response.completed", response={"id": "listen-1"})
    ws.backend("response.completed", response={"id": "listen-2"})
    ws.push("session.output_audio.delta", delta=AUDIO)
    try:
        speech = await asyncio.wait_for(pending, 1)
        turn = turns.take_voice_turn("chat", speech.text)
        assert turn is not None
        turns.add_voice_turn(turn)
        agent = GPTLiveConversationAgent(hass, entity.entry)
        agent.entity_id = "conversation.gpt_live"
        agent._fire_conversation_entry = lambda *_: None
        chat_log = RecordingChatLog()
        result = await asyncio.wait_for(agent._async_handle_message(
            SimpleNamespace(text=speech.text, language="en", conversation_id="chat"),
            chat_log,
        ), 1)
        await asyncio.wait_for(ws.close_sent.wait(), 1)
        tts = GPTLiveTTS(entity.entry)
        tts.hass = hass

        async def message():
            yield result.response.speech["plain"]["speech"]

        playback = await tts.async_stream_tts_audio(
            SimpleNamespace(message_gen=message(), options={})
        )
        chunks = [chunk async for chunk in playback.data_gen]
        assert chunks[0].startswith(b"RIFF")
        assert b"".join(chunks[1:]) == resample_24k_to_16k(PCM * 2)
        assert result.continue_conversation == bool(follow_up_timeout)
        if not follow_up_timeout:
            assert manager.follow_up_profile("chat", "kitchen") is None
            output = next(cmd["item"]["output"] for cmd in ws.sent if cmd["type"] == "response.item.create")
            assert "disabled" in output
            return
        assert manager.follow_up_profile("chat", "kitchen") is not None

        silent = MicStream()
        silent.put(bytes(len(PCM)))
        # Core hasn't closed the mic; the configured onset timeout ends the follow-up.
        next_result = await asyncio.wait_for(entity.async_process_audio_stream(
            _metadata(), silent.chunks(),
        ), 1)
        silent_turn = turns.take_voice_turn("chat", next_result.text)
        assert silent_turn is not None and silent_turn.complete_conversation
        assert http.ws_connect.await_count == 1
    finally:
        await manager.async_close_all()
        turns.clear()


async def test_identical_display_prefixes_cannot_cross_satellite_audio(monkeypatch):
    monkeypatch.setattr("gemini_live.openai_live._REPLY_GAP", 0.01)
    sockets = [LiveSocket(), LiveSocket()]
    client, _ = _client(*sockets)
    hass, entity, manager, turns = _voice_pipeline(client, monkeypatch, transcribe=True)
    monkeypatch.setattr("gemini_live.stt.active_pipeline_context", active_pipeline_context)
    playback = GPTLiveTTS(entity.entry)
    playback.hass = hass
    agent = GPTLiveConversationAgent(hass, entity.entry)
    agent.entity_id = "conversation.gpt_live"
    agent._fire_conversation_entry = lambda *_: None
    core_manager = SimpleNamespace(
        token_to_stream={},
        token_to_stream_cleanup=SimpleNamespace(schedule=Mock()),
        async_cache_message_stream_in_memory=lambda *, message_stream, **_: message_stream,
    )
    run_streams = [
        ha_tts.ResultStream(
            hass=hass, token=f"run-{index}-tts", extension="wav", content_type="audio/wav",
            engine="tts.gpt_live", use_file_cache=False, language="en", options={},
            supports_streaming_input=True, _manager=core_manager,
        )
        for index in range(2)
    ]
    monkeypatch.setattr(
        "gemini_live.conversation.tts.async_get_stream",
        lambda _, token: next(stream for stream in run_streams if stream.token == token),
    )
    monkeypatch.setattr("gemini_live.conversation.tts.get_engine_instance", lambda *_: playback)
    runs, tasks = [], []
    prefix = "Here is your response, starting with the same words on both satellites. "
    samples = [1000 + (index * 3571) % 3203 for index in range(3203)]
    expected_audio = [
        struct.pack("<3203h", *(sign * sample for sample in samples)) for sign in (1, -1)
    ]
    try:
        for index, ws in enumerate(sockets):
            runs.append(_pipeline_run(
                f"run-{index}", conversation_id=f"chat-{index}", started_at=str(index + 1),
                context=None, stt_entity_id=entity.entity_id, device_id=f"satellite-{index}",
            ))
            hass.data.update(_hass_with_pipeline_runs(*runs).data)
            mic = MicStream()
            mic.put(PCM)
            mic.close()
            task = asyncio.create_task(entity.async_process_audio_stream(_metadata(), mic.chunks()))
            tasks.append(task)
            await asyncio.wait_for(ws.started.wait(), 1)

        for index, ws in enumerate(sockets):
            ws.push("session.input_transcript.delta", delta="Say something")
            audio = expected_audio[index]
            for payload in (audio[:1678], audio[1678:3796], audio[3796:]):
                ws.push("session.output_audio.delta", delta=base64.b64encode(payload).decode())
            ws.push("session.output_transcript.delta", delta=prefix)
            ws.push("session.output_transcript.delta", delta=f"Satellite {index}.")

        logs = [RecordingChatLog(), RecordingChatLog()]
        for index, task in enumerate(tasks):
            speech = await asyncio.wait_for(task, 1)
            result = await asyncio.wait_for(agent._async_handle_message(
                SimpleNamespace(text=speech.text, language="en", conversation_id=f"chat-{index}"),
                logs[index],
            ), 1)
            assert result.response.speech["plain"]["speech"] == prefix + f"Satellite {index}."
            assert "".join(logs[index].content) == prefix + f"Satellite {index}."

        # A transcript-only TTS request must not claim either pending turn.
        async def unbound_transcript():
            yield prefix

        unbound = await playback.async_stream_tts_audio(
            SimpleNamespace(message_gen=unbound_transcript(), options={})
        )
        unbound_data = b"".join([chunk async for chunk in unbound.data_gen])
        assert not any(expected in unbound_data for expected in expected_audio)

        for index in (1, 0):
            stream = run_streams[index]
            stream.async_set_message_stream(unbound_transcript())
            message_gen = stream._result_cache.result()
            response = await playback.async_stream_tts_audio(
                SimpleNamespace(message_gen=message_gen, options={})
            )
            chunks = [chunk async for chunk in response.data_gen]
            assert b"".join(chunks[1:]) == resample_24k_to_16k(expected_audio[index])
    finally:
        await manager.async_close_all()
        turns.clear()


async def test_hard_session_limit_closes_even_when_turn_never_finishes(monkeypatch):
    monkeypatch.setattr("gemini_live.runtime.TURN_SCOPED_SESSION_TIMEOUT", 0.02)
    ws = LiveSocket()
    client, _ = _client(ws)
    manager = LiveSessionManager(close_after_turn=True)
    with pytest.raises(TimeoutError):
        async with manager.acquire("chat", client, _config()):
            await asyncio.Event().wait()
    assert ws.closed
    assert ws.close_sent.is_set()


def _voice_pipeline(client, monkeypatch, **config):
    hass = FakeHass()
    entity, _, turns = _make_entity(hass, {
        "api_key": "test-key", "model": "gpt-live-1.2", "voice": "marin",
        "llm_hass_api": [], **config,
    }, GPTLiveSTT)
    manager = client.session_manager
    hass.data[DOMAIN][entity.entry.entry_id][GEMINI_SESSION_MANAGER_KEY] = manager
    _bind_client(entity, client)
    monkeypatch.setattr(
        "gemini_live.stt.active_pipeline_context",
        lambda *_: ("chat", "kitchen", Context(), None, "assist_satellite.kitchen", None),
    )
    return hass, entity, manager, turns


def _start_voice(entity):
    mic = MicStream()
    mic.put(PCM)
    mic.close()
    return asyncio.create_task(entity.async_process_audio_stream(_metadata(), mic.chunks()))


async def test_old_playback_cancellation_cannot_cancel_next_turn(monkeypatch):
    monkeypatch.setattr("gemini_live.openai_live._REPLY_GAP", 0.01)
    first, second = LiveSocket(), LiveSocket()
    client, _ = _client(first, second)
    hass, entity, manager, turns = _voice_pipeline(client, monkeypatch, keep_session_during_playback=False)
    result = _start_voice(entity)
    try:
        await asyncio.wait_for(first.started.wait(), 1)
        first.push("session.input_transcript.delta", delta="First")
        first.push("session.output_audio.delta", delta=AUDIO)
        speech = await asyncio.wait_for(result, 1)
        turn = turns.take_voice_turn("chat", speech.text)
        assert turn and turn.audio
        async with contextlib.aclosing(turn.audio.async_chunks()) as old_playback:
            assert await asyncio.wait_for(anext(old_playback), 1)
            await asyncio.wait_for(asyncio.gather(*hass.background_tasks), 1)
            result = _start_voice(entity)
            await asyncio.wait_for(second.started.wait(), 1)

        await asyncio.sleep(0)  # Let any scheduled cancellation reach the provider.
        second.push("session.input_transcript.delta", delta="Second")
        second.push("session.output_audio.delta", delta=AUDIO)
        assert (await asyncio.wait_for(result, 1)).text == "Second"
    finally:
        await manager.async_close_all()
        await asyncio.gather(*hass.background_tasks, return_exceptions=True)
        turns.clear()


@pytest.mark.parametrize(
    "outcome", [
        "reuse", "off", "expiry", "wav-eof", "remote-close", "unload",
        "hard-deadline", "silent-wake", "cut", "retired", "budget", "recall-off", "satellite-idle",
    ],
)
async def test_playback_hold_finishes_assist_before_closing_socket(monkeypatch, outcome):
    monkeypatch.setattr("gemini_live.openai_live._REPLY_GAP", 0.02)
    monkeypatch.setattr("gemini_live.openai_live._PLAYBACK_HOLD_LIMIT", 0.4)
    if outcome == "hard-deadline":
        monkeypatch.setattr("gemini_live.runtime.TURN_SCOPED_SESSION_TIMEOUT", 0.25)
    if outcome == "cut":
        monkeypatch.setattr("gemini_live.openai_live._ABORT_HANDOFF_LIMIT", 0.15)
    ws = LiveSocket(final_seconds=8)
    options = {"context_expiry": 0} if outcome == "recall-off" else {}
    client, http = _client(
        ws, budget={"limit_day_tokens": 7} if outcome == "budget" else None, **options,
    )
    if outcome == "satellite-idle":
        client.meter.hass.states = SimpleNamespace(get=lambda _: SimpleNamespace(state="processing"))
        unsubscribe = Mock()
        watch = Mock(return_value=unsubscribe)
        monkeypatch.setattr("gemini_live.openai_live.async_track_state_change_event", watch)
    config = {CONF_KEEP_SESSION_DURING_PLAYBACK: True} if outcome != "off" else {}
    hass, entity, manager, turns = _voice_pipeline(client, monkeypatch, **config)
    scope = voice_history_key("chat", "kitchen", None)
    try:
        async with asyncio.timeout(3):
            first = _start_voice(entity)
            await ws.started.wait()
            if outcome == "retired":
                manager.retire_session("chat")
            elif outcome == "budget":
                client.meter.add(tokens=7)
            ws.push("session.input_transcript.delta", delta="First", start_ms=100, end_ms=300)
            ws.push("session.output_audio.delta", delta=AUDIO)
            old = turns.take_voice_turn("chat", (await first).text)
            # The producer and Intent transcript finish even without a WAV reader.
            await hass.background_tasks[-1]
            assert [chunk async for chunk in old.assistant_text_stream.async_chunks()]
            if outcome in ("off", "retired", "budget", "recall-off"):
                assert ws.close_sent.is_set()
            else:
                held = manager._scope_turns[scope]
                assert held.task.done() and held.held is not None
                assert 0 < held.expires.when() - asyncio.get_running_loop().time() <= 0.4
                if outcome == "hard-deadline":
                    assert held.expires.when() == held.session._session_due
                assert not ws.close_sent.is_set()
            if outcome == "reuse":
                async with contextlib.aclosing(old.audio.async_chunks()) as old_reader:
                    assert await anext(old_reader) == PCM
                    second = _start_voice(entity)
                    while not held.session._handoff_mic_sent or not held.session._handoff:
                        await asyncio.sleep(0)
                assert not ws.close_sent.is_set()  # A stale reader cannot close the adopted socket.
                ws.push("session.input_transcript.delta", delta="Second", start_ms=800, end_ms=1000)
                ws.push("session.output_audio.delta", delta=AUDIO)
                assert (await second).text == "Second"
                await hass.background_tasks[-1]
            elif outcome == "satellite-idle":
                _, entity_id, changed = watch.call_args.args
                assert entity_id == "assist_satellite.kitchen"
                def transition(old, new):
                    changed(SimpleNamespace(data={
                        "old_state": SimpleNamespace(state=old),
                        "new_state": SimpleNamespace(state=new),
                    }))
                transition("processing", "responding")
                assert held.held is not None
                transition("responding", "idle")
                assert held.held is None
                unsubscribe.assert_called_once_with()
                await asyncio.wait_for(ws.close_sent.wait(), 0.2)
            elif outcome == "wav-eof":
                assert [chunk async for chunk in old.audio.async_chunks()] == [PCM]
                assert not ws.close_sent.is_set()
            elif outcome == "expiry":
                terminal = {"type": "response.completed", "response": {
                    "id": "late-backend", "usage": {"total_tokens": 3},
                }}
                ws.push("response.event", event=terminal)
                ws.trailing.append(("response.event", {"event": terminal}))
                while client.meter.snapshot().get("day_tokens", 0) != 3:
                    await asyncio.sleep(0)
                assert not ws.close_sent.is_set()
            elif outcome == "silent-wake":
                mic = MicStream()
                mic.put(bytes(len(PCM)))
                mic.close()
                await entity.async_process_audio_stream(_metadata(), mic.chunks())
            elif outcome == "cut":
                deadline = held.expires.when()
                old.on_cancel(asyncio.CancelledError())
                assert held.expires.when() < deadline
                assert 0 < held.expires.when() - asyncio.get_running_loop().time() <= 0.15
                assert [chunk async for chunk in old.audio.async_chunks()] == []
            elif outcome == "remote-close":
                ws.push("session.closed", reason="remote_hangup", usage={"seconds": 8})
                await asyncio.wait_for(ws.transport_closed.wait(), 0.2)
                assert not ws.close_sent.is_set()
            elif outcome == "unload":
                await manager.async_close_all()
            await ws.transport_closed.wait()
            assert http.ws_connect.await_count == 1
            assert client.meter.snapshot()["day_voice_seconds"] == 8
            if outcome == "expiry":
                assert client.meter.snapshot()["day_tokens"] == 3
    finally:
        await manager.async_close_all()
        await asyncio.gather(*hass.background_tasks, return_exceptions=True)
        turns.clear()


@pytest.mark.parametrize(
    "boundary", ["mid-input", "stt-abort", "settled-abort", "generating", "playing"],
)
async def test_cut_reply_keeps_context_on_same_satellite_with_new_ha_id(monkeypatch, boundary):
    monkeypatch.setattr("gemini_live.openai_live.OpenAILiveSession.can_handoff", False)
    monkeypatch.setattr("gemini_live.openai_live._REPLY_GAP", 0.02 if boundary == "playing" else 10)
    settled = boundary in ("playing", "settled-abort")
    first = LiveSocket(final_seconds=5 if settled else None)
    second = LiveSocket(final_seconds=7)
    client, _ = _client(first, second)
    hass, entity, manager, turns = _voice_pipeline(
        client, monkeypatch, llm_hass_api=["assist"], keep_session_during_playback=False,
    )
    monkeypatch.setattr("gemini_live.stt.active_pipeline_context", active_pipeline_context)
    call = AsyncMock(return_value={"success": True})
    api = SimpleNamespace(tools=[], api_prompt="", custom_serializer=None, async_call_tool=call)
    monkeypatch.setattr("gemini_live.stt._async_load_selected_llm_apis", AsyncMock(return_value=api))
    context = Context(user_id="alice")

    def wake(conversation_id, *, close_mic=True):
        run = _pipeline_run(
            conversation_id, conversation_id=conversation_id, started_at=conversation_id,
            context=context, stt_entity_id=entity.entity_id, device_id="kitchen",
        )
        hass.data.update(_hass_with_pipeline_runs(run).data)
        mic = MicStream()
        mic.put(PCM)
        if close_mic:
            mic.close()
        return asyncio.create_task(entity.async_process_audio_stream(_metadata(), mic.chunks()))

    playback = None
    try:
        async with asyncio.timeout(3):
            current = wake("old-chat", close_mic=boundary != "mid-input")
            await first.started.wait()
            first.push("session.input_transcript.delta", delta="Tell me about Mars.")
            if boundary in ("mid-input", "stt-abort", "settled-abort"):
                while not first.frames.empty():
                    await asyncio.sleep(0)
                current.cancel("satellite_abort")
                with pytest.raises(asyncio.CancelledError):
                    await current
            else:
                first.push("session.output_transcript.delta", delta="Mars is red.")
                first.push("session.output_audio.delta", delta=AUDIO)
                first.push("session.output_audio.delta", delta=AUDIO)
                speech = await current
                turn = turns.take_voice_turn("old-chat", speech.text)
                playback = turn.audio.async_chunks()
                assert await anext(playback) == PCM
            if settled:
                await asyncio.gather(*hass.background_tasks, return_exceptions=True)
                assert first.closed

            monkeypatch.setattr("gemini_live.openai_live._REPLY_GAP", 0.02)
            next_turn = wake("new-chat")
            await second.started.wait()
            expected = [] if boundary == "mid-input" else [("user", "Tell me about Mars.")]
            if boundary == "playing":
                expected.append(("assistant", "Mars is red."))
            assert [
                (item["role"], item["content"][0]["text"]) for item in second.sent[0]["session"]["input"]
            ] == expected

            if not settled:
                # The new socket got its context before the old usage arrived.
                await first.close_sent.wait()
                assert not first.closed
                first.push("session.output_transcript.delta", delta=" Never played.")
                first.backend("response.output_item.done", item={
                    "type": "function_call", "name": "HassTurnOn", "call_id": "late",
                    "arguments": "{}",
                })
                first.backend("response.completed", response={"id": "late-response"})

            assert all(event["type"] != "response.item.create" for event in second.sent)
            if playback is not None:
                await playback.aclose()
                playback = None
            second.push("session.input_transcript.delta", delta="How large is it?")
            second.push("session.output_audio.delta", delta=AUDIO)
            assert (await next_turn).text == "How large is it?"
            await hass.background_tasks[-1]
            if not settled:
                # The older socket can settle even after the newer turn is saved.
                assert not first.closed
                first.push("session.closed", reason="close_requested", usage={"seconds": 5})
            await asyncio.gather(*hass.background_tasks, return_exceptions=True)
            # Closing the old playback reader can cancel the producer again;
            # the shielded socket close still settles usage independently.
            await first.transport_closed.wait()
            assert first.closed and second.closed
            assert client.meter.snapshot()["day_voice_seconds"] == 12
            call.assert_not_awaited()
            history, _ = manager._history[voice_history_key("new-chat", "kitchen", "alice")]
            assert [
                (item["role"], item["content"][0]["text"]) for turn in history for item in turn
            ] == [*expected, ("user", "How large is it?")]
    finally:
        if playback is not None:
            await playback.aclose()
        await manager.async_close_all()
        await asyncio.gather(*hass.background_tasks, return_exceptions=True)
        turns.clear()


@pytest.mark.parametrize(
    "ordering", [
        "overlap", "abort-first", "intent-abort", "expired", "unmarked", "cancelling",
        "playback-cut", "unmarked-expired", "browser", "different-satellite",
        "no-input", "wrong-user", "unload", "changed-context", "recall-off", "retired", "retire-during-claim",
    ],
)
async def test_assist_interrupts_active_gpt_live_session(monkeypatch, ordering, caplog):
    from homeassistant.components import assist_pipeline

    caplog.set_level("DEBUG", logger=HANDOFF_LOGGER.name)
    monkeypatch.setattr("gemini_live.openai_live._REPLY_GAP", 0.06)
    if ordering in ("expired", "unmarked-expired", "wrong-user"):
        monkeypatch.setattr("gemini_live.openai_live._ABORT_HANDOFF_LIMIT", 0.1)
    old, fresh = LiveSocket(final_seconds=5), LiveSocket(final_seconds=7)
    options = {"context_expiry": 0} if ordering == "recall-off" else {}
    client, http = _client(old, fresh, **options)
    hass, entity, manager, turns = _voice_pipeline(client, monkeypatch, llm_hass_api=["assist"])
    satellite_id = None if ordering == "browser" else "assist_satellite.kitchen"
    context = ["old-chat", "kitchen", Context(user_id="alice"), None, satellite_id, None]
    monkeypatch.setattr("gemini_live.stt.active_pipeline_context", lambda *_: tuple(context))
    call = AsyncMock(return_value={"success": True})
    api = SimpleNamespace(tools=[], api_prompt="", custom_serializer=None, async_call_tool=call)
    monkeypatch.setattr("gemini_live.stt._async_load_selected_llm_apis", AsyncMock(return_value=api))
    scope = voice_history_key("old-chat", "kitchen", "alice")
    playback = None
    try:
        async with asyncio.timeout(3):
            first = _start_voice(entity)
            await old.started.wait()
            if ordering != "no-input":
                old.push("session.input_transcript.delta", delta="First", start_ms=100, end_ms=300)
            if ordering in ("overlap", "changed-context", "recall-off", "cancelling", "retire-during-claim", "playback-cut"):
                old.push("session.output_audio.delta", delta=AUDIO)
                old.push("session.output_audio.delta", delta=AUDIO)
                result = await first
                turn = turns.take_voice_turn("old-chat", result.text)
                playback = turn.audio.async_chunks()
                assert await anext(playback) == PCM
                if ordering == "playback-cut":
                    await playback.aclose()
                    assert manager._scope_turns[scope].held is not None
            else:
                # The ESPHome abort cancels the real Assist STT entry point
                # before the new run starts reading its microphone.
                while True:
                    scoped = manager._scope_turns[scope]
                    if scoped.session and (
                        scoped.session.can_handoff or (
                            ordering == "no-input" and scoped.session._input_ended_at is not None
                        )
                    ):
                        break
                    await asyncio.sleep(0)
                reason = (
                    getattr(assist_pipeline, "SATELLITE_ABORT", None)
                    if ordering not in ("unmarked", "unmarked-expired", "browser") else None
                )
                if ordering == "intent-abort":
                    old.push("session.output_audio.delta", delta=AUDIO)
                    result = await first
                    agent = GPTLiveConversationAgent(hass, entity.entry)
                    agent.entity_id = "conversation.gpt_live"
                    intent = asyncio.create_task(agent._async_handle_message(
                        SimpleNamespace(text=result.text, language="en", conversation_id="old-chat"),
                        RecordingChatLog(),
                    ))
                    while any(getattr(item.key, "user_text", None) == result.text for item in turns._pending):
                        await asyncio.sleep(0)
                    intent.cancel(reason)
                    first = intent
                else:
                    first.cancel(reason)
                with pytest.raises(asyncio.CancelledError):
                    await first
                if ordering not in ("no-input", "browser"):
                    assert not old.close_sent.is_set()
                    assert scoped.expires is not None
                    deadline = scoped.expires
                    manager.hold_voice_turn(scoped.task)
                    assert scoped.expires is deadline
                if ordering == "unload":
                    await manager.async_close_all()
                    assert old.closed and client.meter.snapshot()["day_voice_seconds"] == 5
                    return
                if ordering == "retired":
                    manager.retire_session("old-chat")
                if ordering in ("expired", "unmarked-expired", "no-input", "retired", "browser"):
                    await old.transport_closed.wait()
                    assert http.ws_connect.await_count == 1
            reuse = ordering in ("overlap", "abort-first", "intent-abort", "unmarked", "cancelling", "playback-cut")
            target = old if reuse else fresh
            context[0] = "old-chat" if ordering == "abort-first" else "new-chat"
            if ordering == "wrong-user":
                context[2] = Context(user_id="bob")
            if ordering == "different-satellite":
                context[4] = "assist_satellite.other"
            if ordering == "changed-context":
                api.api_prompt = "private dynamic prompt"
            if ordering in ("cancelling", "retire-during-claim"):
                old_turn = manager._scope_turns[scope]
                acquire = manager.acquire

                @contextlib.asynccontextmanager
                async def acquire_after_cancel(*args, **kwargs):
                    assert old_turn.held is None and old_turn.task.cancel()
                    assert old_turn.task.cancelling()
                    if ordering == "retire-during-claim":
                        stop_playback = old_turn.stop_playback

                        def stop_and_retire():
                            stop_playback()
                            asyncio.get_running_loop().call_soon(manager.retire_session, "old-chat")

                        old_turn.stop_playback = stop_and_retire
                    async with acquire(*args, **kwargs) as session:
                        yield session

                monkeypatch.setattr(manager, "acquire", acquire_after_cancel)
            second = _start_voice(entity)
            if reuse:
                while True:
                    scoped = manager._scope_turns[scope]
                    if scoped.session and scoped.session._handoff and scoped.session._handoff_mic_sent:
                        break
                    await asyncio.sleep(0)
                old.push("session.output_audio.delta", delta=base64.b64encode(PCM + b"\x01").decode())
                old.push("session.output_transcript.delta", delta="Discard this.")
                old.push("session.delegation.created", offset_ms=200, delegation={
                    "id": "stale", "response_id": "old-response",
                })
                old.backend("response.output_item.done", delegation_id="stale", response_id="old-response", item={
                    "type": "function_call", "name": "HassTurnOn", "call_id": "stale-call", "arguments": "{}",
                })
                if playback is not None:
                    assert await anext(playback, None) is None
            else:
                await fresh.started.wait()
                seed = fresh.sent[0]["session"]["input"]
                if ordering in ("no-input", "wrong-user", "recall-off"):
                    assert not seed
                else:
                    assert seed[0]["content"][0]["text"] == "First"
            target.push("session.input_transcript.delta", delta="Second", start_ms=800, end_ms=1000)
            if reuse:
                for _ in range(2):
                    old.backend(
                        "response.completed", delegation_id="stale",
                        response={"id": "old-response", "usage": {"total_tokens": 9}},
                    )
            if ordering == "overlap":
                old.push("session.delegation.created", offset_ms=1000, delegation={
                    "id": "new", "response_id": "new-response",
                })
                old.backend(
                    "response.output_item.done", delegation_id="new", response_id="new-response",
                    item={"type": "function_call", "name": "HassTurnOn", "call_id": "new-call", "arguments": "{}"},
                )
                old.backend(
                    "response.completed", delegation_id="new",
                    response={"id": "new-response", "usage": {"total_tokens": 1}},
                )
                while not any(frame["type"] == "response.create" for frame in old.sent):
                    await asyncio.sleep(0)
                old.backend(
                    "response.completed", delegation_id="new",
                    response={"id": "new-continuation", "usage": {"total_tokens": 1}},
                )
            target.push("session.output_transcript.delta", delta="New reply.")
            reply = base64.b64encode(b"\x02" + PCM).decode() if reuse else AUDIO
            target.push("session.output_audio.delta", delta=reply)
            result = await second
            assert result.text == "Second"
            turn = turns.take_voice_turn(context[0], result.text)
            assert [chunk async for chunk in turn.audio.async_chunks()] == [PCM]
            await target.transport_closed.wait()
            await old.transport_closed.wait()
            assert http.ws_connect.await_count == (1 if reuse else 2)
            assert [event["type"] for event in old.sent].count("session.start") == 1
            assert [event["type"] for event in old.sent].count("session.close") == 1
            input_frames = [
                base64.b64decode(event["audio"])
                for event in old.sent if event["type"] == "session.input_audio.append"
            ]
            assert b"".join(frame for frame in input_frames if any(frame)) == (
                resample_16k_to_24k(PCM) * (2 if reuse else 1)
            )
            assert client.meter.snapshot()["day_voice_seconds"] == (5 if reuse else 12)
            assert client.meter.snapshot()["day_connections"] == (1 if reuse else 2)
            tokens = (9 if reuse else 0) + (2 if ordering == "overlap" else 0)
            assert client.meter.snapshot().get("day_tokens", 0) == tokens
            assert [
                event["item"]["call_id"] for event in old.sent if event["type"] == "response.item.create"
            ] == (["new-call"] if ordering == "overlap" else [])
            assert call.await_count == int(ordering == "overlap")
            handoff_log = "\n".join(
                record.getMessage() for record in caplog.records if record.name == HANDOFF_LOGGER.name
            )
            assert f"socket={'reused' if reuse else 'new'}" in handoff_log
            if ordering == "changed-context":
                assert "signature_matches=False changed_fields=backend_context" in handoff_log
            if ordering in ("expired", "unmarked-expired"):
                assert "held socket closed: deadline" in handoff_log
            if ordering in ("retired", "retire-during-claim"):
                assert "held socket closed: session retired" in handoff_log
            if ordering == "unmarked":
                assert "STT cancelled: satellite_abort=False" in handoff_log
            for private_value in ("old-chat", "new-chat", "kitchen", "alice", "test-key", "private dynamic prompt"):
                assert private_value not in handoff_log
    finally:
        if playback is not None:
            await playback.aclose()
        await manager.async_close_all()
        await asyncio.gather(*hass.background_tasks, return_exceptions=True)
        turns.clear()


async def test_interrupt_during_tool_does_not_block_next_delegation(monkeypatch):
    """The cancelled tool never sends a continuation, but its usage still counts."""
    monkeypatch.setattr("gemini_live.openai_live._REPLY_GAP", 0.02)
    ws = LiveSocket()
    client, _ = _client(ws)
    async with client.connect(_config()) as live:
        await live.send_audio(PCM)
        await live.end_audio()
        ws.push("session.input_transcript.delta", delta="First", start_ms=100, end_ms=200)
        ws.push("session.delegation.created", delegation={"id": "old", "response_id": "r1"})
        ws.backend("response.output_item.done", delegation_id="old", response_id="r1", item={
            "type": "function_call", "name": "HassTurnOn", "call_id": "c1", "arguments": "{}",
        })
        ws.backend("response.completed", delegation_id="old", response={
            "id": "r1", "usage": {"total_tokens": 3},
        })
        async with contextlib.aclosing(live.receive()) as first:
            assert (await anext(first)).input_transcript
            assert (await anext(first)).tool_calls
        assert live.can_handoff
        live.stop_silence()
        await live.start_handoff()
        await live.send_audio(PCM)
        await live.end_audio()
        ws.push("session.input_transcript.delta", delta="Second", start_ms=300, end_ms=400)
        ws.push("session.delegation.created", delegation={"id": "new", "response_id": "r2"}, offset_ms=500)
        ws.backend("response.completed", delegation_id="new", response={
            "id": "r2", "usage": {"total_tokens": 4},
        })
        ws.push("session.output_audio.delta", delta=AUDIO)
        async with asyncio.timeout(1):
            events = [event async for event in live.receive()]
        assert events[-1].turn_complete
        assert client.meter.snapshot()["day_tokens"] == 7


@pytest.mark.parametrize("ordering", ["old-first", "new-first", "drain", "missing"])
@pytest.mark.parametrize("named", [True, False])
async def test_interrupted_backend_never_blocks_replacement(monkeypatch, ordering, named):
    """Only the new turn controls completion. Both turns still count toward usage."""
    monkeypatch.setattr("gemini_live.openai_live._DELEGATION_TIMEOUT", 0.3)
    ws = LiveSocket()
    client, _ = _client(ws, reply_pause=0.02, budget={"limit_day_tokens": 100})
    old = {"id": "old"}
    if named:
        old["response_id"] = "r1"
    terminal = {
        "delegation_id": "old",
        "event": {"type": "response.completed", "response": {
            "id": "r1", "usage": {"total_tokens": 3},
        }},
    }
    async with client.connect(_config()) as live:
        await live.send_audio(PCM)
        await live.end_audio()
        ws.push("session.input_transcript.delta", delta="First", start_ms=100, end_ms=200)
        ws.push("session.delegation.created", delegation=old)
        ws.push("session.output_audio.delta", delta=AUDIO)
        async with contextlib.aclosing(live.receive()) as first:
            assert (await anext(first)).input_transcript
            assert (await anext(first)).audio
        assert live.can_handoff
        live.stop_silence()
        await live.start_handoff()
        await live.send_audio(PCM)
        await live.end_audio()
        ws.push("session.input_transcript.delta", delta="Second", start_ms=300, end_ms=400)
        ws.push("session.delegation.created", delegation={"id": "new", "response_id": "r2"}, offset_ms=500)
        ws.backend("response.output_item.done", delegation_id="old", item={
            "type": "function_call", "name": "HassTurnOn", "call_id": "stale", "arguments": "{}",
        })
        if ordering == "old-first":
            ws.push("response.event", **terminal)
        ws.backend("response.completed", delegation_id="new", response={
            "id": "r2", "usage": {"total_tokens": 4},
        })
        ws.push("session.output_audio.delta", delta=AUDIO)
        if ordering == "new-first":
            ws.push("response.event", **terminal)
        if ordering != "missing":
            ws.trailing.extend([("response.event", terminal)] * 2)
        async with asyncio.timeout(1):
            events = [event async for event in live.receive()]
        assert events[-1].turn_complete and not any(event.tool_calls for event in events)
        assert [event.audio for event in events if event.audio] == [PCM]
    usage = client.meter.snapshot()
    assert usage["day_delegated_responses"] == (1 if ordering == "missing" else 2)
    if ordering == "missing":
        assert usage["budget_blocked"] == "yes"
    else:
        assert usage["day_tokens"] == 7 and usage["budget_blocked"] == "no"


async def test_background_transcript_does_not_extend_first_reply_timeout():
    ws = LiveSocket()
    client, _ = _client(ws, first_reply_timeout=0.05)
    async with client.connect(_config()) as live:
        await live.send_audio(PCM)
        await live.end_audio()
        ws.push("session.input_transcript.delta", delta="background conversation")
        async with asyncio.timeout(1), contextlib.aclosing(live.receive()) as events:
            assert (await anext(events)).input_transcript
            with pytest.raises(OpenAILiveError, match="did not produce speech"):
                await anext(events)
    assert ws.closed and client.meter.snapshot()["day_voice_seconds"] == 4


async def test_output_transcript_extends_pause_even_with_display_disabled():
    ws = LiveSocket()
    client, _ = _client(ws, reply_pause=0.15)
    async with client.connect(_config(transcribe_output=False)) as live:
        await live.send_audio(PCM)
        await live.end_audio()
        ws.push("session.output_audio.delta", delta=AUDIO)
        async with contextlib.aclosing(live.receive()) as events:
            assert (await anext(events)).audio == PCM
            second = asyncio.create_task(anext(events))
            await asyncio.sleep(0.1)
            ws.push("session.output_transcript.delta", delta="and then")
            await asyncio.sleep(0.09)
            ws.push("session.output_audio.delta", delta=AUDIO)
            assert (await asyncio.wait_for(second, 1)).audio == PCM


async def test_quiet_initial_speech_and_calibrated_follow_up(monkeypatch):
    """Use the existing device profile only after the first spoken command."""
    ws = LiveSocket()
    client, http = _client(ws, reply_pause=0.02)
    hass, entity, manager, turns = _voice_pipeline(
        client, monkeypatch, follow_up_sensitivity="normal",
    )
    try:
        # A quiet onset just above 0.1% must open immediately, without
        # mistaking the speaker for a constant noise floor.
        mic = MicStream()
        quiet_speech = struct.pack("<hh", 50, -50) * 1600
        mic.put(quiet_speech)
        pending = asyncio.create_task(entity.async_process_audio_stream(_metadata(), mic.chunks()))
        await asyncio.wait_for(ws.started.wait(), 1)
        mic.put(PCM * 3)
        mic.close()
        async with asyncio.timeout(1):
            while sum(frame["type"] == "session.input_audio.append" for frame in ws.sent) < 8:
                await asyncio.sleep(0)
        ws.push("session.input_transcript.delta", delta="Hello")
        ws.push("session.output_audio.delta", delta=AUDIO)
        result = await asyncio.wait_for(pending, 1)
        await asyncio.gather(*hass.background_tasks)
        turn = turns.take_voice_turn("chat", result.text)
        profile = turn.speech_profile
        assert profile.device_id == "kitchen"
        assert profile.noise == pytest.approx(50 * 100 / 32768)
        assert profile.speech == pytest.approx(1024 * 100 / 32768)
        manager.set_follow_up_profile("chat", profile)
        follow_up = MicStream()
        follow_up.put(struct.pack("<hh", 100, -100) * 8000)
        follow_up.close()
        await asyncio.wait_for(entity.async_process_audio_stream(_metadata(), follow_up.chunks()), 1)
        assert http.ws_connect.await_count == 1
    finally:
        await manager.async_close_all()
        turns.clear()


@pytest.mark.parametrize("recognized", [False, True])
async def test_short_false_wake_deadline_only_for_unrecognized_audio(monkeypatch, recognized):
    monkeypatch.setattr("gemini_live.openai_live._NO_SPEECH_TIMEOUT", 0.04)
    monkeypatch.setattr("gemini_live.openai_live._REPLY_GAP", 0.01)
    ws = LiveSocket()
    client, _ = _client(ws)
    async with client.connect(_config()) as live:
        await live.send_audio(PCM)
        await live.end_audio()
        ws.push("session.input_transcript.delta", delta="Hello" if recognized else " ")
        ws.push("session.output_audio.delta", delta=QUIET)
        async with contextlib.aclosing(live.receive()) as events:
            assert (await anext(events)).input_transcript
            next_event = asyncio.create_task(anext(events))
            if recognized:
                await asyncio.sleep(0.08)
                assert not ws.close_sent.is_set()
                ws.push("session.output_audio.delta", delta=AUDIO)
                assert (await asyncio.wait_for(next_event, 1)).audio == PCM
                next_event = asyncio.create_task(anext(events))
            assert (await asyncio.wait_for(next_event, 1)).turn_complete
            assert ws.close_sent.is_set()
    assert client.meter.snapshot()["day_voice_seconds"] == ws.final_seconds


async def test_wav_onset_sends_pcm_without_unwrapping_it_again(monkeypatch):
    monkeypatch.setattr("gemini_live.openai_live._REPLY_GAP", 0.01)
    ws = LiveSocket()
    client, _ = _client(ws)
    hass, entity, manager, turns = _voice_pipeline(client, monkeypatch)
    pcm = b"RIFFdata" + bytes(4) + PCM
    mic = MicStream()
    mic.put(pcm_to_wav(pcm, 16000))
    mic.close()
    result = asyncio.create_task(entity.async_process_audio_stream(_metadata(), mic.chunks()))
    try:
        await asyncio.wait_for(ws.started.wait(), 1)
        ws.push("session.output_audio.delta", delta=AUDIO)
        await asyncio.wait_for(result, 1)
        await asyncio.wait_for(asyncio.gather(*hass.background_tasks), 1)
        chunks = (
            base64.b64decode(event["audio"])
            for event in ws.sent if event["type"] == "session.input_audio.append"
        )
        assert b"".join(chunk for chunk in chunks if any(chunk)) == resample_16k_to_24k(pcm)
    finally:
        await manager.async_close_all()
        turns.clear()


async def test_stt_ignores_quiet_onset_and_tail_but_keeps_short_pauses(monkeypatch):
    monkeypatch.setattr("gemini_live.openai_live._REPLY_GAP", 0.035)
    ws = LiveSocket()
    client, _ = _client(ws, response_timeout=0.25)
    hass, entity, manager, turns = _voice_pipeline(
        client, monkeypatch, response_timeout=0.25, keep_session_during_playback=False,
    )
    result = _start_voice(entity)
    try:
        await asyncio.wait_for(ws.started.wait(), 1)
        ws.push("session.output_audio.delta", delta=QUIET)
        await asyncio.sleep(0.06)
        assert not result.done() and not ws.close_sent.is_set()
        ws.push("session.input_transcript.delta", delta="Hello")
        for delta in (AUDIO, QUIET, AUDIO):
            ws.push("session.output_audio.delta", delta=delta)
        # Paced silence must not prevent closure, even without a packet gap.
        for _ in range(12):
            ws.push("session.output_audio.delta", delta=QUIET)
            await asyncio.sleep(0.008)
            if ws.close_sent.is_set():
                break
        assert ws.close_sent.is_set()
        speech = await asyncio.wait_for(result, 1)
        turn = turns.take_voice_turn("chat", speech.text)
        assert b"".join([chunk async for chunk in turn.audio.async_chunks()]) == PCM + QUIET_PCM + PCM
    finally:
        await manager.async_close_all()
        turns.clear()


@pytest.mark.parametrize("quiet_pcm", [False, True], ids=["no-deltas", "quiet-pcm"])
async def test_assist_wav_keeps_speech_after_a_slow_pause(monkeypatch, quiet_pcm):
    ws = LiveSocket()
    client, _ = _client(ws)
    hass, entity, manager, turns = _voice_pipeline(client, monkeypatch, keep_session_during_playback=False)
    playback = GPTLiveTTS(entity.entry)
    playback.hass = hass
    playback._attr_name = "GPT Live"
    monkeypatch.setattr(playback, "async_write_ha_state", lambda: None)
    monkeypatch.setattr(ha_tts, "get_engine_instance", lambda *_: playback)
    hass.bus = SimpleNamespace(async_listen_once=Mock())
    core_tts = ha_tts.SpeechManager(hass, False, "", 300)
    core_tts.token_to_stream_cleanup = core_tts.memcache_cleanup = SimpleNamespace(schedule=Mock())
    stream = core_tts.async_create_result_stream(
        "tts.gpt_live", language="en",
        options={ha_tts.ATTR_PREFERRED_FORMAT: "wav", ha_tts.ATTR_PREFERRED_SAMPLE_RATE: 24000},
    )
    view = ha_tts.TextToSpeechView(core_tts)
    app = web.Application()

    async def get_audio(request):
        return await view.get(request, request.match_info["token"])

    app.router.add_get(view.url, get_audio)
    result = _start_voice(entity)
    try:
        async with asyncio.timeout(12), TestClient(TestServer(app), version=HttpVersion10) as http:
            await ws.started.wait()
            ws.push("session.input_transcript.delta", delta="Count slowly.")
            ws.push("session.output_audio.delta", delta=AUDIO)
            speech = await result
            turn = turns.take_voice_turn("chat", speech.text)
            agent = GPTLiveConversationAgent(hass, entity.entry)
            agent._bind_audio(turns, turn.audio, stream)

            async with http.get(stream.url, headers={"Connection": "close"}) as response:
                assert response.status == 200
                first = await response.content.readexactly(44 + len(PCM))
                assert first[:4] == b"RIFF" and first[44:] == PCM
                # 3.4 seconds of silence must survive the old three-second cutoff.
                silence = bytes(9600)  # 200 ms of 24 kHz mono PCM16.
                for _ in range(17):
                    await asyncio.sleep(0.2)
                    if quiet_pcm:
                        ws.push("session.output_audio.delta", delta=base64.b64encode(silence).decode())
                assert not ws.close_sent.is_set()
                second = b"\x00\x08" * 3200
                ws.push("session.output_audio.delta", delta=base64.b64encode(second).decode())
                assert await response.read() == (silence * 17 if quiet_pcm else b"") + second

            await asyncio.gather(*hass.background_tasks)
            assert ws.closed
            assert [event["type"] for event in ws.sent].count("session.close") == 1
            assert client.meter.snapshot()["day_voice_seconds"] == 4
    finally:
        await manager.async_close_all()
        await asyncio.gather(*hass.background_tasks, return_exceptions=True)
        turns.clear()


@pytest.mark.parametrize("rate", [16000, 24000, 48000], ids=["esphome-speaker", "native", "hassmic-http"])
async def test_assist_streams_progress_while_a_tool_is_pending(monkeypatch, rate):
    # Load Core's dependency-free parser without bootstrapping ESPHome.
    parser_path = Path(ha_tts.__file__).parents[1] / "esphome" / "wav_parser.py"
    spec = spec_from_file_location("esphome_wav_parser", parser_path)
    parser = module_from_spec(spec)
    spec.loader.exec_module(parser)
    monkeypatch.setattr("gemini_live.openai_live._REPLY_GAP", 0.01)
    monkeypatch.setattr("gemini_live.openai_live._DELEGATED_REPLY_GAP", 0.01)
    ws = LiveSocket(final_seconds=None)
    samples = struct.pack("<6553h", *(1000 + (index * 3571) % 6553 for index in range(6553)))
    first, rest = samples[:4600], samples[4600:]
    pause = b"\x10\x00" * 317
    repeated = rest[500:702]
    expected = first + repeated * 2 + pause + rest
    ws.trailing = [
        ("session.output_audio.delta", {"delta": base64.b64encode(payload).decode()})
        for payload in (rest[401:402], rest[402:3403], rest[3403:], QUIET_PCM)
    ]
    client, _ = _client(ws)
    hass, entity, manager, turns = _voice_pipeline(
        client, monkeypatch, transcribe=False, llm_hass_api=["assist"], keep_session_during_playback=False,
    )
    tool_started = asyncio.Event()
    release_tool = asyncio.Event()

    async def turn_off(_):
        tool_started.set()
        await release_tool.wait()
        return {"success": True}

    call = AsyncMock(side_effect=turn_off)
    api = SimpleNamespace(tools=[], api_prompt="", custom_serializer=None, async_call_tool=call)
    monkeypatch.setattr("gemini_live.stt._async_load_selected_llm_apis", AsyncMock(return_value=api))
    adapter_pcm = bytearray()
    add_chunk = AudioStream.add_chunk

    async def record_chunk(self, chunk, sample_rate):
        assert sample_rate == 24000
        assert len(chunk) % 2 == 0
        adapter_pcm.extend(chunk)
        await add_chunk(self, chunk, sample_rate)

    monkeypatch.setattr(AudioStream, "add_chunk", record_chunk)
    ffmpeg_bin = shutil.which("ffmpeg")
    if rate == 48000 and ffmpeg_bin is None:
        pytest.skip("ffmpeg is required for Core to render Hassmic's 48 kHz WAV")
    playback = GPTLiveTTS(entity.entry)
    playback.hass = hass
    playback._attr_name = "GPT Live"
    monkeypatch.setattr(playback, "async_write_ha_state", lambda: None)
    monkeypatch.setattr(ha_tts, "get_engine_instance", lambda *_: playback)
    hass.data[ffmpeg.DATA_FFMPEG] = SimpleNamespace(binary=ffmpeg_bin or "unused-for-matching-pcm")
    hass.bus = SimpleNamespace(async_listen_once=Mock())
    core_tts = ha_tts.SpeechManager(hass, False, "", 300)
    core_tts.token_to_stream_cleanup = core_tts.memcache_cleanup = SimpleNamespace(schedule=Mock())
    hass.data[ha_tts.DATA_TTS_MANAGER] = core_tts
    events = []
    streaming_started = asyncio.Event()

    def process_event(event):
        events.append(event)
        if (event.data or {}).get("tts_start_streaming"):
            streaming_started.set()

    playback_options = {
        ha_tts.ATTR_PREFERRED_FORMAT: "wav",
        ha_tts.ATTR_PREFERRED_SAMPLE_RATE: rate,
    }
    if rate == 48000:
        playback_options.update({
            ha_tts.ATTR_PREFERRED_SAMPLE_CHANNELS: 1,
            ha_tts.ATTR_PREFERRED_SAMPLE_BYTES: 2,
        })
    processor = _DefaultPipelineProcessor(SimpleNamespace(
        hass=hass,
        pipeline=SimpleNamespace(
            tts_engine="tts.gpt_live", tts_language="en", tts_voice=None,
            conversation_language="en", prefer_local_intents=False,
        ),
        audio_settings=SimpleNamespace(needs_processor=False),
        tts_audio_output="wav" if rate == 16000 else playback_options,
        context=Context(), device_id=None, satellite_id=None,
        process_event=process_event,
    ))
    await processor.prepare_text_to_speech()
    stream = processor.tts_stream
    run = _pipeline_run("speaker", conversation_id="chat", started_at="1", context=Context())
    run.events[0].data["tts_output"]["token"] = stream.token
    hass.data.update(_hass_with_pipeline_runs(run).data)
    monkeypatch.setattr("gemini_live.stt.active_pipeline_context", active_pipeline_context)
    agent = GPTLiveConversationAgent(hass, entity.entry)
    agent.entity_id = "conversation.gpt_live"
    agent._fire_conversation_entry = lambda *_: None
    processor.intent_agent = SimpleNamespace(id=agent.entity_id)
    processor._conversation_data = SimpleNamespace()
    processor._intent_agent_only = True
    hass.data[chat_session.DATA_CHAT_SESSION] = {}
    hass.data[chat_session.DATA_CHAT_SESSION_CLEANUP] = SimpleNamespace(schedule=Mock())

    async def converse(hass, **kwargs):
        return await agent._async_handle_message(
            ha_conversation.ConversationInput(**kwargs), current_chat_log.get(),
        )

    monkeypatch.setattr(ha_conversation, "async_converse", converse)
    result = _start_voice(entity)
    try:
        await asyncio.wait_for(ws.started.wait(), 1)
        instructions = ws.sent[0]["session"]["instructions"]
        assert "While the work is still pending" in instructions
        assert "Never claim success before the backend confirms it" in instructions
        if rate == 16000:
            ws.push("session.input_transcript.delta", delta="Turn the lights off.")
        ws.backend("response.created", response={"id": "lights"})
        ws.backend("response.output_item.done", response_id="lights", item={
            "type": "function_call", "name": "HassTurnOff", "call_id": "lights-off",
            "arguments": "{}",
        })
        ws.backend("response.completed", response={"id": "lights"})
        await asyncio.wait_for(tool_started.wait(), 1)
        # The provider sends its preamble only once the HA tool is blocked.
        # Split PCM samples at event boundaries, including into the close drain.
        for payload in (QUIET_PCM + first[:1], first[1:1380], first[1380:-1], first[-1:]):
            ws.push("session.output_audio.delta", delta=base64.b64encode(payload).decode())
        speech = await asyncio.wait_for(result, 1)
        if rate != 16000:
            assert speech.text.startswith("-- gemini live --")
        answer_task = asyncio.create_task(processor.recognize_intent(
            speech.text, "chat", None,
        ))
        await asyncio.wait_for(streaming_started.wait(), 1)

        app = web.Application()
        view = ha_tts.TextToSpeechView(core_tts)

        async def get_audio(request):
            assert request.version == HttpVersion10
            return await view.get(request, request.match_info["token"])

        app.router.add_get(view.url, get_audio)
        async with (
            TestClient(
                TestServer(app), version=HttpVersion10, timeout=ClientTimeout(total=5)
            ) as http,
            http.get(stream.url, headers={"Connection": "close"}) as response,
        ):
            assert response.status == 200 and "Transfer-Encoding" not in response.headers
            assert response.content_type in ("audio/wav", "audio/x-wav", "audio/vnd.wave")
            prefix = await response.content.readexactly(128)
            assert prefix[:4] == b"RIFF"
            assert prefix[44:] == PCMStreamResampler(rate).process(first, 24000)[:84]
            assert not answer_task.done() and not ws.close_sent.is_set()
            assert not any(event["type"] == "response.item.create" for event in ws.sent)
            async with http.get(stream.url, headers={"Connection": "close"}) as concurrent:
                assert concurrent.status == 200
                assert not ws.closed
                release_tool.set()
                async with asyncio.timeout(1):
                    while not any(event["type"] == "response.create" for event in ws.sent):
                        await asyncio.sleep(0)
                ws.backend("response.completed", response={"id": "result"})
                for payload in (repeated, repeated, pause, rest[:401]):
                    ws.push("session.output_audio.delta", delta=base64.b64encode(payload).decode())
                await asyncio.wait_for(ws.close_sent.wait(), 1)
                ws.push("session.closed", reason="close_requested", usage={"seconds": 4})
                audio, other = await asyncio.gather(response.read(), concurrent.read())
            audio = prefix + audio
            assert audio == other
            async with http.get(stream.url, headers={"Connection": "close"}) as replay:
                assert replay.status == 200 and await replay.read() == audio

        answer, _ = await answer_task
        await processor.text_to_speech(answer)
        assert [event.type for event in events[-2:]] == [PipelineEventType.TTS_START, PipelineEventType.TTS_END]
        tts_output = events[-1].data["tts_output"]
        assert tts_output["mime_type"] in ("audio/wav", "audio/x-wav", "audio/vnd.wave")
        result_stream = ha_tts.async_get_stream(hass, tts_output["token"])
        assert result_stream is stream and stream.extension == "wav"
        assert adapter_pcm == expected
        assert struct.unpack("<4sI4s4sIHHIIHH4sI", audio[:44]) == (
            b"RIFF", 0xFFFFFFFF, b"WAVE", b"fmt ", 16, 1, 1, rate, rate * 2, 2, 16,
            b"data", 0xFFFFFFFF,
        )

        async def body_chunks():
            for offset in range(0, len(audio), 1023):
                yield audio[offset : offset + 1023]

        pcm = bytearray()
        async for chunk, _ in parser.stream_wav(
            body_chunks(), expected_channels=1, expected_width=2, expected_sample_rate=rate,
        ):
            pcm.extend(chunk)
        resampler = PCMStreamResampler(rate)
        assert pcm == resampler.process(expected, 24000) + resampler.flush()
        assert len(audio) == 44 + len(pcm)
        call.assert_awaited_once()
    finally:
        await manager.async_close_all()
        await asyncio.gather(*hass.background_tasks, return_exceptions=True)
        turns.clear()


@pytest.mark.parametrize("quiet_audio", [False, True])
async def test_backend_tokens_without_audible_pcm_are_diagnosed(monkeypatch, caplog, quiet_audio):
    monkeypatch.setattr("gemini_live.openai_live._DELEGATED_REPLY_GAP", 0.01)
    ws = LiveSocket()
    client, _ = _client(ws)
    hass, entity, manager, turns = _voice_pipeline(client, monkeypatch)
    result = _start_voice(entity)
    try:
        await asyncio.wait_for(ws.started.wait(), 1)
        ws.backend("response.completed", response={"id": "backend", "usage": {"total_tokens": 2}})
        if quiet_audio:
            ws.push("session.output_audio.delta", delta=QUIET)
        assert (await asyncio.wait_for(result, 1)).text is None
        assert client.meter.snapshot()["day_delegated_tokens"] == 2
        assert f"provider_pcm_bytes={len(QUIET_PCM) if quiet_audio else 0} backend_responses=1" in caplog.text
    finally:
        await manager.async_close_all()
        await asyncio.gather(*hass.background_tasks, return_exceptions=True)
        turns.clear()


@pytest.mark.parametrize("end", ["result", "abort", "provider-close"])
async def test_live_tool_batches_stay_serial_and_cancel_with_the_turn(monkeypatch, end):
    monkeypatch.setattr("gemini_live.openai_live._REPLY_GAP", 0.02)
    monkeypatch.setattr("gemini_live.openai_live._DELEGATED_REPLY_GAP", 0.02)
    second_batch_received = asyncio.Event()

    class ToolSocket(LiveSocket):
        async def receive(self):
            message = await super().receive()
            if json.loads(message.data).get("event_id") == "second-terminal":
                second_batch_received.set()
            return message

    ws = ToolSocket(final_seconds=5)
    client, _ = _client(ws)
    hass, entity, manager, turns = _voice_pipeline(client, monkeypatch, llm_hass_api=["assist"])
    first_started = asyncio.Event()
    release_first = asyncio.Event()
    first_cancelled = asyncio.Event()

    async def call_tool(tool_input):
        if tool_input.tool_args["name"] == "first":
            first_started.set()
            try:
                await release_first.wait()
            except asyncio.CancelledError:
                first_cancelled.set()
                raise
        return {"success": True}

    call = AsyncMock(side_effect=call_tool)
    tool = SimpleNamespace(
        name="HassTurnOff", description="Turn off a light",
        parameters=SimpleNamespace(schema={}),
    )
    api = SimpleNamespace(tools=[tool], api_prompt="", custom_serializer=None, async_call_tool=call)
    monkeypatch.setattr("gemini_live.stt._async_load_selected_llm_apis", AsyncMock(return_value=api))
    result = _start_voice(entity)
    try:
        async with asyncio.timeout(3):
            await ws.started.wait()
            for name in ("first", "second"):
                ws.backend("response.output_item.done", delegation_id=name, response_id=name, item={
                    "type": "function_call", "name": "HassTurnOff", "call_id": name,
                    "arguments": json.dumps({"name": name}),
                })
                ws.push(
                    "response.event", event_id=f"{name}-terminal", delegation_id=name,
                    event={"type": "response.completed", "response": {
                        "id": name, "usage": {"total_tokens": 2},
                    }},
                )
            await first_started.wait()
            await second_batch_received.wait()
            assert call.await_count == 1
            if end == "result":
                release_first.set()
                while sum(event["type"] == "response.create" for event in ws.sent) < 2:
                    await asyncio.sleep(0)
                for name in ("first", "second"):
                    ws.backend(
                        "response.completed", delegation_id=name,
                        response={"id": f"{name}-result", "usage": {"total_tokens": 1}},
                    )
                ws.push("session.input_transcript.delta", delta="Lights off.")
                ws.push("session.output_audio.delta", delta=AUDIO)
                assert (await result).text == "Lights off."
            elif end == "abort":
                result.cancel("satellite_abort")
                with pytest.raises(asyncio.CancelledError):
                    await result
            else:
                ws.push("session.closed", reason="server_closed", usage={"seconds": 5})
                assert (await result).text is None

            if end != "result":
                await first_cancelled.wait()
            await asyncio.gather(*hass.background_tasks, return_exceptions=True)
            await ws.transport_closed.wait()
            assert [event["item"]["call_id"] for event in ws.sent if event["type"] == "response.item.create"] == (
                ["first", "second"] if end == "result" else []
            )
            assert call.await_count == (2 if end == "result" else 1)
            snapshot = client.meter.snapshot()
            assert snapshot["day_voice_seconds"] == 5
            assert snapshot["day_tokens"] == (6 if end == "result" else 4)
    finally:
        release_first.set()
        await manager.async_close_all()
        await asyncio.gather(*hass.background_tasks, return_exceptions=True)
        turns.clear()


async def test_stt_waits_for_delegated_speech_after_microphone_ends(monkeypatch):
    monkeypatch.setattr("gemini_live.openai_live._DELEGATED_REPLY_GAP", 0.04)
    monkeypatch.setattr("gemini_live.openai_live._SILENCE_INTERVAL", 0.01)
    monkeypatch.setattr("gemini_live.openai_live._REPLY_GAP", 0.01)
    backend_finished = asyncio.Event()

    class DelayedSpeechSocket(LiveSocket):
        replied = False

        async def receive(self):
            message = await super().receive()
            if json.loads(message.data)["type"] == "response.event":
                backend_finished.set()
            return message

        async def send_json(self, event):
            await super().send_json(event)
            if not self.replied and event["type"] == "session.input_audio.append" and not any(
                base64.b64decode(event["audio"])
            ):
                self.replied = True
                self.push("session.output_audio.delta", delta=AUDIO)

    ws = DelayedSpeechSocket()
    client, _ = _client(ws)
    hass, entity, manager, turns = _voice_pipeline(client, monkeypatch, transcribe=False)
    mic = MicStream()
    mic.put(PCM)
    result = asyncio.create_task(entity.async_process_audio_stream(_metadata(), mic.chunks()))
    try:
        await asyncio.wait_for(ws.started.wait(), 1)
        ws.backend("response.completed", response={"id": "backend", "usage": {"total_tokens": 2}})
        await asyncio.wait_for(backend_finished.wait(), 1)
        await asyncio.sleep(0.06)  # Core is still waiting for the end of microphone capture.
        assert not ws.close_sent.is_set()
        mic.close()
        speech = await asyncio.wait_for(result, 1)
        assert speech.text
        turn = turns.take_voice_turn("chat", speech.text)
        assert turn and turn.audio
        async with asyncio.timeout(1):
            audio = b"".join([chunk async for chunk in turn.audio.async_chunks()])
        assert audio == PCM
    finally:
        await manager.async_close_all()
        await asyncio.gather(*hass.background_tasks, return_exceptions=True)
        turns.clear()


async def test_stt_playback_backpressure_does_not_discard_queued_tool_or_history(monkeypatch):
    monkeypatch.setattr("gemini_live.openai_live._REPLY_GAP", 0.035)
    blocked_pcm = b"\x00\x08" * 3200
    blocked_audio = base64.b64encode(blocked_pcm).decode()
    third_chunk_read = asyncio.Event()

    class BackpressuredSocket(LiveSocket):
        async def receive(self):
            message = await super().receive()
            if json.loads(message.data).get("delta") == blocked_audio:
                third_chunk_read.set()
            return message

        async def send_json(self, event):
            await super().send_json(event)
            if event["type"] == "response.create":
                self.backend("response.completed", response={"id": "result", "usage": {"total_tokens": 1}})
                self.push("session.output_audio.delta", delta=AUDIO)
                self.push("session.output_transcript.delta", delta=" The desk lamp is on.")

    ws = BackpressuredSocket()
    client, _ = _client(ws)
    hass, entity, manager, turns = _voice_pipeline(
        client, monkeypatch, llm_hass_api=["assist"], keep_session_during_playback=False,
    )
    call = AsyncMock(return_value={"success": True})
    tool = SimpleNamespace(name="HassTurnOn", description="Turn on a light", parameters=SimpleNamespace(schema={}))
    api = SimpleNamespace(tools=[tool], api_prompt="", custom_serializer=None, async_call_tool=call)
    monkeypatch.setattr("gemini_live.stt._async_load_selected_llm_apis", AsyncMock(return_value=api))
    result = _start_voice(entity)
    try:
        await asyncio.wait_for(ws.started.wait(), 1)
        ws.push("session.input_transcript.delta", delta="Turn on the desk lamp.")
        ws.push("session.output_transcript.delta", delta="One moment.")
        ws.push("session.output_audio.delta", delta=AUDIO)
        speech = await asyncio.wait_for(result, 1)
        turn = turns.take_voice_turn("chat", speech.text)
        async with contextlib.aclosing(turn.audio.async_chunks()) as chunks:
            assert await anext(chunks) == PCM
            ws.push("session.output_audio.delta", delta=base64.b64encode(AUDIO_BUFFER_FILL_PCM).decode())
            ws.push("session.output_audio.delta", delta=blocked_audio)
            await asyncio.wait_for(third_chunk_read.wait(), 1)
            ws.backend("response.created", response={"id": "action"})
            ws.backend("response.output_item.done", item={
                "type": "function_call", "name": "HassTurnOn", "call_id": "once", "arguments": "{}",
            })
            ws.backend("response.completed", response={"id": "action", "usage": {"total_tokens": 1}})
            await asyncio.sleep(0.09)  # Backpressure exceeds the scaled spoken-reply gap.
            assert not ws.close_sent.is_set()
            assert b"".join([chunk async for chunk in chunks]) == AUDIO_BUFFER_FILL_PCM + blocked_pcm + PCM
        await asyncio.gather(*hass.background_tasks)
        assert call.await_count == 1
        assert ws.close_sent.is_set()
        history, _ = manager._history[voice_history_key("chat", "kitchen", None)]
        assert history[-1][-1]["content"][0]["text"] == "One moment. The desk lamp is on."
    finally:
        await manager.async_close_all()
        turns.clear()


@pytest.mark.parametrize("finish_backend", [True, False])
async def test_stt_delegation_has_its_own_deadline_and_quiet_does_not_finish_it(
    monkeypatch, finish_backend,
):
    monkeypatch.setattr("gemini_live.openai_live._REPLY_GAP", 0.02)
    monkeypatch.setattr("gemini_live.openai_live._DELEGATED_REPLY_GAP", 0.15)
    monkeypatch.setattr("gemini_live.openai_live._DELEGATION_TIMEOUT", 0.22)
    ws = LiveSocket()
    client, _ = _client(ws, response_timeout=0.03)
    hass, entity, manager, turns = _voice_pipeline(
        client, monkeypatch, response_timeout=0.03, keep_session_during_playback=False,
    )
    result = _start_voice(entity)
    try:
        await asyncio.wait_for(ws.started.wait(), 1)
        ws.push("session.input_transcript.delta", delta="Check the weather")
        ws.backend("response.created", response={"id": "weather"})
        ws.push("session.output_audio.delta", delta=AUDIO)  # Audible acknowledgment only.
        speech = await asyncio.wait_for(result, 1)
        await asyncio.sleep(0.055)
        assert not ws.close_sent.is_set()
        if finish_backend:
            ws.backend("response.completed", response={"id": "weather", "usage": {"total_tokens": 2}})
            ws.push("session.output_audio.delta", delta=QUIET)
            await asyncio.sleep(0.04)
            assert not ws.close_sent.is_set()
            ws.push("session.output_audio.delta", delta=AUDIO)
        await asyncio.wait_for(ws.close_sent.wait(), 1)
        await asyncio.gather(*hass.background_tasks, return_exceptions=True)
        turn = turns.take_voice_turn("chat", speech.text)
        audio = b"".join([chunk async for chunk in turn.audio.async_chunks()])
        assert audio == (PCM + QUIET_PCM + PCM if finish_backend else PCM)
        assert manager.should_continue_conversation("chat") is finish_backend
        assert bool(manager._history) is finish_backend
    finally:
        await manager.async_close_all()
        turns.clear()


async def test_live_socket_deadline_does_not_wait_for_resistant_ha_tool(monkeypatch):
    monkeypatch.setattr("gemini_live.runtime.TURN_SCOPED_SESSION_TIMEOUT", 0.15)
    monkeypatch.setattr("gemini_live.openai_live._REPLY_GAP", 0.01)
    ws, next_ws = LiveSocket(final_seconds=17), LiveSocket(final_seconds=3)
    client, _ = _client(ws, next_ws)
    hass, entity, manager, turns = _voice_pipeline(client, monkeypatch, llm_hass_api=["assist"])
    invoked, cancelled, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def resistant_tool(_):
        invoked.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            await release.wait()
        return {"success": True}

    call = AsyncMock(side_effect=resistant_tool)
    api = SimpleNamespace(tools=[], api_prompt="", custom_serializer=None, async_call_tool=call)
    monkeypatch.setattr("gemini_live.stt._async_load_selected_llm_apis", AsyncMock(return_value=api))
    result = _start_voice(entity)
    try:
        await asyncio.wait_for(ws.started.wait(), 1)
        ws.backend("response.created", response={"id": "tool"})
        ws.backend("response.output_item.done", item={
            "type": "function_call", "name": "HassTurnOn", "call_id": "once", "arguments": "{}",
        })
        ws.backend("response.completed", response={"id": "tool", "usage": {"total_tokens": 1}})
        await asyncio.wait_for(invoked.wait(), 1)
        await asyncio.wait_for(cancelled.wait(), 1)
        await asyncio.wait_for(ws.close_sent.wait(), 0.1)
        assert not result.done()
        assert client.meter.snapshot()["voice_seconds"] == 17
        release.set()
        assert (await asyncio.wait_for(result, 1)).text is None
        assert [event["type"] for event in ws.sent].count("session.close") == 1
        assert ws.sent[-1]["type"] == "session.close"
        assert call.await_count == 1

        follow_up = _start_voice(entity)
        await asyncio.wait_for(next_ws.started.wait(), 1)
        next_ws.push("session.input_transcript.delta", delta="Hello again")
        next_ws.push("session.output_audio.delta", delta=AUDIO)
        assert (await asyncio.wait_for(follow_up, 1)).text == "Hello again"
        await asyncio.wait_for(next_ws.close_sent.wait(), 1)
    finally:
        release.set()
        await manager.async_close_all()
        await asyncio.gather(*hass.background_tasks, return_exceptions=True)
        turns.clear()


@pytest.mark.parametrize("terminal_in_drain", [True, False])
async def test_unfinished_delegation_marks_budget_unknown_without_losing_voice(terminal_in_drain):
    ws = LiveSocket(final_seconds=17)
    client, _ = _client(ws, budget={"limit_day_tokens": 10})
    async with client.connect(_config()):
        ws.backend("response.created", response={"id": "lookup"})
        if terminal_in_drain:
            for _ in range(2):
                ws.backend("response.completed", response={"id": "lookup", "usage": {"total_tokens": 2}})
    snapshot = client.meter.snapshot()
    assert snapshot["voice_seconds"] == 17 and snapshot["unconfirmed_sessions"] == 0
    if terminal_in_drain:
        assert snapshot["day_delegated_responses"] == 1 and snapshot["day_tokens"] == 2
        assert snapshot["budget_blocked"] == "no"
    else:
        assert "day_delegated_responses" not in snapshot
        assert snapshot["budget_blocked"] == "yes"


@pytest.mark.parametrize("when", ["receive", "close"])
@pytest.mark.parametrize("terminal", ["missing", "later", "already-accounted"])
@pytest.mark.parametrize("with_response_id", [False, True])
async def test_output_item_alone_accounts_for_observed_backend_work(when, terminal, with_response_id):
    ws = LiveSocket(final_seconds=17)
    client, _ = _client(ws, budget={"limit_day_tokens": 10})
    item = {
        "delegation_id": "search",
        "event": {"type": "response.output_item.done", "item": {"type": "web_search_call", "id": "item-1"}},
    }
    if with_response_id:
        item["event"]["response_id"] = "lookup"
    done = {
        "delegation_id": "search",
        "event": {"type": "response.completed", "response": {"id": "lookup", "usage": {"total_tokens": 2}}},
    }
    async with client.connect(_config()) as live:
        if terminal == "already-accounted":
            ws.push("response.event", **done)
        if when == "receive":
            ws.push("response.event", **item)
        else:
            ws.trailing.append(("response.event", item))
        if terminal == "later":
            ws.trailing += [("response.event", done)] * 2
            ws.trailing.append(("response.event", item))  # A repeated item must not reopen accounting.
        # A media event behind the live events gives a barrier without waiting for a turn.
        ws.push("session.input_transcript.delta", delta="Check the weather")
        async with contextlib.aclosing(live.receive()) as events:
            assert (await asyncio.wait_for(anext(events), 1)).input_transcript
    snapshot = client.meter.snapshot()
    assert snapshot["voice_seconds"] == 17 and snapshot["unconfirmed_sessions"] == 0
    assert snapshot["web_search_calls"] == 1
    if terminal == "missing":
        assert "day_delegated_responses" not in snapshot
        assert snapshot["budget_blocked"] == "yes"
    else:
        assert snapshot["day_delegated_responses"] == 1 and snapshot["day_tokens"] == 2
        assert snapshot["budget_blocked"] == "no"


@pytest.mark.parametrize(("created", "completed", "extra"), [
    (None, {}, None),  # Terminal-only continuation.
    ({"delegation_id": None}, {"delegation_id": None}, None),
    ({}, {}, None),  # Delegation ID omitted from both lifecycle envelopes.
    ({}, {"delegation_id": "named"}, None),  # ID returns at completion.
    ({"delegation_id": "named"}, {}, None),
    ({}, {}, "item"),  # Output item has neither ID.
    ({}, {}, "overlap"),
])
async def test_named_terminal_keeps_call_from_unnamed_response(monkeypatch, created, completed, extra):
    monkeypatch.setattr("gemini_live.openai_live._REPLY_GAP", 0.01)
    monkeypatch.setattr("gemini_live.openai_live._DELEGATION_TIMEOUT", 0.25)
    ws = LiveSocket(final_seconds=17)
    client, _ = _client(ws, budget={"limit_day_tokens": 10})
    async with client.connect(_config()) as live, contextlib.aclosing(live.receive()) as events:
        await live.end_audio()
        ws.push("response.event", event={"type": "response.created", "response": {"id": "action"}})
        ws.backend("response.output_item.done", delegation_id=None, item={
            "type": "function_call", "name": "HassTurnOn", "call_id": "once", "arguments": "{}",
        })
        ws.backend("response.completed", delegation_id="named", response={
            "id": "action", "usage": {"total_tokens": 1},
        })
        tool, = (await asyncio.wait_for(anext(events), 1)).tool_calls
        assert tool.call_id == "once"
        await live.send_tool_responses([LiveToolResponse(tool.name, tool.call_id, {"success": True})])
        if created is not None:
            ws.push("response.event", **created, event={"type": "response.created", "response": {"id": "result"}})
        if extra == "item":
            ws.push("response.event", event={
                "type": "response.output_item.done", "item": {"type": "web_search_call", "id": "search"},
            })
        elif extra == "overlap":
            ws.backend("response.created", delegation_id="other", response={"id": "other-result"})
        ws.push("response.event", **completed, event={
            "type": "response.completed", "response": {"id": "result", "usage": {"total_tokens": 1}},
        })
        if extra == "overlap":
            ws.backend("response.completed", delegation_id="other", response={
                "id": "other-result", "usage": {"total_tokens": 1},
            })
        ws.push("session.output_audio.delta", delta=AUDIO)
        assert (await asyncio.wait_for(anext(events), 1)).audio == PCM
        if extra == "overlap":
            with pytest.raises(OpenAILiveError, match="delegated work did not finish"):
                await asyncio.wait_for(anext(events), 1)
        else:
            assert (await asyncio.wait_for(anext(events), 1)).turn_complete
    snapshot = client.meter.snapshot()
    assert snapshot["day_tokens"] == (3 if extra == "overlap" else 2)
    assert snapshot["budget_blocked"] == "no"
    assert snapshot["function_calls"] == 1


@pytest.mark.parametrize("other_has_response_id", [False, True])
async def test_named_terminal_does_not_take_another_responses_call(other_has_response_id):
    ws = LiveSocket()
    client, _ = _client(ws)
    async with client.connect(_config()) as live, contextlib.aclosing(live.receive()) as events:
        ws.backend("response.created", delegation_id="other", response={"id": "other-response"})
        ws.backend("response.created", delegation_id=None, response={"id": "new-response"})
        for response_id, delegation_id, call_id in (
            ("other-response" if other_has_response_id else None, "other", "other-call"),
            ("new-response", None, "new-call"),
        ):
            ws.backend("response.output_item.done", delegation_id=delegation_id, response_id=response_id, item={
                "type": "function_call", "name": "HassTurnOn", "call_id": call_id, "arguments": "{}",
            })
        for response_id, delegation_id, call_id in (
            ("new-response", "new", "new-call"),
            ("other-response", "other", "other-call"),
        ):
            ws.backend("response.completed", delegation_id=delegation_id, response={
                "id": response_id, "usage": {"total_tokens": 1},
            })
            assert [call.call_id for call in (await asyncio.wait_for(anext(events), 1)).tool_calls] == [call_id]


async def test_unnamed_known_terminal_does_not_guess_at_another_delegations_call():
    ws = LiveSocket()
    client, _ = _client(ws)
    async with client.connect(_config()) as live, contextlib.aclosing(live.receive()) as events:
        ws.backend("response.created", delegation_id=None, response={"id": "known"})
        ws.backend("response.output_item.done", delegation_id="other", item={
            "type": "function_call", "name": "HassTurnOn", "call_id": "other-call", "arguments": "{}",
        })
        ws.backend("response.completed", delegation_id=None, response={
            "id": "known", "usage": {"total_tokens": 1},
        })
        ws.push("session.input_transcript.delta", delta="Keep reading")
        assert (await asyncio.wait_for(anext(events), 1)).input_transcript == "Keep reading"
        ws.backend("response.completed", delegation_id="other", response={
            "id": "other-response", "usage": {"total_tokens": 1},
        })
        assert [call.call_id for call in (await asyncio.wait_for(anext(events), 1)).tool_calls] == ["other-call"]


@pytest.mark.parametrize("overlap", [False, True])
async def test_anonymous_item_needs_an_unambiguous_terminal_to_resolve_budget(overlap):
    ws = LiveSocket(final_seconds=17)
    client, _ = _client(ws, budget={"limit_day_tokens": 10})
    async with client.connect(_config()) as live, contextlib.aclosing(live.receive()) as events:
        if overlap:
            for name in ("first", "second"):
                ws.backend("response.created", delegation_id=name, response={"id": name})
        ws.push("response.event", event={
            "type": "response.output_item.done",
            "item": {"type": "function_call", "name": "HassTurnOn", "call_id": "anonymous", "arguments": "{}"},
        })
        for name in (("first", "second") if overlap else ("first",)):
            ws.backend("response.completed", delegation_id=name, response={
                "id": name, "usage": {"total_tokens": 1},
            })
        if overlap:
            with pytest.raises(OpenAILiveError, match="could not correlate"):
                await asyncio.wait_for(anext(events), 1)
        else:
            assert [call.call_id for call in (await asyncio.wait_for(anext(events), 1)).tool_calls] == ["anonymous"]
    snapshot = client.meter.snapshot()
    assert snapshot["voice_seconds"] == 17 and snapshot["unconfirmed_sessions"] == 0
    assert snapshot["function_calls"] == int(not overlap)
    assert snapshot["budget_blocked"] == ("yes" if overlap else "no")


@pytest.mark.parametrize("mode", ["spoken", "text", "timeout"])
async def test_real_typed_caller_uses_live_speech_or_exact_backend_and_waits_for_delegation(
    monkeypatch, mode,
):
    monkeypatch.setattr("gemini_live.openai_live._REPLY_GAP", 0.01)
    monkeypatch.setattr("gemini_live.openai_live._DELEGATION_TIMEOUT", 0.2)
    ws = LiveSocket()
    client, _ = _client(ws, response_timeout=0.03)
    hass, entity, manager, turns = _voice_pipeline(
        client, monkeypatch, response_timeout=0.03, llm_hass_api=["assist"],
    )
    tool_context = "The satellite is in the kitchen."
    monkeypatch.setattr("gemini_live.conversation._async_load_selected_llm_apis", AsyncMock(
        return_value=SimpleNamespace(api_prompt=tool_context, tools=[], custom_serializer=None),
    ))
    agent = GPTLiveConversationAgent(hass, entity.entry)
    agent.entity_id = "conversation.gpt_live"
    agent._fire_conversation_entry = lambda *_: None
    _bind_client(agent, client)
    context = Context()
    route = []
    if mode == "spoken":
        run = _pipeline_run("typed", conversation_id="chat", started_at="1", context=context)
        run.events.append(SimpleNamespace(type=PipelineEventType.INTENT_START, data={"conversation_id": "chat"}))
        hass.data.update(_hass_with_pipeline_runs(run).data)
        monkeypatch.setattr(
            "gemini_live.conversation.tts.async_get_stream",
            lambda *_: SimpleNamespace(engine="tts.live", async_set_message_stream=route.append),
        )
        monkeypatch.setattr(
            "gemini_live.conversation.tts.get_engine_instance",
            lambda *_: SimpleNamespace(unique_id=f"{entity.entry.entry_id}_tts"),
        )
    text = "Find order A0042."
    log = RecordingChatLog()
    result = asyncio.create_task(agent._async_handle_message(
        SimpleNamespace(
            text=text, language="en", conversation_id="chat", context=context,
            as_llm_context=lambda _: None,
        ),
        log,
    ))
    try:
        await asyncio.wait_for(ws.started.wait(), 1)
        settings = ws.sent[0]["session"]
        assert settings["instructions"].startswith(OPENAI_SYSTEM_INSTRUCTION)
        assert tool_context not in settings["instructions"]
        assert tool_context in settings["delegation"]["responses"]["instructions"]
        ws.backend("response.created", response={"id": "typed-answer"})
        await asyncio.sleep(0.06)
        assert not result.done()
        typed_item = next(event["item"] for event in ws.sent if event["type"] == "response.item.create")
        assert typed_item["content"] == [{"type": "input_text", "text": text}]
        assert any(event["type"] == "session.thinking.append" for event in ws.sent) == (mode == "spoken")
        assert any(event["type"] == "response.create" for event in ws.sent) == (mode != "spoken")
        if mode != "timeout":
            ws.backend("response.output_text.delta", delta="Order A0042 is ready.")
            ws.backend("response.completed", response={"id": "typed-answer", "usage": {"total_tokens": 2}})
            if mode == "spoken":
                ws.push("session.output_audio.delta", delta=AUDIO)
        answer = await asyncio.wait_for(result, 1)
        if mode == "spoken":
            assert log.content == ["Audio reply."]
            key = await anext(route[0])
            assert turns.take_audio(key) == pcm_to_wav(PCM, 24000)
            await route[0].aclose()
        elif mode == "text":
            assert log.content == ["Order A0042 is ready."]
        else:
            assert log.content == [agent.error_response]
            assert not answer.continue_conversation
    finally:
        await manager.async_close_all()
        turns.clear()

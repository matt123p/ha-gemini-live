"""Verify the documented OpenAI Live protocol without a paid connection."""

import asyncio
import base64
import contextlib
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from aiohttp import WSMsgType
import pytest

from gemini_live.config_flow import _provider_schema
from gemini_live.const import PROVIDER_OPENAI, PROVIDER_OPENAI_LIVE
from gemini_live.conversation import GPTLiveConversationAgent
from gemini_live.live import LiveConfig, LiveTool, LiveToolResponse
from gemini_live.meter import UsageMeter
from gemini_live.openai_live import OpenAILiveClient, OpenAILiveError, voice_history_key
from gemini_live.runtime import LiveSessionManager
from gemini_live.stt import GPTLiveSTT
from gemini_live.tts import GPTLiveTTS
from test_follow_up_handoff import RecordingChatLog
from test_stt_barge_in import FakeHass, MicStream, _bind_client, _make_entity, _metadata


PCM = b"\x00\x04" * 3200
AUDIO = base64.b64encode(PCM).decode()


class LiveSocket:
    """Queue documented server events; answer start and close on demand."""

    def __init__(self, *, final_seconds=4, start_error=False):
        self.sent = []
        self.closed = False
        self.started = asyncio.Event()
        self.close_sent = asyncio.Event()
        self.frames = asyncio.Queue()
        self.final_seconds = final_seconds
        self.start_error = start_error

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
            else:
                self.push("session.started", session={"id": "live-1"})
            self.started.set()
        if event["type"] == "session.close":
            self.close_sent.set()
            if self.final_seconds is not None:
                self.push("session.closed", reason="close_requested", usage={"seconds": self.final_seconds})

    async def receive(self):
        return await self.frames.get()

    async def close(self):
        self.closed = True


def _client(*sockets, **options):
    settings = {"api_key": "test-key", "provider": PROVIDER_OPENAI_LIVE, **options}
    entry = SimpleNamespace(entry_id="live", title="GPT Live", data=settings, options={})
    meter = UsageMeter(SimpleNamespace(config=SimpleNamespace(currency="USD")), entry, Mock(), {})
    http = SimpleNamespace(ws_connect=AsyncMock(side_effect=sockets))
    return OpenAILiveClient(http, settings, meter), http


def _config(**kwargs):
    return LiveConfig("gpt-live-1.2", "marin", "Speak briefly.", **kwargs)


def test_provider_forms_keep_live_and_realtime_distinct():
    live = _provider_schema(PROVIDER_OPENAI_LIVE)({"api_key": "key"})
    assert live["model"] == "gpt-live-1.2"
    assert live["voice"] == "marin"
    assert live["live_backend_model"] == "gpt-6-luna"
    assert live["live_speech_eagerness"] == "medium"
    assert not live["live_web_search"]
    assert "support_barge_in" not in live
    realtime = _provider_schema(PROVIDER_OPENAI)({"api_key": "key"})
    assert realtime["model"].startswith("gpt-realtime")
    assert "live_backend_model" not in realtime


async def test_live_wire_configuration_and_native_audio():
    ws = LiveSocket()
    client, http = _client(
        ws, live_backend_model="gpt-6-sol", live_backend_instructions="Ask for confirmation.",
        live_speech_eagerness="low", live_reasoning_effort="high", live_web_search=True,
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
    client, _ = _client(*sockets, live_context_expiry=0.15)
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
            async with client.connect(_config(history_key=key)):
                pass
        assert sockets[1].sent[0]["session"]["input"] == [
            {"role": "user", "type": "message", "content": [{"type": "input_text", "text": "The lamp is blue."}]},
            {"role": "assistant", "type": "message", "content": [{"type": "output_text", "text": "Got it."}]},
        ]
        assert sockets[2].sent[0]["session"]["input"] == sockets[3].sent[0]["session"]["input"] == []
        await asyncio.sleep(0.16)
        async with client.connect(_config(history_key=new_key)):
            pass
        assert sockets[4].sent[0]["session"]["input"] == []
    finally:
        client.unload()


@pytest.mark.parametrize("transcribe_output", [False, True])
async def test_standard_assist_handoff_closes_live_but_drains_audio_and_preserves_follow_up(
    monkeypatch, transcribe_output,
):
    monkeypatch.setattr("gemini_live.openai_live._REPLY_GAP", 0.02)
    hass = FakeHass()
    entity, manager, turns = _make_entity(hass, {
        "api_key": "k", "model": "gpt-live-1.2", "voice": "marin",
        "follow_up_only_after_question": True, "live_follow_up_timeout": 0.03,
        "llm_hass_api": [],
        "transcribe_openai_live": transcribe_output,
    }, GPTLiveSTT)
    manager.close_after_turn = True
    ws = LiveSocket()
    client, http = _client(ws)
    _bind_client(entity, client)
    monkeypatch.setattr("gemini_live.stt.active_pipeline_context", lambda *_: ("chat", "kitchen", None))
    assert entity.audio_processing.requires_external_vad
    mic = MicStream()
    pending = asyncio.create_task(entity.async_process_audio_stream(_metadata(), mic.chunks()))
    mic.put(bytes(len(PCM)))
    await asyncio.sleep(0)
    http.ws_connect.assert_not_called()
    mic.put(PCM)
    mic.close()
    await asyncio.wait_for(ws.started.wait(), 1)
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
        assert ws.closed
        tts = GPTLiveTTS(entity.entry)
        tts.hass = hass

        async def message():
            yield "".join(chat_log.content)

        playback = await tts.async_stream_tts_audio(
            SimpleNamespace(message_gen=message(), options={})
        )
        chunks = [chunk async for chunk in playback.data_gen]
        assert chunks[0].startswith(b"RIFF")
        assert b"".join(chunks[1:]) == PCM * 2
        assert result.continue_conversation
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
        client.unload()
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

"""Tests for runtime audio, session configuration, and pipeline context."""

import asyncio
import contextlib
from types import SimpleNamespace

import pytest

from gemini_live.live import LiveConfig
from gemini_live.runtime import (
    AudioStream,
    LiveSessionManager,
    PipelineTurn,
    TurnStore,
    active_intent_tts_token,
    active_pipeline_context,
)
from homeassistant.components.assist_pipeline.pipeline import (
    KEY_ASSIST_PIPELINE,
    PipelineEventType,
)
from homeassistant.core import Context


async def test_unclaimed_handoffs_expire_without_another_request(monkeypatch):
    monkeypatch.setattr("gemini_live.runtime.HANDOFF_TIMEOUT", 0.02)
    store = TurnStore()
    audio = AudioStream(max_buffer_bytes=1)
    await audio.add_chunk(b"a")
    store.add_voice_turn(PipelineTurn("id", "q", "a", audio))
    store.add_audio("typed", b"wav")
    store.add_audio("unique key", AudioStream())
    # Expiry must wake the blocked producer, even if nobody requests TTS.
    await asyncio.wait_for(audio.add_chunk(b"b"), 1)
    assert store.take_voice_turn("id", "q") is None
    assert store.take_audio("typed") is None
    assert store.take_audio("unique key") is None
    assert [chunk async for chunk in audio.async_chunks()] == [b"a"]


async def test_eviction_replacement_and_unload_finish_only_unclaimed_audio(monkeypatch):
    monkeypatch.setattr("gemini_live.runtime.TURN_STORE_LIMIT", 2)
    store = TurnStore()
    first, second, third = AudioStream(), AudioStream(), AudioStream()
    store.add_voice_turn(PipelineTurn("id", "q", "a", first))
    store.add_voice_turn(PipelineTurn("id", "q", "a", second))
    store.add_audio("typed", b"wav")
    store.add_audio("other", third)
    assert store.take_voice_turn("id", "q") is None
    assert store.take_audio("other") is third
    pending = AudioStream()
    store.add_audio("abandoned", pending)
    store.clear()
    async with asyncio.timeout(1):
        for stream in (first, second, pending):
            assert [chunk async for chunk in stream.async_chunks()] == []
        await third.add_chunk(b"playing")
        third.finish()
        assert [chunk async for chunk in third.async_chunks()] == [b"playing"]


def _make_config(**overrides) -> LiveConfig:
    defaults = {"model": "m", "voice": "v", "system_instruction": "s"}
    defaults.update(overrides)
    return LiveConfig(**defaults)


async def test_acquire_adopts_inflight_prewarm_and_keeps_conversation():
    manager = LiveSessionManager()
    connecting = asyncio.Event()
    finish_connect = asyncio.Event()
    closed = asyncio.Event()
    session = SimpleNamespace(is_open=True)
    configs = []
    wake_config = _make_config()

    @contextlib.asynccontextmanager
    async def connect(config):
        configs.append(config)
        connecting.set()
        await finish_connect.wait()
        try:
            yield session
        finally:
            closed.set()

    client = SimpleNamespace(connect=connect)

    async def setup():
        return client, wake_config

    async def turn():
        async with manager.acquire(
            "conversation", client, wake_config, device_id="kitchen"
        ) as acquired:
            assert acquired is session

    manager.async_prewarm_device("kitchen", setup)
    await connecting.wait()
    turn_task = asyncio.create_task(turn())
    await asyncio.sleep(0)
    assert not turn_task.done()
    finish_connect.set()
    await turn_task
    assert manager.has_device_session("kitchen")
    assert not manager.has_device_session("living-room")
    await manager.async_discard_prewarm("kitchen")
    assert not closed.is_set()
    assert configs == [wake_config]
    await manager.async_close_all()
    assert closed.is_set()


@pytest.mark.parametrize("reason", ["arbitration", "expiry", "signature"])
async def test_unused_prewarm_closes(reason):
    manager = LiveSessionManager()
    connected = asyncio.Event()
    closed = asyncio.Event()
    prewarmed = object()
    actual = object()
    wake_config = _make_config()
    turn_config = _make_config(model="different")

    @contextlib.asynccontextmanager
    async def connect(config):
        if config is not wake_config:
            yield actual
            return
        connected.set()
        try:
            yield prewarmed
        finally:
            closed.set()

    client = SimpleNamespace(connect=connect)

    async def setup():
        return client, wake_config

    manager.async_prewarm_device("kitchen", setup, ttl=0.05 if reason == "expiry" else 8)
    await connected.wait()
    if reason == "arbitration":
        await manager.async_discard_prewarm("kitchen")
    elif reason == "signature":
        async with manager.acquire(
            "conversation", client, turn_config, device_id="kitchen"
        ) as session:
            assert session is actual
    await asyncio.wait_for(closed.wait(), 1)
    await manager.async_close_all()


async def test_stalled_preconnect_falls_back_to_regular_client():
    manager = LiveSessionManager()
    cancelled = asyncio.Event()
    actual = object()

    async def stalled():
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    @contextlib.asynccontextmanager
    async def connect(config):
        yield actual

    async def create_client():
        return SimpleNamespace(connect=connect)

    manager.async_prewarm_device("kitchen", stalled)
    async with manager.acquire(
        "conversation", create_client, _make_config(), device_id="kitchen"
    ) as session:
        assert session is actual
    await manager.async_close_all()
    assert cancelled.is_set()


def _pipeline_run(
    run_id: str,
    *,
    conversation_id: str,
    started_at: str,
    context: object,
    device_id: str = "device-1",
    satellite_id: str | None = "assist_satellite.test",
    stt_entity_id: str = "stt.live_model",
    final_event: PipelineEventType | None = None,
):
    events = [
        SimpleNamespace(
            type=PipelineEventType.RUN_START,
            data={"conversation_id": conversation_id, "tts_output": {"token": f"{run_id}-tts"}},
            timestamp="0",
        ),
        SimpleNamespace(
            type=PipelineEventType.STT_START,
            data={"engine": stt_entity_id},
            timestamp=started_at,
        ),
    ]
    if final_event is not None:
        events.append(SimpleNamespace(type=final_event, data=None, timestamp="9"))
    return SimpleNamespace(
        id=run_id,
        pipeline=SimpleNamespace(id="pipeline-1"),
        stt_provider=SimpleNamespace(entity_id=stt_entity_id),
        _device_id=device_id,
        satellite_id=satellite_id,
        context=context,
        events=events,
    )


def _hass_with_pipeline_runs(*runs):
    return SimpleNamespace(
        data={
            KEY_ASSIST_PIPELINE: SimpleNamespace(
                pipeline_runs=SimpleNamespace(
                    _pipeline_runs={
                        "pipeline-1": {run.id: run for run in runs},
                    }
                ),
                pipeline_debug={
                    "pipeline-1": {
                        run.id: SimpleNamespace(events=run.events) for run in runs
                    }
                },
            )
        }
    )


def test_active_pipeline_context_preserves_the_run_context():
    source_context = Context(user_id="voice-user", parent_id="parent-context")
    run = _pipeline_run(
        "run-1",
        conversation_id="conversation-1",
        started_at="1",
        context=source_context,
    )

    conversation_id, device_id, pipeline_context, tts_token, satellite_id, language = active_pipeline_context(
        _hass_with_pipeline_runs(run),
        "stt.live_model",
    )

    assert conversation_id == "conversation-1"
    assert device_id == "device-1"
    assert pipeline_context is source_context
    assert pipeline_context.user_id == "voice-user"
    assert pipeline_context.parent_id == "parent-context"
    assert tts_token == "run-1-tts"
    assert satellite_id == "assist_satellite.test"
    assert language is None


@pytest.mark.parametrize("provider_attribute", [False, True])
def test_active_pipeline_context_matches_stt_event_engine(provider_attribute):
    run = _pipeline_run(
        "run-1",
        conversation_id="conversation-1",
        started_at="1",
        context=Context(),
    )
    if provider_attribute:
        run.stt_provider = SimpleNamespace(entity_id="stt.other")
    else:
        del run.stt_provider
    other = _pipeline_run(
        "run-2",
        conversation_id="conversation-2",
        started_at="2",
        context=Context(),
        stt_entity_id="stt.other",
    )
    other.stt_provider = SimpleNamespace(entity_id="stt.live_model")

    assert active_pipeline_context(
        _hass_with_pipeline_runs(run, other), "stt.live_model"
    ) == ("conversation-1", "device-1", run.context, "run-1-tts", "assist_satellite.test", None)


def test_active_pipeline_context_selects_the_most_recent_concurrent_run():
    older = _pipeline_run(
        "run-1",
        conversation_id="conversation-1",
        started_at="1",
        context=Context(user_id="first-user"),
        device_id="device-1",
    )
    newer = _pipeline_run(
        "run-2",
        conversation_id="conversation-2",
        started_at="2",
        context=Context(user_id="second-user"),
        device_id="device-2",
    )

    older.pipeline.tts_language = "en-GB"
    newer.pipeline.tts_language = "hu-HU"
    conversation_id, device_id, pipeline_context, tts_token, _, language = active_pipeline_context(
        _hass_with_pipeline_runs(older, newer),
        "stt.live_model",
    )

    assert conversation_id == "conversation-2"
    assert device_id == "device-2"
    assert pipeline_context is newer.context
    assert tts_token == "run-2-tts"
    assert language == "hu-HU"


def test_active_pipeline_context_ignores_finished_and_error_runs(monkeypatch):
    finished = _pipeline_run(
        "run-1",
        conversation_id="conversation-1",
        started_at="1",
        context=Context(),
        final_event=PipelineEventType.RUN_END,
    )
    failed = _pipeline_run(
        "run-2",
        conversation_id="conversation-2",
        started_at="2",
        context=Context(),
        final_event=PipelineEventType.ERROR,
    )
    monkeypatch.setattr(
        "gemini_live.runtime.new_conversation_id",
        lambda: "temporary-conversation",
    )

    assert active_pipeline_context(
        _hass_with_pipeline_runs(finished, failed),
        "stt.live_model",
    ) == ("temporary-conversation", None, None, None, None, None)


def test_active_pipeline_context_rejects_an_invalid_context():
    run = _pipeline_run(
        "run-1",
        conversation_id="conversation-1",
        started_at="1",
        context=object(),
    )

    assert active_pipeline_context(
        _hass_with_pipeline_runs(run),
        "stt.live_model",
    ) == ("conversation-1", "device-1", None, "run-1-tts", "assist_satellite.test", None)


def test_typed_tts_token_requires_the_exact_active_assist_run():
    context = Context()
    run = _pipeline_run("typed", conversation_id="chat", started_at="1", context=context)
    run.events.append(SimpleNamespace(
        type=PipelineEventType.INTENT_START, data={"conversation_id": "chat"},
    ))
    hass = _hass_with_pipeline_runs(run)
    assert active_intent_tts_token(hass, context, "chat") == "typed-tts"
    assert active_intent_tts_token(hass, Context(), "chat") is None
    assert active_intent_tts_token(hass, context, "another-chat") is None
    run.events.append(SimpleNamespace(type=PipelineEventType.INTENT_END, data=None))
    assert active_intent_tts_token(hass, context, "chat") is None


async def test_interrupt_discards_queued_audio_and_keeps_stream_open():
    stream = AudioStream()
    await stream.add_chunk(b"old-a")
    await stream.add_chunk(b"old-b")

    stream.interrupt()

    consumer = asyncio.create_task(anext(stream.async_chunks()))
    await stream.add_chunk(b"new")
    assert await asyncio.wait_for(consumer, 1) == b"new"


async def test_interrupted_stream_delivers_only_replacement_audio():
    stream = AudioStream()
    await stream.add_chunk(b"a1")
    await stream.add_chunk(b"a2")
    stream.interrupt()
    await stream.add_chunk(b"b1")
    stream.finish()

    chunks = [chunk async for chunk in stream.async_chunks()]
    assert chunks == [b"b1"]


async def test_interrupt_is_not_finish():
    stream = AudioStream()
    await stream.add_chunk(b"a")
    stream.interrupt()
    await stream.add_chunk(b"b")

    consumer = asyncio.create_task(anext(stream.async_chunks()))
    assert await asyncio.wait_for(consumer, 1) == b"b"

    # The stream is still open: a blocked consumer does not see end-of-stream.
    blocked = asyncio.create_task(anext(stream.async_chunks()))
    await asyncio.sleep(0.01)
    assert not blocked.done()
    blocked.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await blocked


async def test_interrupt_after_finish_keeps_end_of_stream_sentinel():
    stream = AudioStream()
    stream.finish()
    stream.interrupt()

    chunks = [chunk async for chunk in stream.async_chunks()]
    assert chunks == []


async def test_interrupt_does_not_invoke_cancellation_callback():
    cancel_calls = []
    stream = AudioStream(lambda: cancel_calls.append(True))
    await stream.add_chunk(b"a")
    stream.interrupt()
    stream.finish()

    chunks = [chunk async for chunk in stream.async_chunks()]
    assert chunks == []
    assert cancel_calls == []


async def test_interrupt_notifies_subscribers():
    stream = AudioStream()
    interruptions = []
    unsubscribe = stream.subscribe_interrupt(lambda: interruptions.append(True))

    stream.interrupt()
    unsubscribe()
    stream.interrupt()

    assert interruptions == [True]


async def test_abandoned_stream_still_invokes_cancellation_callback():
    cancel_calls = []
    stream = AudioStream(lambda: cancel_calls.append(True))
    await stream.add_chunk(b"a")
    stream.finish()

    generator = stream.async_chunks()
    assert await anext(generator) == b"a"
    await generator.aclose()
    assert cancel_calls == [True]


async def test_add_chunk_pauses_producer_when_buffer_is_full():
    stream = AudioStream(max_buffer_bytes=4)
    await stream.add_chunk(b"aaaa")

    # The producer must wait instead of racing ahead of the consumer.
    producer = asyncio.create_task(stream.add_chunk(b"b"))
    await asyncio.sleep(0.01)
    assert not producer.done()

    consumer = asyncio.create_task(anext(stream.async_chunks()))
    assert await asyncio.wait_for(consumer, 1) == b"aaaa"
    await asyncio.wait_for(producer, 1)


async def test_deferred_backpressure_resumes_when_consumer_attaches():
    stream = AudioStream(max_buffer_bytes=4, pause_before_consumer=False)
    await stream.add_chunk(b"aaaa")
    await stream.add_chunk(b"bbbb")
    chunks = stream.async_chunks()
    assert await anext(chunks) == b"aaaa"

    producer = asyncio.create_task(stream.add_chunk(b"cccc"))
    try:
        done, _ = await asyncio.wait([producer], timeout=0.01)
        assert not done
        assert await anext(chunks) == b"bbbb"
        await asyncio.wait_for(producer, 1)
        stream.finish()
        assert [chunk async for chunk in chunks] == [b"cccc"]
    finally:
        producer.cancel()
        await asyncio.gather(producer, return_exceptions=True)
        await chunks.aclose()


async def test_interrupt_unblocks_paused_producer_and_queues_replacement_audio():
    stream = AudioStream(max_buffer_bytes=4)
    await stream.add_chunk(b"old!")
    producer = asyncio.create_task(stream.add_chunk(b"new!"))
    await asyncio.sleep(0.01)
    assert not producer.done()

    stream.interrupt()
    await asyncio.wait_for(producer, 1)
    stream.finish()

    chunks = [chunk async for chunk in stream.async_chunks()]
    assert chunks == [b"new!"]


async def test_finish_unblocks_paused_producer_without_queuing_its_chunk():
    stream = AudioStream(max_buffer_bytes=4)
    await stream.add_chunk(b"kept")
    producer = asyncio.create_task(stream.add_chunk(b"drop"))
    await asyncio.sleep(0.01)
    assert not producer.done()

    stream.finish()
    await asyncio.wait_for(producer, 1)

    chunks = [chunk async for chunk in stream.async_chunks()]
    assert chunks == [b"kept"]


def test_session_signature_tracks_both_assist_languages():
    signature = LiveSessionManager._config_signature
    original = signature(_make_config(input_language="hu", speech_language="en"))
    assert original != signature(_make_config(input_language="hu-HU", speech_language="en"))
    assert original != signature(_make_config(input_language="hu", speech_language="hu"))


def test_config_signature_changes_when_barge_in_toggles():
    legacy = _make_config()
    barge_in = _make_config(support_barge_in=True)

    signature = LiveSessionManager._config_signature

    assert signature(legacy) != signature(barge_in)


async def test_retired_session_is_replaced_without_ending_conversation():
    manager = LiveSessionManager()
    created_sessions = []
    closed_sessions = []

    class Client:
        def connect(self, _config):
            session = SimpleNamespace(is_open=True)
            created_sessions.append(session)

            class Connection:
                async def __aenter__(self):
                    return session

                async def __aexit__(self, *_exc):
                    closed_sessions.append(session)

            return Connection()

    client = Client()
    config = _make_config()

    async with manager.acquire("conversation-1", client, config) as first:
        manager.retire_session("conversation-1")

    assert closed_sessions == [first]
    assert manager.should_continue_conversation("conversation-1") is True

    async with manager.acquire("conversation-1", client, config) as second:
        assert second is not first

    assert len(created_sessions) == 2


@pytest.mark.parametrize("end_state", ["idle", "active", "retired", "ended"])
async def test_cancelled_listener_preserves_only_idle_conversation(end_state):
    manager = LiveSessionManager()
    closed = []
    sessions = []

    class Client:
        def connect(self, _config):
            session = SimpleNamespace(is_open=True)
            sessions.append(session)

            class Connection:
                async def __aenter__(self):
                    return session

                async def __aexit__(self, *_exc):
                    closed.append(session)

            return Connection()

    ready = asyncio.Event()
    client = Client()
    config = _make_config()

    async def listener():
        async with manager.acquire("conversation-1", client, config):
            manager.set_turn_complete("conversation-1")
            if end_state == "active":
                manager.set_turn_complete("conversation-1", False)
            elif end_state == "retired":
                manager.retire_session("conversation-1")
            elif end_state == "ended":
                manager.complete_conversation("conversation-1")
            ready.set()
            await asyncio.Event().wait()

    task = asyncio.create_task(listener())
    await asyncio.wait_for(ready.wait(), 1)
    assert await manager.async_prepare_for_new_turn("conversation-1")
    assert task.cancelled()
    assert len(closed) == (0 if end_state == "idle" else 1)
    manager.reset_conversation("conversation-1")
    async with manager.acquire("conversation-1", client, config) as session:
        assert (session is sessions[0]) == (end_state == "idle")
        assert not manager.is_turn_complete("conversation-1")
    await manager.async_close_all()

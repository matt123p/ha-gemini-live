"""Tests for the Gemini Live TTS platform."""

import asyncio
import io
import wave
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from homeassistant.components.tts import ATTR_PREFERRED_FORMAT, SpeechManager, TTSCache
from homeassistant.exceptions import HomeAssistantError

from custom_components.gemini_live.const import (
    CONF_ENABLE_ANNOUNCEMENTS,
    CONF_PROVIDER,
    CONF_SUPPORT_BARGE_IN,
    DOMAIN,
    GEMINI_SESSION_MANAGER_KEY,
    GEMINI_TURN_STORE_KEY,
    PROVIDER_PERSONAPLEX,
)
from custom_components.gemini_live.runtime import (
    AudioStream,
    LiveSessionManager,
    TurnStore,
)
from custom_components.gemini_live.tts import GeminiLiveTTS
from custom_components.gemini_live.utils import (
    PCMStreamResampler,
    pcm_to_wav,
    streaming_wav_header,
)


@dataclass
class _InterruptResponse:
    """Represent the response type provided by Core with interrupt support."""

    extension: str
    data_gen: AsyncGenerator[bytes]


@dataclass
class _LegacyResponse:
    """Represent the response type provided by older Core versions."""

    extension: str
    data_gen: AsyncGenerator[bytes]


class _TurnStore:
    def __init__(self, audio: AudioStream) -> None:
        self.audio = audio

    def take_audio(self, _message: str) -> AudioStream:
        return self.audio


async def _message_gen() -> AsyncGenerator[str]:
    yield "-- gemini live --"


@pytest.fixture(autouse=True)
def _core_supports_interruption(monkeypatch: pytest.MonkeyPatch):
    """Pretend Core provides the complete TTS interruption path."""
    monkeypatch.setattr(
        "custom_components.gemini_live.tts.supports_tts_interruption",
        lambda: True,
    )


def _make_tts(*, barge_in: bool, audio: AudioStream) -> GeminiLiveTTS:
    entry = SimpleNamespace(
        entry_id="test-entry",
        data={},
        options={CONF_SUPPORT_BARGE_IN: barge_in},
    )
    entity = GeminiLiveTTS(entry)
    entity.hass = SimpleNamespace(
        data={DOMAIN: {entry.entry_id: {GEMINI_TURN_STORE_KEY: _TurnStore(audio)}}}
    )
    return entity


@pytest.mark.parametrize("translation", [None, "文字转语音"])
async def test_core_can_stream_with_or_without_a_translated_name(translation):
    """Exercise Core's engine name check before it requests the audio."""
    audio = AudioStream()
    await audio.add_chunk(b"\x01\x00" * 10)
    audio.finish()
    entity = _make_tts(barge_in=False, audio=audio)
    entity.platform_data = SimpleNamespace(
        domain="tts",
        platform_name=DOMAIN,
        component_translations={},
        platform_translations=(
            {f"component.{DOMAIN}.entity.tts.live_tts.name": translation}
            if translation
            else {}
        ),
    )
    entity.async_write_ha_state = Mock()
    chunks = [
        chunk
        async for chunk in SpeechManager._async_generate_tts_audio(
            SimpleNamespace(hass=entity.hass),
            entity,
            _message_gen(),
            "en",
            {ATTR_PREFERRED_FORMAT: "wav"},
        )
    ]
    assert entity.name == (translation or "Text to speech")
    assert chunks == [streaming_wav_header(24000), b"\x01\x00" * 10]


@pytest.mark.asyncio
@pytest.mark.parametrize("barge_in", [False, True])
async def test_core_interrupt_support_is_only_used_for_barge_in(
    monkeypatch: pytest.MonkeyPatch,
    barge_in: bool,
) -> None:
    """Use Core's optional interruption API only when barge-in is enabled."""
    monkeypatch.setattr(
        "custom_components.gemini_live.tts.TTSAudioResponse",
        _InterruptResponse,
    )
    audio = AudioStream()
    on_audio_interrupt = Mock()
    entity = _make_tts(barge_in=barge_in, audio=audio)
    request = SimpleNamespace(
        message_gen=_message_gen(),
        on_audio_interrupt=on_audio_interrupt,
        options={},
    )

    response = await entity.async_stream_tts_audio(request)
    assert entity.supports_audio_interrupt is barge_in

    assert await anext(response.data_gen) == streaming_wav_header(
        16000 if barge_in else 24000
    )
    audio.interrupt()
    assert on_audio_interrupt.call_count == int(barge_in)
    audio.finish()
    await response.data_gen.aclose()


@pytest.mark.asyncio
async def test_barge_in_remains_compatible_with_legacy_core(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep streaming with barge-in disabled when Core has no interruption API."""
    monkeypatch.setattr(
        "custom_components.gemini_live.tts.TTSAudioResponse", _LegacyResponse
    )
    audio = AudioStream()
    entity = _make_tts(barge_in=False, audio=audio)
    request = SimpleNamespace(message_gen=_message_gen())

    response = await entity.async_stream_tts_audio(request)
    await anext(response.data_gen)
    audio.interrupt()
    audio.finish()
    await response.data_gen.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [0, "invalid", -16000, 500000])
async def test_interruptible_tts_rejects_invalid_rate(value) -> None:
    """Reject invalid playback rates before consuming the response."""
    entity = _make_tts(barge_in=True, audio=AudioStream())
    request = SimpleNamespace(options={"preferred_sample_rate": value})
    with pytest.raises(HomeAssistantError, match="sample rate"):
        await entity.async_stream_tts_audio(request)


@pytest.mark.asyncio
@pytest.mark.parametrize("barge_in", [False, True])
@pytest.mark.parametrize("cached_audio", [False, True])
async def test_buffered_and_silent_wav_support_interruptible_playback(
    monkeypatch: pytest.MonkeyPatch, barge_in: bool, cached_audio: bool
) -> None:
    """Preserve PCM while framing every barge-in fallback as a streaming WAV."""
    monkeypatch.setattr(
        "custom_components.gemini_live.tts.TTSAudioResponse", _InterruptResponse
    )
    entity = _make_tts(barge_in=barge_in, audio=AudioStream())
    store = TurnStore()
    pcm = b"\x01\x02" * 100
    if cached_audio:
        store.add_audio("-- gemini live --", pcm_to_wav(pcm))
    else:
        pcm = b"\x00" * 32000
    entity.hass.data[DOMAIN][entity.entry.entry_id][GEMINI_TURN_STORE_KEY] = store
    request = SimpleNamespace(message_gen=_message_gen(), options={})

    response = await entity.async_stream_tts_audio(request)
    chunks = [chunk async for chunk in response.data_gen]
    if barge_in:
        assert chunks == [streaming_wav_header(), pcm]
    else:
        assert chunks == [pcm_to_wav(pcm)]
    with wave.open(io.BytesIO(b"".join(chunks)), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getframerate() == 16000
        assert wav.readframes(wav.getnframes()) == pcm


@pytest.mark.asyncio
@pytest.mark.parametrize("barge_in", [False, True])
async def test_placeholder_tts_waits_for_all_live_audio(barge_in: bool) -> None:
    """Issue #15: finishing placeholder text must not finish live playback."""
    cancelled = Mock()
    audio = AudioStream(on_cancel=cancelled)
    entity = _make_tts(barge_in=barge_in, audio=audio)
    text_finished = asyncio.Event()

    async def message() -> AsyncGenerator[str]:
        yield "-- gemini live -- unique-turn"
        text_finished.set()

    response = await entity.async_stream_tts_audio(
        SimpleNamespace(message_gen=message(), options={})
    )
    assert await anext(response.data_gen) == streaming_wav_header(
        16000 if barge_in else 24000
    )
    await asyncio.wait_for(text_finished.wait(), 1)

    # Text is already exhausted, but more provider audio may still arrive.
    pending_chunk = asyncio.create_task(anext(response.data_gen))
    try:
        done, _ = await asyncio.wait([pending_chunk], timeout=0.05)
        assert not done
        await audio.add_chunk(b"first audio")
        assert await asyncio.wait_for(pending_chunk, 1) == b"first audio"
        await audio.add_chunk(b"last audio")
        audio.finish()
        assert await anext(response.data_gen) == b"last audio"
        with pytest.raises(StopAsyncIteration):
            await anext(response.data_gen)
        cancelled.assert_not_called()
    finally:
        pending_chunk.cancel()
        await asyncio.gather(pending_chunk, return_exceptions=True)
        await response.data_gen.aclose()


@pytest.mark.asyncio
async def test_closing_tts_cancels_live_audio() -> None:
    """Closing playback cancels the provider stream."""
    cancelled = Mock()
    audio = AudioStream(on_cancel=cancelled)
    await audio.add_chunk(b"audio")
    entity = _make_tts(barge_in=True, audio=audio)

    request = SimpleNamespace(
        message_gen=_message_gen(), options={}, on_audio_interrupt=Mock()
    )
    response = await entity.async_stream_tts_audio(request)
    await anext(response.data_gen)
    assert await anext(response.data_gen) == b"audio"
    async with asyncio.timeout(1):
        await response.data_gen.aclose()
    cancelled.assert_called_once()
    audio.interrupt()
    request.on_audio_interrupt.assert_not_called()


@pytest.mark.parametrize("barge_in", [True, False])
@pytest.mark.parametrize(
    ("source", "target"),
    [
        (48000, 24000),
        (44100, 24000),
        (16000, 24000),
        (24000, 24000),
        (48000, 48000),
        (24000, 44100),
        (44100, 16000),
    ],
)
async def test_satellite_playback_rate(source, target, barge_in):
    audio = AudioStream()
    pcm = bytes(range(256)) * 12
    await audio.add_chunk(pcm[:103], source)
    await audio.add_chunk(pcm[103:])
    audio.finish()
    entity = _make_tts(barge_in=barge_in, audio=audio)
    request = SimpleNamespace(
        message_gen=_message_gen(), options={"preferred_sample_rate": str(target)}
    )
    response = await entity.async_stream_tts_audio(request)
    header, *chunks = [chunk async for chunk in response.data_gen]
    assert header == streaming_wav_header(target)
    if source == target:
        assert chunks == [pcm[:103], pcm[103:]]
    else:
        converter = PCMStreamResampler(target)
        assert b"".join(chunks) == converter.process(pcm, source) + converter.flush()


async def test_native_rate_when_satellite_does_not_request_conversion():
    audio = AudioStream()
    await audio.add_chunk(b"native", 48000)
    audio.finish()
    entity = _make_tts(barge_in=False, audio=audio)
    request = SimpleNamespace(message_gen=_message_gen(), options={})
    response = await entity.async_stream_tts_audio(request)
    assert [chunk async for chunk in response.data_gen] == [
        streaming_wav_header(48000),
        b"native",
    ]


async def test_interruption_discards_pending_filter_tail():
    audio = AudioStream()
    await audio.add_chunk(b"\x10\x20" * 480, 48000)
    entity = _make_tts(barge_in=True, audio=audio)
    request = SimpleNamespace(
        message_gen=_message_gen(), options={"preferred_sample_rate": 24000}
    )
    response = await entity.async_stream_tts_audio(request)
    assert await anext(response.data_gen) == streaming_wav_header(24000)
    assert await anext(response.data_gen)
    audio.interrupt()
    await audio.add_chunk(b"replacement!", 24000)
    audio.finish()
    assert [chunk async for chunk in response.data_gen] == [b"replacement!"]


@pytest.mark.parametrize("barge_in", [False, True])
async def test_cached_audio_uses_playback_rate(barge_in):
    entity = _make_tts(barge_in=barge_in, audio=AudioStream())
    store = TurnStore()
    entity.hass.data[DOMAIN][entity.entry.entry_id][GEMINI_TURN_STORE_KEY] = store
    message = "-- gemini live --"
    options = {"preferred_sample_rate": 24000}
    for streaming in (False, True):
        store.add_audio(message, pcm_to_wav(bytes(9600), 48000))
        if streaming:
            request = SimpleNamespace(message_gen=_message_gen(), options=options)
            response = await entity.async_stream_tts_audio(request)
            data = b"".join([chunk async for chunk in response.data_gen])
        else:
            _, data = await entity.async_get_tts_audio(message, "en", options)
        with wave.open(io.BytesIO(data), "rb") as wav:
            assert wav.getframerate() == 24000
            assert wav.readframes(wav.getnframes()) == bytes(4800)


class _FakeAnnounceSession:
    is_open = True

    def __init__(self, events, sent):
        self._events = events
        self._sent = sent

    async def send_text(self, text):
        self._sent.append(text)

    async def receive(self):
        for event in self._events:
            yield event


class _FakeAnnounceClient:
    def __init__(self, events, fail=False):
        self.events = events
        self.fail = fail
        self.sent: list[str] = []
        self.configs = []
        self.closed = 0

    def connect(self, config):
        self.configs.append(config)
        client = self

        class _Ctx:
            async def __aenter__(self):
                if client.fail:
                    raise RuntimeError("boom")
                return _FakeAnnounceSession(client.events, client.sent)

            async def __aexit__(self, *exc):
                client.closed += 1
                return False

        return _Ctx()


def _announce_tts(monkeypatch, client, *, barge_in=False, options=None, meter=None):
    entity = _make_tts(barge_in=barge_in, audio=AudioStream())
    entity.entry.options[CONF_ENABLE_ANNOUNCEMENTS] = True
    entity.entry.options.update(options or {})
    entry_data = entity.hass.data[DOMAIN][entity.entry.entry_id]
    entry_data[GEMINI_TURN_STORE_KEY] = TurnStore()
    entry_data[GEMINI_SESSION_MANAGER_KEY] = LiveSessionManager(meter)

    async def create(_api_key):
        return client

    monkeypatch.setattr(entity, "_async_create_client", create)
    monkeypatch.setattr(
        "custom_components.gemini_live.tts.TTSAudioResponse", _InterruptResponse
    )
    return entity


async def _text_gen(text):
    yield text


@pytest.mark.asyncio
async def test_announcement_text_is_read_aloud_in_the_configured_voice(monkeypatch):
    """Text without a live turn (an announcement) is spoken, not silent."""
    from custom_components.gemini_live.live import LiveEvent

    pcm = b"\x10\x00" * 2400
    client = _FakeAnnounceClient(
        [LiveEvent(audio=pcm), LiveEvent(audio=pcm), LiveEvent(turn_complete=True)]
    )
    entity = _announce_tts(
        monkeypatch,
        client,
        options={
            "voice": "en-gb-advisor-8",
            "model": "gemini-live-1",
            "speech_language": "en-GB",
        },
    )
    response = await entity.async_stream_tts_audio(
        SimpleNamespace(message_gen=_text_gen("Dinner is ready"), options={}, language="hu-HU")
    )
    chunks = [chunk async for chunk in response.data_gen]

    assert client.sent == ["Dinner is ready"]
    assert client.configs[0].speech_language == "en-GB"
    assert client.configs[0].voice == "en-gb-advisor-8"
    assert client.configs[0].model == "gemini-live-1"
    assert not client.configs[0].tools
    assert chunks[0] == streaming_wav_header(24000)
    assert b"".join(chunks[1:]) == pcm * 2


@pytest.mark.asyncio
async def test_announcement_audio_is_resampled_for_barge_in(monkeypatch):
    """Barge-in playback is 16 kHz, so synthesized 24 kHz speech is converted."""
    from custom_components.gemini_live.live import LiveEvent

    client = _FakeAnnounceClient(
        [LiveEvent(audio=b"\x10\x00" * 2400), LiveEvent(turn_complete=True)]
    )
    entity = _announce_tts(monkeypatch, client, barge_in=True)
    response = await entity.async_stream_tts_audio(
        SimpleNamespace(message_gen=_text_gen("Hello"), options={})
    )
    chunks = [chunk async for chunk in response.data_gen]
    assert chunks[0] == streaming_wav_header(16000)
    assert abs(len(b"".join(chunks[1:])) - 3200) <= 8


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [True, False])
async def test_announcement_uses_the_satellite_playback_rate(monkeypatch, streaming):
    """Announcements honor the preferred rate and the provider's own rate."""
    from custom_components.gemini_live.live import LiveEvent

    client = _FakeAnnounceClient(
        [
            LiveEvent(audio=b"\x10\x00" * 2400, audio_sample_rate=24000),
            LiveEvent(turn_complete=True),
        ]
    )
    entity = _announce_tts(monkeypatch, client)
    options = {"preferred_sample_rate": 48000}
    if streaming:
        response = await entity.async_stream_tts_audio(
            SimpleNamespace(message_gen=_text_gen("Hello"), options=options, language="hu-HU")
        )
        header, *chunks = [chunk async for chunk in response.data_gen]
        assert header == streaming_wav_header(48000)
        assert len(b"".join(chunks)) == 9600
    else:
        _, data = await entity.async_get_tts_audio("Hello", "hu-HU", options)
        with wave.open(io.BytesIO(data), "rb") as wav:
            assert wav.getframerate() == 48000
            assert wav.getnframes() == 4800
    assert "hu-HU" in entity.supported_languages
    assert client.configs[0].speech_language == "hu-HU"


@pytest.mark.asyncio
async def test_placeholder_without_audio_stays_silent(monkeypatch):
    """A live turn whose audio is missing must not be read out as text."""
    client = _FakeAnnounceClient([])
    entity = _announce_tts(monkeypatch, client)
    response = await entity.async_stream_tts_audio(
        SimpleNamespace(message_gen=_text_gen("-- gemini live -- abc123"), options={})
    )
    chunks = [chunk async for chunk in response.data_gen]
    assert client.sent == []
    assert chunks == [entity._get_dummy_wav()]


@pytest.mark.parametrize("provider", [None, PROVIDER_PERSONAPLEX, "unknown"])
async def test_announcement_requires_opted_in_gemini(monkeypatch, provider):
    entity = _announce_tts(monkeypatch, _FakeAnnounceClient([]))
    enabled_options = entity.default_options
    if provider is None:
        del entity.entry.options[CONF_ENABLE_ANNOUNCEMENTS]
    else:
        entity.entry.data[CONF_PROVIDER] = provider
    create = Mock(side_effect=AssertionError("Unexpected Gemini client"))
    monkeypatch.setattr(entity, "_async_create_client", create)
    assert entity.default_options != enabled_options
    assert await entity.async_get_tts_audio("Hello", "en") == ("wav", entity._get_dummy_wav())
    response = await entity.async_stream_tts_audio(
        SimpleNamespace(message_gen=_text_gen("Hello"), options={})
    )
    assert [chunk async for chunk in response.data_gen] == [entity._get_dummy_wav()]
    create.assert_not_called()


async def test_announcement_failure_is_evicted_and_retried(monkeypatch):
    from custom_components.gemini_live.live import LiveEvent

    client = _FakeAnnounceClient([], fail=True)
    entity = _announce_tts(monkeypatch, client)
    with pytest.raises(HomeAssistantError):
        await entity.async_get_tts_audio("Hello", "en")

    async def load():
        response = await entity.async_stream_tts_audio(
            SimpleNamespace(message_gen=_text_gen("Hello"), options={})
        )
        cache = TTSCache("hello", "wav", response.data_gen)
        manager = SimpleNamespace(mem_cache={"hello": cache})
        await SpeechManager._load_data_into_cache(
            manager, cache, entity, "Hello", False, "en", {}
        )
        return manager.mem_cache

    assert not await load()
    client.fail = False
    client.events = [LiveEvent(turn_complete=True)]
    assert not await load()
    client.events = [LiveEvent(audio=bytes(4800))]
    assert not await load()
    client.events.append(LiveEvent(turn_complete=True))
    assert "hello" in await load()


async def test_stalled_announcement_times_out_and_closes(monkeypatch):
    async def stalled_receive(self):
        await asyncio.Event().wait()
        yield

    monkeypatch.setattr(_FakeAnnounceSession, "receive", stalled_receive)
    monkeypatch.setattr("custom_components.gemini_live.tts.ANNOUNCE_TIMEOUT_SECONDS", 0.05)
    client = _FakeAnnounceClient([])
    entity = _announce_tts(monkeypatch, client)
    with pytest.raises(HomeAssistantError) as error:
        await entity.async_get_tts_audio("Hello", "en")
    assert isinstance(error.value.__cause__, TimeoutError)
    assert client.closed == 1


async def test_slow_playback_does_not_cancel_consumer(monkeypatch):
    from custom_components.gemini_live.live import LiveEvent

    monkeypatch.setattr("custom_components.gemini_live.tts.ANNOUNCE_TIMEOUT_SECONDS", 0.05)
    client = _FakeAnnounceClient([LiveEvent(audio=bytes(4800)), LiveEvent(turn_complete=True)])
    entity = _announce_tts(monkeypatch, client)
    response = await entity.async_stream_tts_audio(
        SimpleNamespace(message_gen=_text_gen("Hello"), options={})
    )
    await anext(response.data_gen)
    assert await anext(response.data_gen) == bytes(4800)
    await asyncio.sleep(0.1)
    assert await anext(response.data_gen, None) is None
    assert client.closed == 1


@pytest.mark.asyncio
async def test_announcement_non_streaming_returns_wav(monkeypatch):
    """The buffered TTS path returns the spoken announcement as one WAV."""
    from custom_components.gemini_live.live import LiveEvent

    pcm = b"\x10\x00" * 2400
    client = _FakeAnnounceClient([LiveEvent(audio=pcm), LiveEvent(turn_complete=True)])
    entity = _announce_tts(monkeypatch, client)
    extension, data = await entity.async_get_tts_audio("Hello", "en")
    assert extension == "wav"
    with wave.open(io.BytesIO(data), "rb") as wav:
        assert wav.getframerate() == 24000
        assert wav.readframes(wav.getnframes()) == pcm


def _usage_meter(monkeypatch, **limits):
    from custom_components.gemini_live import meter

    monkeypatch.setattr(meter, "persistent_notification", Mock())
    entry = SimpleNamespace(
        entry_id="test-entry",
        title="Kitchen",
        data={},
        options={meter.USAGE_OPTIONS: limits},
    )
    hass = SimpleNamespace(config=SimpleNamespace(currency="GBP"), data={})
    return meter.UsageMeter(hass, entry, Mock(), {})


@pytest.mark.asyncio
async def test_announcements_count_towards_usage_and_respect_budgets(monkeypatch):
    """An announcement is one metered request; over budget it fails without caching."""
    from custom_components.gemini_live.live import LiveEvent

    pcm = b"\x10\x00" * 2400
    client = _FakeAnnounceClient(
        [LiveEvent(usage={"tokens": 42}), LiveEvent(audio=pcm), LiveEvent(turn_complete=True)]
    )
    usage = _usage_meter(monkeypatch, limit_day_requests=1)
    entity = _announce_tts(monkeypatch, client, meter=usage)

    async def speak():
        response = await entity.async_stream_tts_audio(
            SimpleNamespace(message_gen=_text_gen("Dinner is ready"), options={})
        )
        return b"".join([chunk async for chunk in response.data_gen])

    assert await speak() == streaming_wav_header(24000) + pcm
    values = usage.snapshot()
    assert values["day_requests"] == values["day_connections"] == 1
    assert values["day_tokens"] == 42

    with pytest.raises(HomeAssistantError):
        await speak()
    assert len(client.configs) == 1
    assert usage.snapshot()["day_requests"] == 1

    manager = entity.hass.data[DOMAIN]["test-entry"][GEMINI_SESSION_MANAGER_KEY]
    assert not manager._connections
    assert not manager._completed_conversations
    assert not manager._sessions_to_retire
    assert not manager._active_turn_tasks


@pytest.mark.asyncio
async def test_stopping_an_announcement_closes_its_session(monkeypatch):
    """Playback stopped early must not leave the connection open."""
    from custom_components.gemini_live.live import LiveEvent

    client = _FakeAnnounceClient([LiveEvent(audio=b"\x10\x00" * 2400)] * 3)
    entity = _announce_tts(monkeypatch, client)
    response = await entity.async_stream_tts_audio(
        SimpleNamespace(message_gen=_text_gen("Dinner is ready"), options={})
    )
    await anext(response.data_gen)
    await anext(response.data_gen)
    await response.data_gen.aclose()

    manager = entity.hass.data[DOMAIN]["test-entry"][GEMINI_SESSION_MANAGER_KEY]
    assert client.closed == 1
    assert not manager._connections
    assert not manager._sessions_to_retire


def test_other_providers_keep_the_silent_fallback():
    """Only the Gemini provider can read arbitrary text."""
    from custom_components.gemini_live.tts import (
        ElevenLabsAgentsTTS,
        GPTRealtimeTTS,
        NovaBedrockTTS,
        QwenRealtimeTTS,
    )

    assert GeminiLiveTTS.can_synthesize_text
    for cls in (GPTRealtimeTTS, QwenRealtimeTTS, NovaBedrockTTS, ElevenLabsAgentsTTS):
        assert not cls.can_synthesize_text

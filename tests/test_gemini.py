"""Tests for the Gemini Live adapter's barge-in behaviour."""

import asyncio
import sys
from threading import get_ident
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, call

import pytest
from google.genai import types

from gemini_live.gemini import (
    GeminiClientCache,
    GeminiLiveClient,
    GeminiLiveSession,
    GeminiVoice,
    _gemini_config,
    async_create_gemini_client,
    async_list_gemini_voices,
)
from gemini_live.live import LiveConfig, LiveEvent, LiveTool


async def test_client_cache_shares_creation_across_turns(monkeypatch):
    cache = GeminiClientCache()
    hass = SimpleNamespace(
        async_create_task=lambda coro, name: asyncio.create_task(coro, name=name),
        async_add_executor_job=AsyncMock(),
    )
    creating = asyncio.Event()
    created = asyncio.Event()
    sdk = SimpleNamespace(aio=SimpleNamespace(aclose=AsyncMock()), close=lambda: None)
    client = GeminiLiveClient(sdk)

    async def create(_hass, _api_key, _affective_dialog):
        creating.set()
        await created.wait()
        return client

    factory = AsyncMock(side_effect=create)
    monkeypatch.setattr("gemini_live.gemini.async_create_gemini_client", factory)
    first_turn = asyncio.create_task(cache.async_get(hass, "key", False))
    await creating.wait()
    turn = asyncio.create_task(cache.async_get(hass, "key", False))
    first_turn.cancel()
    await asyncio.gather(first_turn, return_exceptions=True)
    created.set()
    assert await turn is client
    assert await cache.async_get(hass, "key", False) is client
    factory.assert_awaited_once_with(hass, "key", False)

    await cache.async_close(hass)
    sdk.aio.aclose.assert_awaited_once()
    hass.async_add_executor_job.assert_awaited_once_with(sdk.close)


async def test_client_cache_retries_failures_and_separates_sdk_options(monkeypatch):
    hass = SimpleNamespace(
        async_create_task=lambda coro, name: asyncio.create_task(coro, name=name),
    )
    cache = GeminiClientCache()
    standard, beta = object(), object()
    factory = AsyncMock(side_effect=[RuntimeError("failed"), standard, beta])
    monkeypatch.setattr("gemini_live.gemini.async_create_gemini_client", factory)

    with pytest.raises(RuntimeError, match="failed"):
        await cache.async_get(hass, "key", False)
    assert await cache.async_get(hass, "key", False) is standard
    assert await cache.async_get(hass, "key", True) is beta
    assert await cache.async_get(hass, "key", False) is standard
    assert factory.await_count == 3


def _make_config(**overrides) -> LiveConfig:
    defaults = {"model": "m", "voice": "v", "system_instruction": "s"}
    defaults.update(overrides)
    return LiveConfig(**defaults)


def _server_content(**overrides):
    defaults = {
        "model_turn": None,
        "output_transcription": None,
        "input_transcription": None,
        "interrupted": False,
        "turn_complete": False,
        "interaction_status": None,
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _sdk_response(server_content=None, **attributes):
    return SimpleNamespace(
        tool_call=None,
        server_content=server_content,
        go_away=None,
        session_resumption_update=None,
        **attributes,
    )


class _FakeSDKSession:
    def __init__(self, responses):
        self._responses = responses

    async def receive(self):
        for response in self._responses:
            yield response


class _TurnBoundedFakeSDKSession:
    """Model the SDK returning one iterator per completed server turn."""

    def __init__(self, turns):
        self._turns = iter(turns)
        self.receive_count = 0

    async def receive(self):
        self.receive_count += 1
        for response in next(self._turns, []):
            yield response


class _FakeConnectContext:
    def __init__(self, session):
        self.session = session

    async def __aenter__(self):
        return self.session

    async def __aexit__(self, *_exc):
        return None


class _FakeSDKClient:
    def __init__(self, session):
        self.context = _FakeConnectContext(session)
        self.aio = SimpleNamespace(
            live=SimpleNamespace(connect=lambda **_kwargs: self.context)
        )


async def _collect(session: GeminiLiveSession) -> list[LiveEvent]:
    return [event async for event in session.receive()]


def test_gemini_config_without_barge_in_uses_manual_activity():
    config = _gemini_config(_make_config())

    assert config["realtime_input_config"] == {
        "automatic_activity_detection": {"disabled": True},
        "activity_handling": "NO_INTERRUPTION",
        "turn_coverage": "TURN_INCLUDES_ONLY_ACTIVITY"
    }


async def test_gemini_manual_audio_boundaries_across_reused_session():
    sdk = SimpleNamespace(send_realtime_input=AsyncMock())
    session = GeminiLiveSession(sdk)

    await session.send_audio(b"first")
    await session.send_audio(b"second")
    await session.end_audio()
    await session.end_audio()
    await session.send_audio(b"next turn")
    await session.end_audio()

    assert sdk.send_realtime_input.await_args_list == [
        call(activity_start=types.ActivityStart()),
        call(audio=types.Blob(data=b"first", mime_type="audio/pcm;rate=16000")),
        call(audio=types.Blob(data=b"second", mime_type="audio/pcm;rate=16000")),
        call(activity_end=types.ActivityEnd()),
        call(activity_start=types.ActivityStart()),
        call(audio=types.Blob(data=b"next turn", mime_type="audio/pcm;rate=16000")),
        call(activity_end=types.ActivityEnd()),
    ]
    assert session.last_outgoing == "realtime activity_end"


async def test_gemini_empty_audio_does_not_open_manual_turn():
    sdk = SimpleNamespace(send_realtime_input=AsyncMock())
    session = GeminiLiveSession(sdk)

    await session.end_audio()
    await session.send_audio(b"")
    await session.end_audio()

    sdk.send_realtime_input.assert_not_awaited()


async def test_gemini_manual_mode_supports_typed_then_voice_turns():
    sdk = SimpleNamespace(
        send_realtime_input=AsyncMock(), send_client_content=AsyncMock()
    )
    session = GeminiLiveSession(sdk)

    await session.send_text("Turn on the lights")

    sdk.send_client_content.assert_awaited_once_with(
        turns={"role": "user", "parts": [{"text": "Turn on the lights"}]},
        turn_complete=True,
    )
    sdk.send_realtime_input.assert_not_awaited()
    assert session.last_outgoing == "client_content text (18 chars)"

    await session.send_audio(b"voice")
    await session.end_audio()
    assert sdk.send_realtime_input.await_args_list[0] == call(
        activity_start=types.ActivityStart()
    )
    assert sdk.send_realtime_input.await_args_list[-1] == call(
        activity_end=types.ActivityEnd()
    )


async def test_gemini_barge_in_keeps_automatic_audio_and_text_activity():
    sdk = SimpleNamespace(
        send_realtime_input=AsyncMock(), send_client_content=AsyncMock()
    )
    session = GeminiLiveSession(sdk, support_barge_in=True)

    await session.send_audio(b"voice")
    await session.end_audio()
    await session.send_text("hello")

    assert sdk.send_realtime_input.await_args_list == [
        call(audio=types.Blob(data=b"voice", mime_type="audio/pcm;rate=16000")),
        call(audio_stream_end=True),
        call(text="hello"),
    ]
    sdk.send_client_content.assert_not_awaited()


def test_gemini_config_barge_in_enables_activity_interruption():
    config = _gemini_config(_make_config(support_barge_in=True))

    realtime_input = config["realtime_input_config"]
    assert realtime_input["automatic_activity_detection"]["disabled"] is False
    assert realtime_input["activity_handling"] == "START_OF_ACTIVITY_INTERRUPTS"
    assert realtime_input["turn_coverage"] == "TURN_INCLUDES_ONLY_ACTIVITY"


def test_gemini_config_barge_in_does_not_change_other_settings():
    legacy = _gemini_config(_make_config())
    barge_in = _gemini_config(_make_config(support_barge_in=True))

    for key in legacy:
        if key != "realtime_input_config":
            assert legacy[key] == barge_in[key]


def test_gemini_config_legacy_tools_have_no_behaviour():
    config = _gemini_config(
        _make_config(
            model="gemini-3.1-flash-live-preview",
            tools=[LiveTool("my_tool", "does things", {"type": "object"})],
        )
    )

    declaration = config["tools"][0]["function_declarations"][0]
    assert "behavior" not in declaration


def test_gemini_config_38_live_tools_opt_into_blocking_behaviour():
    config = _gemini_config(
        _make_config(
            model="gemini-3.8-live",
            tools=[LiveTool("my_tool", "does things", {"type": "object"})],
        )
    )

    declaration = config["tools"][0]["function_declarations"][0]
    assert declaration["behavior"] == "BLOCKING"
    assert declaration["parameters"] == {
        "type": "OBJECT",
        "properties": {"json": {"type": "STRING"}},
        "required": [],
    }


@pytest.mark.parametrize(
    ("model", "level", "expected_level", "behavior"),
    [
        ("gemini-live-1", None, None, "BLOCKING"),
        ("gemini-live-1", "minimal", None, "BLOCKING"),
        ("gemini-live-1", "low", "low", "NON_BLOCKING"),
        ("gemini-live-1", "medium", "medium", "NON_BLOCKING"),
        ("gemini-live-1", "high", "high", "NON_BLOCKING"),
        ("gemini-4-live", None, None, "BLOCKING"),
        ("gemini-4-live", "minimal", None, "BLOCKING"),
        ("gemini-4-live", "low", "low", "NON_BLOCKING"),
        ("gemini-4-live", "medium", "medium", "NON_BLOCKING"),
        ("gemini-4-live", "high", "high", "NON_BLOCKING"),
        ("gemini-3.8-live-extended-thinking", None, "low", "NON_BLOCKING"),
        ("gemini-3.8-live-extended-thinking", "high", "high", "NON_BLOCKING"),
        ("gemini-3.8-live", "high", None, "BLOCKING"),
    ],
)
def test_gemini_config_thinking_levels_and_tool_behavior(
    model, level, expected_level, behavior
):
    config = _gemini_config(
        _make_config(
            model=model,
            thinking_level=level,
            tools=[LiveTool("my_tool", "does things")],
        )
    )

    declaration = config["tools"][0]["function_declarations"][0]
    assert declaration["behavior"] == behavior
    assert config.get("thinking_config") == (
        {"thinking_level": expected_level} if expected_level else None
    )


@pytest.mark.parametrize("model", ["gemini-live-1", "gemini-4-live"])
def test_gemini_4_live_uses_fast_mode_with_extended_voice_and_locale(model):
    config = _gemini_config(
        _make_config(
            model=model,
            voice="en-gb-storyteller-4",
            speech_language="en-GB",
            use_extended_voices=True,
            thinking_level="minimal",
            tools=[LiveTool("my_tool", "does things")],
        )
    )

    assert config["speech_config"] == {
        "voice_config": {"voice": "en-gb-storyteller-4"},
        "language_code": "en-GB",
    }
    assert "thinking_config" not in config
    assert config["tools"][0]["function_declarations"][0]["behavior"] == "BLOCKING"


@pytest.mark.parametrize("model", ["gemini-3.8-live", "gemini-4-live"])
@pytest.mark.parametrize("language", ["hu-HU", "hu", ""])
def test_input_language_hint_is_independent_of_spoken_reply(model, language):
    config = _gemini_config(
        _make_config(model=model, input_language=language, speech_language="en-GB")
    )
    expected = {"language_codes": [language]} if language else {}
    assert config["input_audio_transcription"] == expected
    assert config["speech_config"]["language_code"] == "en-GB"
    transcription = types.LiveConnectConfig(**config).input_audio_transcription
    assert transcription.language_codes == ([language] if language else None)


def test_gemini_speech_locale_is_optional_and_gated_by_model():
    for model, language, expected in (
        ("gemini-live-1", "de-DE", {"language_code": "de-DE"}),
        ("gemini-4-live", "", {}),
        ("gemini-3.8-live", "en-AU", {"language_code": "en-AU"}),
        ("gemini-3.8-live-extended-thinking", "en-GB", {"language_code": "en-GB"}),
        ("gemini-2.5-flash-native-audio-preview-12-2025", "en-AU", {}),
    ):
        config = _gemini_config(
            _make_config(model=model, voice="Puck", speech_language=language)
        )
        assert config["speech_config"] == {
            "voice_config": {"prebuilt_voice_config": {"voice_name": "Puck"}},
            **expected,
        }


async def test_gemini_voice_catalog_fetches_all_prebuilt_pages(monkeypatch):
    loop_thread = get_ident()
    client = MagicMock()
    voice = SimpleNamespace(
        id="en-gb-storyteller-4", display_name="Storyteller", language_code="en-GB"
    )

    def list_voices(*, type_, page_size, page_token, timeout):
        assert get_ident() != loop_thread
        assert type_ == ["prebuilt"]
        assert page_size == 1000
        assert 0 < timeout <= 15
        if page_token is None:
            return SimpleNamespace(voices=[], next_page_token="next")
        assert page_token == "next"
        return SimpleNamespace(voices=[voice], next_page_token=None)

    client.__enter__.return_value.voices.list.side_effect = list_voices
    monkeypatch.setattr("google.genai.Client", lambda **kwargs: client)
    hass = SimpleNamespace(async_add_executor_job=asyncio.to_thread)

    assert await async_list_gemini_voices(hass, "key") == [
        GeminiVoice("en-gb-storyteller-4", "Storyteller", "en-GB")
    ]
    client.__exit__.assert_called_once_with(None, None, None)


async def test_voice_catalog_timeout_stops_pagination_and_closes_client(monkeypatch):
    client = MagicMock()
    voice_list = client.__enter__.return_value.voices.list
    voice_list.return_value = SimpleNamespace(voices=[], next_page_token="next")
    monkeypatch.setattr("google.genai.Client", lambda **kwargs: client)
    times = iter([0, 2, 16])
    monkeypatch.setattr("gemini_live.gemini.monotonic", lambda: next(times))
    hass = SimpleNamespace(async_add_executor_job=asyncio.to_thread)

    with pytest.raises(TimeoutError):
        await async_list_gemini_voices(hass, "key")

    voice_list.assert_called_once_with(
        type_=["prebuilt"], page_size=1000, page_token=None, timeout=13
    )
    client.__exit__.assert_called_once()


def test_gemini_config_search_grounding_combines_with_function_tools():
    config = _gemini_config(
        _make_config(
            model="gemini-3.8-live",
            search_grounding=True,
            tools=[LiveTool("my_tool", "does things")],
        )
    )

    assert config["tools"][0] == {"google_search": {}}
    assert config["tools"][1]["function_declarations"][0]["name"] == "my_tool"


def test_gemini_config_affective_dialog_only_for_25_native_audio():
    enabled = _gemini_config(
        _make_config(
            model="gemini-2.5-flash-native-audio-preview-12-2025",
            affective_dialog=True,
        )
    )
    assert enabled["generation_config"] == {"enable_affective_dialog": True}
    assert "enable_affective_dialog" not in enabled
    assert "proactivity" not in enabled

    disabled = _gemini_config(
        _make_config(
            model="gemini-2.5-flash-native-audio-preview-12-2025",
            affective_dialog=False,
        )
    )
    assert "generation_config" not in disabled

    for model in (
        "gemini-3.8-live",
        "gemini-3.8-live-extended-thinking",
        "gemini-3.1-flash-live-preview",
    ):
        removed = _gemini_config(
            _make_config(model=model, affective_dialog=True)
        )
        assert "generation_config" not in removed


async def test_gemini_client_pins_v1beta(monkeypatch):
    captured = {}

    class _FakeHttpOptions:
        def __init__(self, api_version=None):
            self.api_version = api_version
            captured["api_version"] = api_version

    class _FakeClient:
        def __init__(self, api_key=None, http_options=None):
            self.api_key = api_key
            self.http_options = http_options

    class _FakeGenaiModule:
        types = SimpleNamespace(HttpOptions=_FakeHttpOptions)
        Client = _FakeClient

    monkeypatch.setitem(
        sys.modules, "google", SimpleNamespace(genai=_FakeGenaiModule)
    )
    monkeypatch.setitem(sys.modules, "google.genai", _FakeGenaiModule)

    class _Hass:
        async def async_add_executor_job(self, func):
            return func()

    client = await async_create_gemini_client(
        _Hass(), "test-key", affective_dialog=True
    )

    assert isinstance(client, GeminiLiveClient)
    assert client._client.api_key == "test-key"
    assert client._client.http_options is not None
    assert captured["api_version"] == "v1beta"

    client = await async_create_gemini_client(_Hass(), "test-key")

    assert isinstance(client, GeminiLiveClient)
    assert client._client.http_options is None


async def test_gemini_interrupted_event_is_normalized():
    session = GeminiLiveSession(
        _FakeSDKSession(
            [
                _sdk_response(_server_content(interrupted=True)),
            ]
        )
    )

    events = await _collect(session)

    assert events == [LiveEvent(interrupted=True, turn_complete=False)]


async def test_gemini_combined_interrupted_and_turn_complete_single_event():
    session = GeminiLiveSession(
        _FakeSDKSession(
            [
                _sdk_response(_server_content(interrupted=True, turn_complete=True)),
            ]
        )
    )

    events = await _collect(session)

    assert events == [LiveEvent(interrupted=True, turn_complete=True)]


async def test_gemini_plain_turn_complete_remains_terminal_marker():
    session = GeminiLiveSession(
        _FakeSDKSession(
            [
                _sdk_response(_server_content(turn_complete=True)),
            ]
        )
    )

    events = await _collect(session)

    assert events == [LiveEvent(turn_complete=True)]


@pytest.mark.parametrize(
    ("model", "expected_receives"),
    [
        ("gemini-live-1", 3),
        ("gemini-4-live", 3),
        ("gemini-3.8-live-extended-thinking", 2),
    ],
)
async def test_gemini_4_thinking_tracks_status_across_utterances(model, expected_receives):
    sdk_session = _TurnBoundedFakeSDKSession(
        [
            [
                _sdk_response(
                    _server_content(
                        turn_complete=True,
                        interaction_status="IN_PROGRESS",
                    ),
                )
            ],
            [
                _sdk_response(_server_content(turn_complete=True)),
            ],
            [
                _sdk_response(
                    _server_content(
                        interaction_status="IDLE",
                    ),
                )
            ],
        ]
    )
    client = GeminiLiveClient(_FakeSDKClient(sdk_session))
    async with client.connect(_make_config(model=model, thinking_level="medium")) as session:
        events = await _collect(session)

    assert events == [LiveEvent(turn_complete=True)]
    assert sdk_session.receive_count == expected_receives


async def test_gemini_server_content_without_interrupted_attribute():
    # Older SDK payloads may not carry the interrupted attribute at all.
    content = SimpleNamespace(
        model_turn=None,
        output_transcription=None,
        input_transcription=None,
        turn_complete=True,
    )
    session = GeminiLiveSession(_FakeSDKSession([_sdk_response(content)]))

    events = await _collect(session)

    assert events == [LiveEvent(interrupted=False, turn_complete=True)]


async def test_gemini_full_interrupted_sequence_normalization():
    session = GeminiLiveSession(
        _FakeSDKSession(
            [
                _sdk_response(_server_content(turn_complete=True, interrupted=False)),
                _sdk_response(_server_content(interrupted=True, turn_complete=True)),
            ]
        )
    )

    events = await _collect(session)

    assert [event.turn_complete for event in events] == [True, True]
    assert [event.interrupted for event in events] == [False, True]


async def test_gemini_barge_in_reenters_sdk_receive_for_replacement_turn():
    sdk_session = _TurnBoundedFakeSDKSession(
        [
            [
                _sdk_response(_server_content(interrupted=True)),
                _sdk_response(
                    _server_content(turn_complete=True)
                )
            ],
            [_sdk_response(_server_content(turn_complete=True))],
        ]
    )
    session = GeminiLiveSession(sdk_session, support_barge_in=True)

    events = await _collect(session)

    assert events == [
        LiveEvent(interrupted=True),
        LiveEvent(turn_complete=True),
        LiveEvent(turn_complete=True),
    ]
    assert sdk_session.receive_count == 3


async def test_gemini_client_passes_barge_in_mode_to_session():
    sdk_session = _TurnBoundedFakeSDKSession(
        [
            [_sdk_response(_server_content(interrupted=True, turn_complete=True))],
            [_sdk_response(_server_content(turn_complete=True))],
        ]
    )
    client = GeminiLiveClient(_FakeSDKClient(sdk_session))

    async with client.connect(_make_config(support_barge_in=True)) as session:
        events = await _collect(session)

    assert events[-1] == LiveEvent(turn_complete=True)
    assert sdk_session.receive_count == 3


async def test_gemini_legacy_does_not_reenter_sdk_receive():
    sdk_session = _TurnBoundedFakeSDKSession(
        [
            [
                _sdk_response(
                    _server_content(interrupted=True, turn_complete=True)
                )
            ],
            [_sdk_response(_server_content(turn_complete=True))],
        ]
    )
    session = GeminiLiveSession(sdk_session, support_barge_in=False)

    events = await _collect(session)

    assert events == [LiveEvent(interrupted=True, turn_complete=True)]
    assert sdk_session.receive_count == 1


async def test_barge_in_receives_next_utterance_after_normal_turn_completion():
    sdk_session = _TurnBoundedFakeSDKSession(
        [
            [_sdk_response(_server_content(turn_complete=True))],
            [
                _sdk_response(
                    _server_content(
                        input_transcription=SimpleNamespace(text="Stop, a new question")
                    )
                ),
                _sdk_response(
                    _server_content(
                        model_turn=SimpleNamespace(
                            parts=[
                                SimpleNamespace(
                                    text=None,
                                    inline_data=SimpleNamespace(data=b"replacement"),
                                )
                            ]
                        )
                    )
                ),
                _sdk_response(_server_content(turn_complete=True)),
            ],
        ]
    )
    events = await _collect(GeminiLiveSession(sdk_session, support_barge_in=True))
    assert events == [
        LiveEvent(turn_complete=True),
        LiveEvent(input_transcript="Stop, a new question"),
        LiveEvent(audio=b"replacement"),
        LiveEvent(turn_complete=True),
    ]
    assert sdk_session.receive_count == 3  # Two turns followed by transport EOF.


async def test_barge_in_listener_waits_after_normal_completion_and_can_be_cancelled():
    entered_next_turn = asyncio.Event()
    never_respond = asyncio.Event()

    class WaitingSDKSession:
        def __init__(self):
            self.receive_count = 0

        async def receive(self):
            self.receive_count += 1
            if self.receive_count == 1:
                yield _sdk_response(_server_content(turn_complete=True))
                return
            entered_next_turn.set()
            await never_respond.wait()

    session = GeminiLiveSession(WaitingSDKSession(), support_barge_in=True)
    task = asyncio.create_task(_collect(session))
    try:
        await asyncio.wait_for(entered_next_turn.wait(), timeout=1)
        assert not task.done()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert task.cancelled()


@pytest.mark.parametrize(
    ("mime_type", "rate"),
    [
        ("audio/pcm;rate=48000", 48000),
        ('audio/pcm; channels=1; RATE="44100"', 44100),
        ("audio/pcm;rate=invalid", None),
        ("audio/pcm;rate=0", None),
        (None, None),
    ],
)
async def test_reply_sample_rate(mime_type, rate):
    blob = SimpleNamespace(data=b"pcm", mime_type=mime_type)
    turn = SimpleNamespace(parts=[SimpleNamespace(text=None, inline_data=blob)])
    sdk = _FakeSDKSession(
        [_sdk_response(_server_content(model_turn=turn, turn_complete=True))]
    )
    events = await _collect(GeminiLiveSession(sdk, support_barge_in=False))
    assert events[0] == LiveEvent(audio=b"pcm", audio_sample_rate=rate)

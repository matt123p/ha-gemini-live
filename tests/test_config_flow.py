"""Tests for the config flow schema's barge-in and affective dialog settings."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from homeassistant.const import CONF_LLM_HASS_API
import voluptuous as vol
from gemini_live.config_flow import (
    GeminiLiveConfigFlow,
    GeminiLiveOptionsFlowHandler,
    _needs_model_specific_refresh,
    _provider_schema,
    _strip_unsupported_settings,
)
from gemini_live.const import (
    CONF_FOLLOW_UP_SENSITIVITY,
    CONF_AFFECTIVE_DIALOG,
    CONF_API_KEY,
    CONF_ENABLE_ANNOUNCEMENTS,
    CONF_MODEL,
    CONF_RESPONSE_TIMEOUT,
    CONF_SEARCH_GROUNDING,
    CONF_ENABLE_SOUND_RESPONSES,
    CONF_SPEECH_LANGUAGE,
    CONF_SUPPORT_BARGE_IN,
    CONF_THINKING_LEVEL,
    CONF_USE_EXTENDED_VOICES,
    CONF_VOICE,
    DEFAULT_AFFECTIVE_DIALOG,
    DEFAULT_RESPONSE_TIMEOUT,
    DEFAULT_SEARCH_GROUNDING,
    DEFAULT_THINKING_LEVEL,
    DEFAULT_SUPPORT_BARGE_IN,
    GEMINI_4_LIVE_MODEL,
    GEMINI_LIVE_1_MODEL,
    PROVIDER_GEMINI,
    PROVIDER_OPENAI,
    PROVIDER_OPENAI_LIVE,
    PROVIDER_PERSONAPLEX,
)
from gemini_live.gemini import GeminiVoice

_VALID_VOICE = {PROVIDER_GEMINI: "Puck", PROVIDER_OPENAI: "marin"}


def _validator(schema: vol.Schema, key: str) -> Any:
    return next(
        value for marker, value in schema.schema.items() if marker.schema == key
    )


def _available_models(schema: vol.Schema) -> list[str]:
    model_validator = _validator(schema, CONF_MODEL)
    if hasattr(model_validator, "container"):
        return list(model_validator.container)
    return list(model_validator.config["options"])


def test_gemini_models_use_dropdown_and_include_extended_thinking() -> None:
    schema = _provider_schema(PROVIDER_GEMINI)
    model_selector = _validator(schema, CONF_MODEL)

    assert model_selector.config["mode"] == "dropdown"
    assert GEMINI_LIVE_1_MODEL in _available_models(schema)
    assert GEMINI_4_LIVE_MODEL in _available_models(schema)
    assert "gemini-3.8-live-extended-thinking" in _available_models(schema)


def test_announcements_are_opt_in_for_gemini_only() -> None:
    values = {
        CONF_API_KEY: "key",
        CONF_MODEL: "gemini-3.8-live",
        CONF_VOICE: _VALID_VOICE[PROVIDER_GEMINI],
    }
    assert _provider_schema(PROVIDER_GEMINI)(values)[CONF_ENABLE_ANNOUNCEMENTS] is False
    enabled = _provider_schema(PROVIDER_GEMINI, {CONF_ENABLE_ANNOUNCEMENTS: True})
    assert enabled(values)[CONF_ENABLE_ANNOUNCEMENTS] is True
    assert CONF_ENABLE_ANNOUNCEMENTS not in _provider_schema(PROVIDER_OPENAI).schema


def test_search_grounding_is_a_gemini_preference() -> None:
    gemini_keys = [marker.schema for marker in _provider_schema(PROVIDER_GEMINI).schema]
    openai_keys = [marker.schema for marker in _provider_schema(PROVIDER_OPENAI).schema]

    assert CONF_SEARCH_GROUNDING in gemini_keys
    assert CONF_SEARCH_GROUNDING not in openai_keys

    result = _provider_schema(PROVIDER_GEMINI)(
        {
            CONF_API_KEY: "key",
            CONF_MODEL: "gemini-3.8-live",
            CONF_VOICE: _VALID_VOICE[PROVIDER_GEMINI],
        }
    )
    assert result[CONF_SEARCH_GROUNDING] is DEFAULT_SEARCH_GROUNDING
    assert DEFAULT_SEARCH_GROUNDING is False


@pytest.mark.parametrize("provider", [PROVIDER_GEMINI, PROVIDER_OPENAI])
def test_adaptive_follow_up_options(provider):
    schema = _provider_schema(provider)
    values = {
        CONF_API_KEY: "key",
        CONF_MODEL: _available_models(schema)[0],
        CONF_VOICE: _VALID_VOICE[provider],
    }
    assert schema(values)[CONF_FOLLOW_UP_SENSITIVITY] == "off"
    options = _validator(schema, CONF_FOLLOW_UP_SENSITIVITY).config["options"]
    assert [option["label"] for option in options] == ["High", "Normal", "Low", "Off"]
    for sensitivity in ("high", "normal", "low", "off"):
        current = {CONF_FOLLOW_UP_SENSITIVITY: sensitivity}
        result = _provider_schema(provider, current)(values)
        assert result[CONF_FOLLOW_UP_SENSITIVITY] == sensitivity


def test_response_timeout_defaults_and_exposes_range() -> None:
    schema = _provider_schema(PROVIDER_GEMINI)
    result = schema(
        {
            CONF_API_KEY: "key",
            CONF_MODEL: "gemini-3.8-live",
            CONF_VOICE: _VALID_VOICE[PROVIDER_GEMINI],
        }
    )

    assert result[CONF_RESPONSE_TIMEOUT] == DEFAULT_RESPONSE_TIMEOUT == 60
    timeout_selector = _validator(schema, CONF_RESPONSE_TIMEOUT)
    assert timeout_selector.config["min"] == 15
    assert timeout_selector.config["max"] == 120


def test_sound_responses_are_opt_in_and_preserved_in_options() -> None:
    for provider in (PROVIDER_GEMINI, PROVIDER_OPENAI):
        input_data = {
            CONF_API_KEY: "key",
            CONF_MODEL: _available_models(_provider_schema(provider))[0],
            CONF_VOICE: _VALID_VOICE[provider],
        }
        assert (
            _provider_schema(provider)(input_data)[CONF_ENABLE_SOUND_RESPONSES] is False
        )
        assert (
            _provider_schema(provider, {CONF_ENABLE_SOUND_RESPONSES: True})(input_data)[
                CONF_ENABLE_SOUND_RESPONSES
            ]
            is True
        )
    assert CONF_ENABLE_SOUND_RESPONSES not in [
        marker.schema for marker in _provider_schema(PROVIDER_PERSONAPLEX).schema
    ]


def test_llm_api_selector_lists_registered_apis(monkeypatch) -> None:
    """Offer every registered API, including third-party memory APIs."""
    monkeypatch.setattr(
        "gemini_live.config_flow.llm.async_get_apis",
        lambda _hass: [
            SimpleNamespace(id="assist", name="Assist"),
            SimpleNamespace(id="memory", name="Memory Management"),
        ],
    )

    schema = _provider_schema(
        PROVIDER_GEMINI,
        {CONF_LLM_HASS_API: ["assist", "memory"]},
        SimpleNamespace(),
    )
    api_selector = _validator(schema, CONF_LLM_HASS_API)

    assert api_selector.config["multiple"] is True
    assert api_selector.config["options"] == [
        {"value": "assist", "label": "Assist"},
        {"value": "memory", "label": "Memory Management"},
    ]
    marker = next(
        marker for marker in schema.schema if marker.schema == CONF_LLM_HASS_API
    )
    assert marker.description["suggested_value"] == ["assist", "memory"]


def test_llm_api_selector_defaults_to_assist_and_ignores_missing_apis(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "gemini_live.config_flow.llm.async_get_apis",
        lambda _hass: [SimpleNamespace(id="assist", name="Assist")],
    )

    schema = _provider_schema(PROVIDER_OPENAI, hass=SimpleNamespace())
    marker = next(
        marker for marker in schema.schema if marker.schema == CONF_LLM_HASS_API
    )
    assert marker.description["suggested_value"] == ["assist"]
    assert marker.default() == ["assist"]

    result = schema(
        {
            CONF_API_KEY: "key",
            CONF_MODEL: "gpt-realtime-2.1",
            CONF_VOICE: _VALID_VOICE[PROVIDER_OPENAI],
        }
    )
    assert result[CONF_LLM_HASS_API] == ["assist"]

    schema = _provider_schema(
        PROVIDER_GEMINI,
        {CONF_LLM_HASS_API: ["removed-api"]},
        SimpleNamespace(),
    )
    marker = next(
        marker for marker in schema.schema if marker.schema == CONF_LLM_HASS_API
    )
    assert marker.description["suggested_value"] == []


def test_llm_api_selector_preserves_explicit_empty_selection(monkeypatch) -> None:
    """Do not re-enable Assist after a user explicitly disables all APIs."""
    monkeypatch.setattr(
        "gemini_live.config_flow.llm.async_get_apis",
        lambda _hass: [SimpleNamespace(id="assist", name="Assist")],
    )

    schema = _provider_schema(
        PROVIDER_GEMINI,
        {CONF_LLM_HASS_API: []},
        SimpleNamespace(),
    )
    result = schema(
        {
            CONF_API_KEY: "key",
            CONF_MODEL: "gemini-3.8-live",
            CONF_VOICE: _VALID_VOICE[PROVIDER_GEMINI],
        }
    )

    assert result[CONF_LLM_HASS_API] == []


def test_llm_api_selector_hidden_for_provider_without_tools(monkeypatch) -> None:
    monkeypatch.setattr(
        "gemini_live.config_flow.llm.async_get_apis",
        lambda _hass: [SimpleNamespace(id="assist", name="Assist")],
    )

    keys = [
        marker.schema
        for marker in _provider_schema(
            PROVIDER_PERSONAPLEX, hass=SimpleNamespace()
        ).schema
    ]
    assert CONF_LLM_HASS_API not in keys


def test_show_text_setting_is_removed() -> None:
    """Do not expose the former integration-owned display callback setting."""
    for provider in (PROVIDER_GEMINI, PROVIDER_OPENAI, PROVIDER_PERSONAPLEX):
        keys = [marker.schema for marker in _provider_schema(provider).schema]
        assert "show_text" not in keys


@pytest.mark.parametrize(
    ("model", "choices"),
    [
        (GEMINI_LIVE_1_MODEL, ["minimal", "low", "medium", "high"]),
        (GEMINI_4_LIVE_MODEL, ["minimal", "low", "medium", "high"]),
        ("gemini-3.8-live-extended-thinking", [DEFAULT_THINKING_LEVEL, "medium", "high"]),
        ("gemini-3.8-live", []),
        ("gemini-3.1-flash-live-preview", []),
    ],
)
def test_thinking_levels_and_defaults_for_each_model(model, choices) -> None:
    schema = _provider_schema(PROVIDER_GEMINI, {CONF_MODEL: model, CONF_API_KEY: "key"})
    keys = {marker.schema for marker in schema.schema}
    assert (CONF_THINKING_LEVEL in keys) is bool(choices)
    if choices:
        assert _validator(schema, CONF_THINKING_LEVEL).config["options"] == choices
        assert schema({})[CONF_THINKING_LEVEL] == choices[0]


def _thinking_options_flow(monkeypatch, model):
    entry = SimpleNamespace(
        data={
            CONF_API_KEY: "key",
            CONF_MODEL: model,
            CONF_THINKING_LEVEL: "high",
        },
        options={},
    )
    monkeypatch.setattr(GeminiLiveOptionsFlowHandler, "config_entry", entry)
    monkeypatch.setattr("gemini_live.config_flow.llm.async_get_apis", lambda _hass: [])
    flow = GeminiLiveOptionsFlowHandler()
    flow.hass = SimpleNamespace()
    flow.flow_id = "test"
    flow.handler = "test-entry"
    return flow


@pytest.mark.parametrize(
    "source,target",
    [
        (GEMINI_4_LIVE_MODEL, GEMINI_LIVE_1_MODEL),
        (GEMINI_LIVE_1_MODEL, GEMINI_4_LIVE_MODEL),
    ],
)
async def test_switching_minimal_thinking_models_preserves_level(
    monkeypatch, source, target
) -> None:
    flow = _thinking_options_flow(monkeypatch, source)
    form = await flow.async_step_model()
    result = await flow.async_step_model(form["data_schema"]({CONF_MODEL: target}))
    assert result["data"][CONF_MODEL] == target
    assert result["data"][CONF_THINKING_LEVEL] == "high"


async def test_switching_thinking_models_uses_the_new_models_default(monkeypatch) -> None:
    flow = _thinking_options_flow(monkeypatch, "gemini-3.8-live-extended-thinking")
    form = await flow.async_step_model()
    assert form["data_schema"]({})[CONF_THINKING_LEVEL] == "high"
    form = await flow.async_step_model(
        form["data_schema"]({CONF_MODEL: GEMINI_4_LIVE_MODEL})
    )
    assert form["data_schema"]({})[CONF_THINKING_LEVEL] == "minimal"

    form = await flow.async_step_model(
        form["data_schema"]({CONF_MODEL: "gemini-3.8-live-extended-thinking"})
    )
    assert form["data_schema"]({})[CONF_THINKING_LEVEL] == DEFAULT_THINKING_LEVEL

    result = await flow.async_step_model(
        form["data_schema"]({CONF_THINKING_LEVEL: "medium"})
    )
    assert result["data"][CONF_THINKING_LEVEL] == "medium"


def test_model_change_refreshes_before_model_specific_settings() -> None:
    extended = {CONF_MODEL: "gemini-3.8-live-extended-thinking"}
    assert _needs_model_specific_refresh(extended)

    extended[CONF_THINKING_LEVEL] = "medium"
    extended[CONF_SPEECH_LANGUAGE] = ""
    assert not _needs_model_specific_refresh(extended)

    native_audio = {CONF_MODEL: "gemini-2.5-flash-native-audio-preview-12-2025"}
    assert _needs_model_specific_refresh(native_audio)

    native_audio[CONF_AFFECTIVE_DIALOG] = True
    assert not _needs_model_specific_refresh(native_audio)


@pytest.mark.asyncio
async def test_gemini_extended_picker_refreshes_when_speech_locale_changes(
    monkeypatch,
) -> None:
    fetch_voices = AsyncMock(
        return_value=[
            GeminiVoice("en-gb-storyteller", "Storyteller", "en-GB"),
            GeminiVoice("en-us-advisor", "Advisor", "en-US"),
            GeminiVoice("fr-fr-narrator", "Narrator", "fr-FR"),
        ]
    )
    monkeypatch.setattr("gemini_live.config_flow.async_list_gemini_voices", fetch_voices)
    monkeypatch.setattr("gemini_live.config_flow.llm.async_get_apis", lambda _hass: [])
    flow = GeminiLiveConfigFlow()
    flow.hass = SimpleNamespace()
    flow.context = {"source": "user"}
    flow.flow_id = "test"
    flow.handler = "gemini_live"
    initial = await flow.async_step_provider(provider=PROVIDER_GEMINI)
    settings = initial["data_schema"](
        {CONF_API_KEY: "key", CONF_MODEL: GEMINI_4_LIVE_MODEL, CONF_VOICE: "Puck"}
    )
    form = await flow.async_step_provider(settings)
    fetch_voices.assert_not_awaited()
    settings = form["data_schema"](
        {CONF_USE_EXTENDED_VOICES: True, CONF_SPEECH_LANGUAGE: "en-GB"}
    )
    form = await flow.async_step_provider(settings)
    voice_selector = _validator(form["data_schema"], CONF_VOICE)
    assert [option["value"] for option in voice_selector.config["options"]] == [
        "en-gb-storyteller"
    ]
    language_selector = _validator(form["data_schema"], CONF_SPEECH_LANGUAGE)
    assert language_selector.config["mode"] == "dropdown"
    assert language_selector("fr-FR") == "fr-FR"
    with pytest.raises(vol.Invalid):
        language_selector("invalid-region")
    with pytest.raises(vol.Invalid):
        voice_selector("en-us-advisor")

    settings = form["data_schema"](
        {CONF_VOICE: "en-gb-storyteller", CONF_SPEECH_LANGUAGE: "en"}
    )
    form = await flow.async_step_provider(settings)
    voice_selector = _validator(form["data_schema"], CONF_VOICE)
    assert {option["value"] for option in voice_selector.config["options"]} == {
        "en-gb-storyteller",
        "en-us-advisor",
    }
    fetch_voices.assert_awaited_once_with(flow.hass, "key")

    no_match = await flow.async_step_provider(
        form["data_schema"]({CONF_SPEECH_LANGUAGE: "en-AU"})
    )
    assert no_match["errors"] == {"base": "gemini_no_voices"}
    assert CONF_VOICE not in {field.schema for field in no_match["data_schema"].schema}

    default_language = _validator(
        no_match["data_schema"], CONF_SPEECH_LANGUAGE
    ).config["options"][0]
    assert default_language["label"] == "Use Home Assistant language"
    form = await flow.async_step_provider(
        no_match["data_schema"]({CONF_SPEECH_LANGUAGE: default_language["value"]})
    )
    settings = form["data_schema"]({CONF_VOICE: "fr-fr-narrator"})
    result = await flow.async_step_provider(settings)
    assert result["data"][CONF_VOICE] == "fr-fr-narrator"
    assert result["data"][CONF_SPEECH_LANGUAGE] == ""


@pytest.mark.asyncio
async def test_options_can_reset_a_saved_speech_locale(monkeypatch) -> None:
    entry = SimpleNamespace(
        data={
            CONF_API_KEY: "key",
            CONF_MODEL: "gemini-3.8-live",
            CONF_SPEECH_LANGUAGE: "fr-CA",
        },
        options={},
    )
    monkeypatch.setattr(GeminiLiveOptionsFlowHandler, "config_entry", entry)
    monkeypatch.setattr("gemini_live.config_flow.llm.async_get_apis", lambda _hass: [])
    flow = GeminiLiveOptionsFlowHandler()
    flow.hass = SimpleNamespace()
    flow.flow_id = "test"
    flow.handler = "test-entry"
    form = await flow.async_step_model()
    schema = form["data_schema"]
    assert schema({})[CONF_SPEECH_LANGUAGE] == "fr-CA"

    default_language = _validator(schema, CONF_SPEECH_LANGUAGE).config["options"][0]
    result = await flow.async_step_model(
        schema({CONF_SPEECH_LANGUAGE: default_language["value"]})
    )
    assert {**entry.data, **result["data"]}[CONF_SPEECH_LANGUAGE] == ""


def test_unsupported_model_settings_are_removed() -> None:
    result = _strip_unsupported_settings(
        {
            CONF_MODEL: "gemini-3.1-flash-live-preview",
            CONF_AFFECTIVE_DIALOG: True,
            CONF_THINKING_LEVEL: "high",
        }
    )

    assert CONF_AFFECTIVE_DIALOG not in result
    assert CONF_THINKING_LEVEL not in result


async def test_gpt_live_options_save_shared_thinking_level(monkeypatch):
    entry = SimpleNamespace(
        data={"provider": PROVIDER_OPENAI_LIVE, "api_key": "key"}, options={},
    )
    monkeypatch.setattr(GeminiLiveOptionsFlowHandler, "config_entry", entry)
    monkeypatch.setattr("gemini_live.config_flow.llm.async_get_apis", lambda _hass: [])
    flow = GeminiLiveOptionsFlowHandler()
    flow.hass = SimpleNamespace()
    flow.flow_id = "test"
    flow.handler = "test-entry"
    form = await flow.async_step_model()
    schema = form["data_schema"]
    assert schema({})[CONF_THINKING_LEVEL] == ""
    saved = await flow.async_step_model(schema({CONF_THINKING_LEVEL: "xhigh"}))
    assert saved["data"][CONF_THINKING_LEVEL] == "xhigh"


def test_schema_shows_barge_in_for_both_providers(monkeypatch) -> None:
    monkeypatch.setattr(
        "gemini_live.config_flow.supports_tts_interruption", lambda: True
    )
    for provider in (PROVIDER_GEMINI, PROVIDER_OPENAI):
        schema = _provider_schema(provider)
        keys = [marker.schema for marker in schema.schema]
        assert CONF_SUPPORT_BARGE_IN in keys


def test_barge_in_hidden_when_core_lacks_interruption_support(
    monkeypatch,
) -> None:
    """Hide the barge-in option entirely when Core cannot interrupt TTS."""
    monkeypatch.setattr(
        "gemini_live.config_flow.supports_tts_interruption", lambda: False
    )

    for provider in (PROVIDER_GEMINI, PROVIDER_OPENAI):
        schema = _provider_schema(provider)
        keys = [marker.schema for marker in schema.schema]
        assert CONF_SUPPORT_BARGE_IN not in keys

        result = schema(
            {
                CONF_API_KEY: "key",
                CONF_MODEL: _available_models(schema)[0],
                CONF_VOICE: _VALID_VOICE[provider],
            }
        )
        assert CONF_SUPPORT_BARGE_IN not in result


def test_barge_in_setting_stripped_without_core_interruption_support(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "gemini_live.config_flow.supports_tts_interruption", lambda: False
    )

    result = _strip_unsupported_settings(
        {
            CONF_MODEL: "gemini-3.8-live",
            CONF_SUPPORT_BARGE_IN: True,
        }
    )

    assert CONF_SUPPORT_BARGE_IN not in result


def test_barge_in_defaults_to_false(monkeypatch) -> None:
    monkeypatch.setattr(
        "gemini_live.config_flow.supports_tts_interruption", lambda: True
    )
    for provider in (PROVIDER_GEMINI, PROVIDER_OPENAI):
        schema = _provider_schema(provider)

        result = schema(
            {
                CONF_API_KEY: "key",
                CONF_MODEL: _available_models(schema)[0],
                CONF_VOICE: _VALID_VOICE[provider],
            }
        )

        assert result[CONF_SUPPORT_BARGE_IN] is DEFAULT_SUPPORT_BARGE_IN
        assert DEFAULT_SUPPORT_BARGE_IN is False


def test_barge_in_setting_persists_through_reconfigure(monkeypatch) -> None:
    monkeypatch.setattr(
        "gemini_live.config_flow.supports_tts_interruption", lambda: True
    )
    for provider in (PROVIDER_GEMINI, PROVIDER_OPENAI):
        schema = _provider_schema(provider, {CONF_SUPPORT_BARGE_IN: True})

        result = schema(
            {
                CONF_API_KEY: "key",
                CONF_MODEL: _available_models(schema)[0],
                CONF_VOICE: _VALID_VOICE[provider],
            }
        )

        assert result[CONF_SUPPORT_BARGE_IN] is True


def test_affective_dialog_only_shown_for_supported_models() -> None:
    for config, expected in (
        ({CONF_MODEL: "gemini-2.5-flash-native-audio-preview-12-2025"}, True),
        ({CONF_MODEL: "gemini-3.8-live"}, False),
        ({CONF_MODEL: "gemini-3.8-live-extended-thinking"}, False),
        ({CONF_MODEL: "gemini-3.1-flash-live-preview"}, False),
        ({}, False),
    ):
        schema = _provider_schema(PROVIDER_GEMINI, config)
        keys = [marker.schema for marker in schema.schema]
        assert (CONF_AFFECTIVE_DIALOG in keys) is expected

    schema = _provider_schema(PROVIDER_OPENAI, {CONF_MODEL: "gpt-realtime-2.1"})
    keys = [marker.schema for marker in schema.schema]
    assert CONF_AFFECTIVE_DIALOG not in keys


def test_affective_dialog_defaults_to_false() -> None:
    model = "gemini-2.5-flash-native-audio-preview-12-2025"
    schema = _provider_schema(PROVIDER_GEMINI, {CONF_MODEL: model})

    result = schema(
        {
            CONF_API_KEY: "key",
            CONF_MODEL: model,
            CONF_VOICE: _VALID_VOICE[PROVIDER_GEMINI],
        }
    )

    assert result[CONF_AFFECTIVE_DIALOG] is DEFAULT_AFFECTIVE_DIALOG
    assert DEFAULT_AFFECTIVE_DIALOG is False


def test_affective_dialog_setting_persists_through_reconfigure() -> None:
    model = "gemini-2.5-flash-native-audio-preview-12-2025"
    schema = _provider_schema(
        PROVIDER_GEMINI,
        {CONF_MODEL: model, CONF_AFFECTIVE_DIALOG: True},
    )

    result = schema(
        {
            CONF_API_KEY: "key",
            CONF_MODEL: model,
            CONF_VOICE: _VALID_VOICE[PROVIDER_GEMINI],
        }
    )

    assert result[CONF_AFFECTIVE_DIALOG] is True

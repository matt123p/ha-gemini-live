"""Config flow for live voice-model providers."""

from collections.abc import Callable
import logging
import re
from typing import Any

import voluptuous as vol
from homeassistant import config_entries
from homeassistant.const import CONF_LLM_HASS_API
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers import llm, selector
from homeassistant.helpers.aiohttp_client import async_get_clientsession

from .compat import supports_tts_interruption
from .const import (
    AVAILABLE_MODELS,
    AVAILABLE_VOICES,
    AVAILABLE_VOICES_INFO,
    CONF_AFFECTIVE_DIALOG,
    CONF_API_KEY,
    CONF_ENABLE_ANNOUNCEMENTS,
    CONF_AWS_ACCESS_KEY_ID,
    CONF_AWS_REGION,
    CONF_AWS_SECRET_ACCESS_KEY,
    CONF_AWS_SESSION_TOKEN,
    CONF_BACKEND_INSTRUCTIONS,
    CONF_BACKEND_MODEL,
    CONF_CONTEXT_EXPIRY,
    CONF_DETAILED_LOGGING,
    CONF_ELEVENLABS_AGENT_ID,
    CONF_ENCOURAGE_WEB_SEARCH,
    CONF_ENABLE_SOUND_RESPONSES,
    CONF_FOLLOW_UP_ONLY_AFTER_QUESTION,
    CONF_FOLLOW_UP_SENSITIVITY,
    CONF_FOLLOW_UP_TIMEOUT,
    CONF_KEEP_SESSION_DURING_PLAYBACK,
    CONF_MODEL,
    CONF_PROVIDER,
    CONF_FIRST_REPLY_TIMEOUT,
    CONF_REPLY_PAUSE,
    CONF_RESPONSE_TIMEOUT,
    CONF_SEARCH_GROUNDING,
    CONF_SPEECH_EAGERNESS,
    CONF_SPEECH_LANGUAGE,
    CONF_SUPPORT_BARGE_IN,
    CONF_SYSTEM_INSTRUCTION,
    CONF_THINKING_LEVEL,
    CONF_TRANSCRIBE,
    CONF_TRANSCRIBE_GEMINI,
    CONF_TRANSCRIBE_GPT,
    CONF_TRANSCRIBE_NOVA,
    CONF_USE_EXTENDED_VOICES,
    CONF_VOICE,
    CONF_WEB_SEARCH,
    DEFAULT_AFFECTIVE_DIALOG,
    DEFAULT_ENCOURAGE_WEB_SEARCH,
    DEFAULT_ENABLE_SOUND_RESPONSES,
    DEFAULT_FOLLOW_UP_ONLY_AFTER_QUESTION,
    DEFAULT_FOLLOW_UP_SENSITIVITY,
    DEFAULT_MODEL,
    DEFAULT_RESPONSE_TIMEOUT,
    OPENAI_LIVE_FIRST_REPLY_TIMEOUT,
    OPENAI_LIVE_REPLY_PAUSE,
    DEFAULT_SEARCH_GROUNDING,
    DEFAULT_SUPPORT_BARGE_IN,
    DEFAULT_THINKING_LEVEL,
    DEFAULT_TRANSCRIBE_GEMINI,
    DEFAULT_TRANSCRIBE_GPT,
    DEFAULT_VOICE,
    DOMAIN,
    EXTENDED_VOICES_MODELS,
    MINIMAL_THINKING_LEVEL,
    MINIMAL_THINKING_MODELS,
    NOVA_AVAILABLE_MODELS,
    NOVA_AVAILABLE_VOICES,
    NOVA_DEFAULT_MODEL,
    NOVA_DEFAULT_VOICE,
    NOVA_REGIONS,
    OPENAI_AVAILABLE_MODELS,
    OPENAI_AVAILABLE_VOICES_INFO,
    OPENAI_DEFAULT_MODEL,
    OPENAI_DEFAULT_VOICE,
    DEFAULT_KEEP_SESSION_DURING_PLAYBACK,
    OPENAI_LIVE_BACKEND_MODEL,
    OPENAI_LIVE_CONTEXT_EXPIRY,
    OPENAI_LIVE_FOLLOW_UP_TIMEOUT,
    OPENAI_LIVE_MODEL,
    OPENAI_LIVE_VOICES,
    PERSONAPLEX_AVAILABLE_MODELS,
    PERSONAPLEX_AVAILABLE_VOICES_INFO,
    PERSONAPLEX_DEFAULT_MODEL,
    PERSONAPLEX_DEFAULT_VOICE,
    MAX_RESPONSE_TIMEOUT,
    MIN_RESPONSE_TIMEOUT,
    PROVIDER_QWEN,
    PROVIDER_QWEN_CN,
    PROVIDER_ELEVENLABS,
    CONF_TRANSCRIBE_ELEVENLABS,
    ELEVENLABS_AVAILABLE_MODELS,
    ELEVENLABS_DEFAULT_MODEL,
    ELEVENLABS_DEFAULT_VOICE,
    QWEN_AVAILABLE_MODELS,
    QWEN_DEFAULT_MODEL,
    CONF_TRANSCRIBE_QWEN,
    QWEN_AVAILABLE_VOICES,
    QWEN_DEFAULT_VOICE,
    PROVIDER_GEMINI,
    PROVIDER_OPENAI,
    PROVIDER_OPENAI_LIVE,
    PROVIDER_NOVA,
    PROVIDER_PERSONAPLEX,
    SPEECH_LANGUAGE_MODELS,
    SUPPORTED_LANGUAGES,
    THINKING_LEVELS,
    THINKING_LEVELS_WITH_MINIMAL,
    supports_affective_dialog,
    supports_thinking_level,
)
from .elevenlabs import (
    ElevenLabsAgentsError,
    agent_language,
    async_create_agent,
    async_list_voices,
    async_update_agent,
)
from .gemini import GeminiVoice, async_list_gemini_voices
from .meter import LIMITS, PERIODS, PRICE_KEYS, USAGE_OPTIONS

_LOGGER = logging.getLogger(__name__)
_SPEECH_LANGUAGE_TAG = re.compile(r"[a-zA-Z]{2,8}(?:-[a-zA-Z0-9]{1,8})*")
_GEMINI_DEFAULT_LANGUAGE = "_default"
_GEMINI_SPEECH_LOCALES = {
    *SUPPORTED_LANGUAGES,
    "pt-BR",
    "pt-PT",
    "zh-Hans",
    "zh-Hant",
}

PROVIDER_SELECTOR = selector.SelectSelector(
    selector.SelectSelectorConfig(
        options=[
            selector.SelectOptionDict(value=PROVIDER_GEMINI, label="Google Gemini"),
            selector.SelectOptionDict(value=PROVIDER_OPENAI, label="OpenAI GPT Realtime"),
            selector.SelectOptionDict(value=PROVIDER_OPENAI_LIVE, label="OpenAI GPT Live"),
            selector.SelectOptionDict(value=PROVIDER_QWEN, label="QwenCloud"),
            selector.SelectOptionDict(value=PROVIDER_QWEN_CN, label="Qwen China"),
            selector.SelectOptionDict(value=PROVIDER_NOVA, label="Amazon Nova (Bedrock)"),
            selector.SelectOptionDict(
                value=PROVIDER_ELEVENLABS, label="ElevenLabs Agents"
            ),
            selector.SelectOptionDict(
                value=PROVIDER_PERSONAPLEX, label="fal.ai PersonaPlex"
            ),
        ],
        mode=selector.SelectSelectorMode.DROPDOWN,
    )
)


def _model_selector(
    models: list[str], *, custom_value: bool = False
) -> selector.SelectSelector:
    """Return a compact dropdown for a provider's model choices."""
    return selector.SelectSelector(
        selector.SelectSelectorConfig(
            options=models,
            mode=selector.SelectSelectorMode.DROPDOWN,
            custom_value=custom_value,
        )
    )


def _elevenlabs_voice_selector(
    voices: list[tuple[str, str]],
) -> selector.SelectSelector:
    """Return the account's ElevenLabs voices, allowing any voice ID."""
    return selector.SelectSelector(
        selector.SelectSelectorConfig(
            options=[
                selector.SelectOptionDict(value=voice_id, label=name)
                for voice_id, name in voices
            ],
            mode=selector.SelectSelectorMode.DROPDOWN,
            custom_value=True,
        )
    )


async def _async_elevenlabs_voices(
    hass: HomeAssistant, api_key: str
) -> list[tuple[str, str]] | None:
    """Return the account's voices, or None when the key is not accepted."""
    try:
        return await async_list_voices(async_get_clientsession(hass), api_key)
    except ElevenLabsAgentsError:
        return None


async def _async_elevenlabs_agent(
    hass: HomeAssistant, api_key: str, agent_id: str | None, title: str
) -> str:
    """Repair the integration's agent, or create it when it is missing."""
    http_session = async_get_clientsession(hass)
    language = agent_language(hass.config.language)
    if agent_id:
        try:
            await async_update_agent(http_session, api_key, agent_id, language)
        except ElevenLabsAgentsError as exc:
            # Only a missing agent gets replaced: deleted in the dashboard, or
            # the API key now names another account. Other errors must not
            # leave a second agent behind.
            if exc.status != 404:
                raise
        else:
            return agent_id
    return await async_create_agent(
        http_session, api_key, f"Home Assistant ({title})", language
    )


GEMINI_VOICE_SELECTOR = selector.SelectSelector(
    selector.SelectSelectorConfig(
        options=[
            selector.SelectOptionDict(
                value=name,
                label=f"{name} - {gender}, {description}",
            )
            for name, gender, description in AVAILABLE_VOICES_INFO
        ],
        mode=selector.SelectSelectorMode.DROPDOWN,
    )
)

OPENAI_VOICE_SELECTOR = selector.SelectSelector(
    selector.SelectSelectorConfig(
        options=[
            selector.SelectOptionDict(value=name, label=f"{name} - {description}")
            for name, description in OPENAI_AVAILABLE_VOICES_INFO
        ],
        mode=selector.SelectSelectorMode.DROPDOWN,
    )
)

PERSONAPLEX_VOICE_SELECTOR = selector.SelectSelector(
    selector.SelectSelectorConfig(
        options=[
            selector.SelectOptionDict(value=name, label=f"{name} - {description}")
            for name, description in PERSONAPLEX_AVAILABLE_VOICES_INFO
        ],
        mode=selector.SelectSelectorMode.DROPDOWN,
    )
)


def _provider(config: dict[str, Any]) -> str:
    """Return the configured provider, defaulting legacy entries to Gemini."""
    return config.get(CONF_PROVIDER, PROVIDER_GEMINI)


def _provider_schema(
    provider: str,
    config: dict[str, Any] | None = None,
    hass: HomeAssistant | None = None,
    voices: list[tuple[str, str]] | None = None,
    *,
    gemini_voices: list[GeminiVoice] | None = None,
    gemini_voice_catalog: list[GeminiVoice] | None = None,
) -> vol.Schema:
    """Build a provider-specific setup/options schema.

    ElevenLabs voices are account-specific, so its voice field is only shown
    once ``voices`` were fetched with the entered API key.
    """
    current = config or {}
    is_gemini = provider == PROVIDER_GEMINI
    is_nova = provider == PROVIDER_NOVA
    is_elevenlabs = provider == PROVIDER_ELEVENLABS
    is_qwen = provider in (PROVIDER_QWEN, PROVIDER_QWEN_CN)
    is_openai = provider == PROVIDER_OPENAI
    is_openai_live = provider == PROVIDER_OPENAI_LIVE
    is_personaplex = provider == PROVIDER_PERSONAPLEX
    models = (
        QWEN_AVAILABLE_MODELS
        if is_qwen
        else PERSONAPLEX_AVAILABLE_MODELS
        if is_personaplex
        else OPENAI_AVAILABLE_MODELS
        if is_openai
        else AVAILABLE_MODELS
    )
    default_model = (
        QWEN_DEFAULT_MODEL
        if is_qwen
        else PERSONAPLEX_DEFAULT_MODEL
        if is_personaplex
        else OPENAI_DEFAULT_MODEL
        if is_openai
        else DEFAULT_MODEL
    )
    default_voice = (
        PERSONAPLEX_DEFAULT_VOICE
        if is_personaplex
        else OPENAI_DEFAULT_VOICE
        if is_openai
        else DEFAULT_VOICE
    )
    voice_selector = (
        PERSONAPLEX_VOICE_SELECTOR
        if is_personaplex
        else OPENAI_VOICE_SELECTOR
        if is_openai
        else GEMINI_VOICE_SELECTOR
    )
    if is_qwen:
        default_voice = QWEN_DEFAULT_VOICE
        voice_selector = _model_selector(QWEN_AVAILABLE_VOICES)
    if is_openai_live:
        models = [OPENAI_LIVE_MODEL]
        default_model = OPENAI_LIVE_MODEL
        default_voice = OPENAI_DEFAULT_VOICE
        voice_selector = _model_selector(list(OPENAI_LIVE_VOICES), custom_value=True)
    if is_elevenlabs:
        models = ELEVENLABS_AVAILABLE_MODELS
        default_model = ELEVENLABS_DEFAULT_MODEL
        default_voice = ELEVENLABS_DEFAULT_VOICE
        voice_selector = _elevenlabs_voice_selector(voices or [])
    if is_nova:
        models = NOVA_AVAILABLE_MODELS
        default_model = NOVA_DEFAULT_MODEL
        default_voice = NOVA_DEFAULT_VOICE
        voice_selector = selector.SelectSelector(
            selector.SelectSelectorConfig(
                options=[
                    selector.SelectOptionDict(value=voice, label=f"{voice} — {locale}")
                    for voice, locale in NOVA_AVAILABLE_VOICES.items()
                ],
                mode=selector.SelectSelectorMode.DROPDOWN,
            )
        )
    transcribe_key = (
        CONF_TRANSCRIBE_ELEVENLABS
        if is_elevenlabs
        else CONF_TRANSCRIBE_QWEN
        if is_qwen
        else CONF_TRANSCRIBE_GPT
        if is_openai
        else CONF_TRANSCRIBE
        if is_openai_live
        else CONF_TRANSCRIBE_NOVA
        if is_nova
        else CONF_TRANSCRIBE_GEMINI
    )
    default_transcribe = (
        DEFAULT_TRANSCRIBE_GPT if is_openai else DEFAULT_TRANSCRIBE_GEMINI
    )

    fields: dict[vol.Marker, Any] = {}
    if is_nova:
        for key in (CONF_AWS_ACCESS_KEY_ID, CONF_AWS_SECRET_ACCESS_KEY):
            field = vol.Required(key, default=current[key]) if key in current else vol.Required(key)
            fields[field] = selector.TextSelector(
                selector.TextSelectorConfig(
                    type=selector.TextSelectorType.PASSWORD
                    if key == CONF_AWS_SECRET_ACCESS_KEY
                    else selector.TextSelectorType.TEXT
                )
            )
        fields[
            vol.Optional(
                CONF_AWS_SESSION_TOKEN,
                default="",
                description={"suggested_value": current.get(CONF_AWS_SESSION_TOKEN, "")},
            )
        ] = selector.TextSelector(
            selector.TextSelectorConfig(type=selector.TextSelectorType.PASSWORD)
        )
        fields[
            vol.Required(CONF_AWS_REGION, default=current.get(CONF_AWS_REGION, NOVA_REGIONS[0]))
        ] = _model_selector(NOVA_REGIONS)
    else:
        api_key_field = (
            vol.Required(CONF_API_KEY, default=current[CONF_API_KEY])
            if CONF_API_KEY in current
            else vol.Required(CONF_API_KEY)
        )
        fields[api_key_field] = str
    fields[
        vol.Required(CONF_MODEL, default=current.get(CONF_MODEL, default_model))
    ] = _model_selector(models, custom_value=is_elevenlabs)
    model = current.get(CONF_MODEL, default_model)
    if is_gemini and model in SPEECH_LANGUAGE_MODELS:
        language = current.get(CONF_SPEECH_LANGUAGE, "")
        locales = _GEMINI_SPEECH_LOCALES | {
            voice.language for voice in gemini_voice_catalog or [] if voice.language
        }
        if language:
            locales.add(language)
        fields[
            vol.Required(
                CONF_SPEECH_LANGUAGE, default=language or _GEMINI_DEFAULT_LANGUAGE
            )
        ] = selector.SelectSelector(
            selector.SelectSelectorConfig(
                options=[
                    selector.SelectOptionDict(
                        value=_GEMINI_DEFAULT_LANGUAGE, label="Use Gemini's default"
                    ),
                    *(
                        selector.SelectOptionDict(value=locale, label=locale)
                        for locale in sorted(locales)
                    ),
                ],
                mode=selector.SelectSelectorMode.DROPDOWN,
            )
        )
    if is_gemini and model in EXTENDED_VOICES_MODELS:
        fields[
            vol.Optional(
                CONF_USE_EXTENDED_VOICES,
                default=current.get(CONF_USE_EXTENDED_VOICES, False),
            )
        ] = selector.BooleanSelector()
    if (
        is_gemini
        and model in EXTENDED_VOICES_MODELS
        and current.get(CONF_USE_EXTENDED_VOICES)
    ):
        if gemini_voices:
            voice_ids = {voice.id for voice in gemini_voices}
            selected_voice = current.get(CONF_VOICE)
            voice_field = (
                vol.Required(CONF_VOICE, default=selected_voice)
                if selected_voice in voice_ids
                else vol.Required(CONF_VOICE)
            )
            fields[voice_field] = selector.SelectSelector(
                selector.SelectSelectorConfig(
                    options=[
                        selector.SelectOptionDict(
                            value=voice.id,
                            label=(
                                f"{voice.name} ({voice.id})"
                                if voice.name != voice.id
                                else voice.id
                            ),
                        )
                        for voice in gemini_voices
                    ],
                    mode=selector.SelectSelectorMode.DROPDOWN,
                )
            )
    elif not is_elevenlabs or voices is not None:
        selected_voice = current.get(CONF_VOICE, default_voice)
        if is_gemini and selected_voice not in AVAILABLE_VOICES:
            selected_voice = default_voice
        fields[vol.Required(CONF_VOICE, default=selected_voice)] = voice_selector
    fields |= {
        vol.Optional(
            CONF_SYSTEM_INSTRUCTION,
            description={"suggested_value": current.get(CONF_SYSTEM_INSTRUCTION, "")},
        ): selector.TextSelector(selector.TextSelectorConfig(multiline=True)),
        vol.Optional(
            CONF_DETAILED_LOGGING,
            default=current.get(CONF_DETAILED_LOGGING, False),
        ): selector.BooleanSelector(),
        vol.Optional(
            transcribe_key,
            default=current.get(transcribe_key, default_transcribe),
        ): selector.BooleanSelector(),
        vol.Optional(
            CONF_RESPONSE_TIMEOUT,
            default=current.get(CONF_RESPONSE_TIMEOUT, DEFAULT_RESPONSE_TIMEOUT),
        ): selector.NumberSelector(
            selector.NumberSelectorConfig(
                min=MIN_RESPONSE_TIMEOUT,
                max=MAX_RESPONSE_TIMEOUT,
                step=1,
                mode=selector.NumberSelectorMode.BOX,
                unit_of_measurement="seconds",
            )
        ),
        vol.Optional(
            CONF_FOLLOW_UP_SENSITIVITY,
            default=current.get(CONF_FOLLOW_UP_SENSITIVITY, DEFAULT_FOLLOW_UP_SENSITIVITY),
        ): selector.SelectSelector(
            selector.SelectSelectorConfig(
                options=[
                    selector.SelectOptionDict(value=value, label=value.title())
                    for value in ("high", "normal", "low", "off")
                ],
                mode=selector.SelectSelectorMode.DROPDOWN,
            )
        ),
    }
    if not is_personaplex and not is_openai_live:
        fields[
            vol.Optional(
                CONF_ENABLE_SOUND_RESPONSES,
                default=current.get(
                    CONF_ENABLE_SOUND_RESPONSES, DEFAULT_ENABLE_SOUND_RESPONSES
                ),
            )
        ] = selector.BooleanSelector()
    if not is_personaplex:
        fields[
            vol.Optional(
                CONF_FOLLOW_UP_ONLY_AFTER_QUESTION,
                default=current.get(
                    CONF_FOLLOW_UP_ONLY_AFTER_QUESTION,
                    DEFAULT_FOLLOW_UP_ONLY_AFTER_QUESTION,
                ),
            )
        ] = selector.BooleanSelector()
    if hass is not None and not is_personaplex:
        apis = [
            selector.SelectOptionDict(value=api.id, label=api.name)
            for api in llm.async_get_apis(hass)
        ]
        known_api_ids = {api["value"] for api in apis}
        selected_apis = current.get(CONF_LLM_HASS_API, [llm.LLM_API_ASSIST])
        if isinstance(selected_apis, str):
            selected_apis = [selected_apis]
        selected_apis = [api_id for api_id in selected_apis if api_id in known_api_ids]
        fields[
            vol.Optional(
                CONF_LLM_HASS_API,
                default=selected_apis,
                description={"suggested_value": selected_apis},
            )
        ] = selector.SelectSelector(
            selector.SelectSelectorConfig(options=apis, multiple=True)
        )
    if provider == PROVIDER_GEMINI:
        # All Gemini Live models offered by this integration support Google's
        # server-side Search grounding tool. It is a separate, opt-in
        # preference from the former Assist search-tool prompt hint.
        fields[
            vol.Optional(
                CONF_SEARCH_GROUNDING,
                default=current.get(
                    CONF_SEARCH_GROUNDING,
                    DEFAULT_SEARCH_GROUNDING,
                ),
            )
        ] = selector.BooleanSelector()
    elif is_openai:
        fields[
            vol.Optional(
                CONF_ENCOURAGE_WEB_SEARCH,
                default=current.get(
                    CONF_ENCOURAGE_WEB_SEARCH,
                    DEFAULT_ENCOURAGE_WEB_SEARCH,
                ),
            )
        ] = selector.BooleanSelector()
    if is_gemini:
        fields[
            vol.Optional(
                CONF_ENABLE_ANNOUNCEMENTS,
                default=current.get(CONF_ENABLE_ANNOUNCEMENTS, False),
            )
        ] = selector.BooleanSelector()
    if is_openai_live:
        fields |= {
            vol.Required(
                CONF_BACKEND_MODEL,
                default=current.get(CONF_BACKEND_MODEL, OPENAI_LIVE_BACKEND_MODEL),
            ): str,
            vol.Optional(
                CONF_BACKEND_INSTRUCTIONS,
                default=current.get(CONF_BACKEND_INSTRUCTIONS, ""),
            ): selector.TextSelector(selector.TextSelectorConfig(multiline=True)),
            vol.Optional(
                CONF_THINKING_LEVEL,
                default=current.get(CONF_THINKING_LEVEL, ""),
            ): selector.SelectSelector(selector.SelectSelectorConfig(options=[
                selector.SelectOptionDict(value="", label="Use backend model default"),
                *(
                    selector.SelectOptionDict(value=effort, label=effort.title())
                    for effort in ("none", "minimal", "low", "medium", "high", "xhigh")
                ),
            ])),
            vol.Optional(
                CONF_SPEECH_EAGERNESS,
                default=current.get(CONF_SPEECH_EAGERNESS, "medium"),
            ): _model_selector(["low", "medium", "high"]),
            vol.Optional(
                CONF_WEB_SEARCH, default=current.get(CONF_WEB_SEARCH, False)
            ): selector.BooleanSelector(),
            vol.Optional(
                CONF_KEEP_SESSION_DURING_PLAYBACK,
                default=current.get(CONF_KEEP_SESSION_DURING_PLAYBACK, DEFAULT_KEEP_SESSION_DURING_PLAYBACK),
            ): selector.BooleanSelector(),
        }
        for key, default, minimum, maximum in (
            (CONF_FIRST_REPLY_TIMEOUT, OPENAI_LIVE_FIRST_REPLY_TIMEOUT, 1, MAX_RESPONSE_TIMEOUT),
            (CONF_REPLY_PAUSE, OPENAI_LIVE_REPLY_PAUSE, 1, 15),
            (CONF_FOLLOW_UP_TIMEOUT, OPENAI_LIVE_FOLLOW_UP_TIMEOUT, 0, 30),
            (CONF_CONTEXT_EXPIRY, OPENAI_LIVE_CONTEXT_EXPIRY, 0, 3600),
        ):
            fields[vol.Optional(key, default=current.get(key, default))] = (
                selector.NumberSelector(selector.NumberSelectorConfig(
                    min=minimum, max=maximum, step=1,
                    mode=selector.NumberSelectorMode.BOX,
                    unit_of_measurement="seconds",
                ))
            )
    if not (is_personaplex or is_elevenlabs or is_openai_live) and supports_tts_interruption():
        # Barge-in needs Core's complete TTS interruption path. When the
        # installed Core cannot propagate interruptions, the setting cannot do
        # anything, so it is hidden entirely and never blocks setup.
        fields[
            vol.Optional(
                CONF_SUPPORT_BARGE_IN,
                default=current.get(
                    CONF_SUPPORT_BARGE_IN,
                    DEFAULT_SUPPORT_BARGE_IN,
                ),
            )
        ] = selector.BooleanSelector()
    # The affective-dialog switch is Gemini-specific and only rendered for
    # models that support it; Home Assistant config forms cannot render a
    # disabled field, so it is hidden instead.
    if (
        provider == PROVIDER_GEMINI
        and supports_affective_dialog(current.get(CONF_MODEL))
    ):
        fields[
            vol.Optional(
                CONF_AFFECTIVE_DIALOG,
                default=current.get(
                    CONF_AFFECTIVE_DIALOG,
                    DEFAULT_AFFECTIVE_DIALOG,
                ),
            )
        ] = selector.BooleanSelector()
    if is_gemini and supports_thinking_level(model):
        thinking_levels = THINKING_LEVELS
        thinking_level = current.get(CONF_THINKING_LEVEL, DEFAULT_THINKING_LEVEL)
        if model in MINIMAL_THINKING_MODELS:
            thinking_levels = THINKING_LEVELS_WITH_MINIMAL
            thinking_level = current.get(CONF_THINKING_LEVEL)
            if thinking_level not in thinking_levels:
                thinking_level = MINIMAL_THINKING_LEVEL
        fields[
            vol.Optional(CONF_THINKING_LEVEL, default=thinking_level)
        ] = _model_selector(thinking_levels)
    return vol.Schema(fields)


def _strip_unsupported_settings(user_input: dict[str, Any]) -> dict[str, Any]:
    """Drop settings the selected model or Core does not support."""
    if not supports_affective_dialog(user_input.get(CONF_MODEL)):
        user_input.pop(CONF_AFFECTIVE_DIALOG, None)
    if (
        _provider(user_input) != PROVIDER_OPENAI_LIVE
        and not supports_thinking_level(user_input.get(CONF_MODEL))
    ):
        user_input.pop(CONF_THINKING_LEVEL, None)
    if not supports_tts_interruption():
        user_input.pop(CONF_SUPPORT_BARGE_IN, None)
    if user_input.get(CONF_MODEL) in QWEN_AVAILABLE_MODELS:
        user_input.pop(CONF_SEARCH_GROUNDING, None)
        user_input.pop(CONF_ENCOURAGE_WEB_SEARCH, None)
    return user_input


def _needs_model_specific_refresh(user_input: dict[str, Any]) -> bool:
    """Return whether a newly selected model needs its settings form shown."""
    model = user_input.get(CONF_MODEL)
    return (
        (supports_thinking_level(model) and CONF_THINKING_LEVEL not in user_input)
        or (supports_affective_dialog(model) and CONF_AFFECTIVE_DIALOG not in user_input)
        or (model in SPEECH_LANGUAGE_MODELS and CONF_SPEECH_LANGUAGE not in user_input)
        or (model in EXTENDED_VOICES_MODELS and CONF_USE_EXTENDED_VOICES not in user_input)
    )


class _GeminiSpeechFlow:
    """Keep the optional voice catalog and the last displayed filter per flow."""

    hass: HomeAssistant
    _gemini_catalog_key: str | None = None
    _gemini_voice_catalog: list[GeminiVoice]
    _gemini_voice_filter: tuple[str, str] | None = None
    _displayed_model: str | None = None

    async def _async_gemini_form(
        self,
        step_id: str,
        user_input: dict[str, Any] | None,
        current: dict[str, Any],
    ) -> config_entries.ConfigFlowResult | None:
        """Refresh model settings and only accept a voice from the current picker."""
        settings = {**current} if user_input is None else {**user_input}
        model = settings.get(CONF_MODEL, DEFAULT_MODEL)
        if (
            self._displayed_model is not None
            and model != self._displayed_model
            and (model in MINIMAL_THINKING_MODELS)
            != (self._displayed_model in MINIMAL_THINKING_MODELS)
        ):
            settings.pop(CONF_THINKING_LEVEL, None)
        refresh = user_input is None or _needs_model_specific_refresh(settings)
        language = (
            settings.get(CONF_SPEECH_LANGUAGE, "").strip()
            if model in SPEECH_LANGUAGE_MODELS
            else ""
        )
        if language == _GEMINI_DEFAULT_LANGUAGE:
            language = ""
        extended = model in EXTENDED_VOICES_MODELS and settings.get(
            CONF_USE_EXTENDED_VOICES, False
        )
        settings[CONF_SPEECH_LANGUAGE] = language
        settings[CONF_USE_EXTENDED_VOICES] = extended
        errors: dict[str, str] = {}
        if language and not _SPEECH_LANGUAGE_TAG.fullmatch(language):
            errors[CONF_SPEECH_LANGUAGE] = "invalid_speech_language"

        voices = None
        catalog = None
        voice_filter = None
        if extended:
            api_key = settings[CONF_API_KEY]
            voice_filter = (api_key, language.casefold())
            if not errors:
                try:
                    if self._gemini_catalog_key != api_key:
                        self._gemini_voice_catalog = await async_list_gemini_voices(
                            self.hass, api_key
                        )
                        self._gemini_catalog_key = api_key
                except Exception as exc:
                    _LOGGER.debug(
                        "Could not load Gemini voices (%s)", type(exc).__name__
                    )
                    errors["base"] = "gemini_voice_catalog_unavailable"
                else:
                    catalog = self._gemini_voice_catalog
                    voices = [
                        voice
                        for voice in catalog
                        if voice.supports_language(language)
                    ]
                    if not voices:
                        errors["base"] = "gemini_no_voices"

        refresh = (
            refresh
            or voice_filter != self._gemini_voice_filter
            or (not extended and CONF_VOICE not in settings)
        )
        self._gemini_voice_filter = voice_filter if voices else None
        if (
            not refresh
            and voices
            and all(voice.id != settings.get(CONF_VOICE) for voice in voices)
        ):
            errors[CONF_VOICE] = "gemini_invalid_voice"
        if user_input is not None and not refresh and not errors:
            # Empty/false values override older settings stored in entry data.
            user_input[CONF_SPEECH_LANGUAGE] = language
            user_input[CONF_USE_EXTENDED_VOICES] = extended
            return None
        self._displayed_model = model
        return self.async_show_form(
            step_id=step_id,
            data_schema=_provider_schema(
                PROVIDER_GEMINI,
                settings,
                self.hass,
                gemini_voices=voices,
                gemini_voice_catalog=catalog,
            ),
            errors=errors,
            description_placeholders=(
                {"provider": "Google Gemini"} if step_id == "provider" else None
            ),
        )
        return None


async def _async_elevenlabs_step(
    flow: config_entries.ConfigFlow | config_entries.OptionsFlow,
    step_id: str,
    user_input: dict[str, Any] | None,
    current: dict[str, Any],
    title: str,
    finish: Callable[[dict[str, Any]], Any],
):
    """Run one ElevenLabs settings form: check the key, pick a voice, save.

    The first submission without a voice validates the API key and shows the
    form again with the account's voices. The final submission creates or
    repairs the dedicated agent before ``finish`` stores the settings.
    """
    hass = flow.hass
    errors: dict[str, str] = {}
    if user_input is None:
        voices = None
        if api_key := current.get(CONF_API_KEY):
            voices = await _async_elevenlabs_voices(hass, api_key)
        return _elevenlabs_form(flow, step_id, current, voices, errors)
    voices = await _async_elevenlabs_voices(hass, user_input[CONF_API_KEY])
    if voices is None:
        errors[CONF_API_KEY] = "invalid_auth"
    elif CONF_VOICE in user_input:
        try:
            agent_id = await _async_elevenlabs_agent(
                hass,
                user_input[CONF_API_KEY],
                current.get(CONF_ELEVENLABS_AGENT_ID),
                title,
            )
        except ElevenLabsAgentsError as exc:
            _LOGGER.error("Could not set up the ElevenLabs agent: %s", exc)
            errors["base"] = "cannot_connect"
        else:
            data = _strip_unsupported_settings(user_input)
            data[CONF_PROVIDER] = PROVIDER_ELEVENLABS
            data[CONF_ELEVENLABS_AGENT_ID] = agent_id
            data.setdefault(CONF_SYSTEM_INSTRUCTION, "")
            return finish(data)
    return _elevenlabs_form(flow, step_id, {**current, **user_input}, voices, errors)


def _elevenlabs_form(
    flow: config_entries.ConfigFlow | config_entries.OptionsFlow,
    step_id: str,
    current: dict[str, Any],
    voices: list[tuple[str, str]] | None,
    errors: dict[str, str],
):
    return flow.async_show_form(
        step_id=step_id,
        data_schema=_provider_schema(PROVIDER_ELEVENLABS, current, flow.hass, voices),
        errors=errors,
        description_placeholders={"provider": "ElevenLabs"},
    )


class GeminiLiveConfigFlow(_GeminiSpeechFlow, config_entries.ConfigFlow, domain=DOMAIN):
    """Configure a realtime voice provider."""

    VERSION = 1

    async def async_step_user(self, user_input=None):
        """Select the live model provider."""
        if user_input is not None:
            return await self.async_step_provider(provider=user_input[CONF_PROVIDER])
        return self.async_show_form(
            step_id="user",
            data_schema=vol.Schema(
                {
                    vol.Required(
                        CONF_PROVIDER,
                        default=PROVIDER_GEMINI,
                    ): PROVIDER_SELECTOR
                }
            ),
        )

    async def async_step_provider(
        self,
        user_input=None,
        *,
        provider: str | None = None,
    ):
        """Collect settings for the selected provider."""
        selected_provider = provider or self.context[CONF_PROVIDER]
        self.context[CONF_PROVIDER] = selected_provider
        if selected_provider == PROVIDER_ELEVENLABS:
            return await _async_elevenlabs_step(
                self,
                "provider",
                user_input,
                {},
                "ElevenLabs Agents",
                lambda data: self.async_create_entry(
                    title="ElevenLabs Agents", data=data
                ),
            )
        if selected_provider == PROVIDER_GEMINI:
            if form := await self._async_gemini_form("provider", user_input, {}):
                return form
        if user_input is not None:
            user_input[CONF_PROVIDER] = selected_provider
            user_input = _strip_unsupported_settings(user_input)
            user_input.setdefault(CONF_SYSTEM_INSTRUCTION, "")
            title = {
                PROVIDER_OPENAI: "GPT Realtime",
                PROVIDER_OPENAI_LIVE: "GPT Live",
                PROVIDER_QWEN: "Qwen Realtime",
                PROVIDER_QWEN_CN: "Qwen China",
                PROVIDER_NOVA: "Amazon Nova Sonic",
                PROVIDER_PERSONAPLEX: "PersonaPlex",
            }.get(selected_provider, "Gemini Live")
            return self.async_create_entry(title=title, data=user_input)
        return self.async_show_form(
            step_id="provider",
            data_schema=_provider_schema(selected_provider, hass=self.hass),
            description_placeholders={
                "provider": {
                    PROVIDER_OPENAI: "OpenAI",
                    PROVIDER_OPENAI_LIVE: "OpenAI GPT Live",
                    PROVIDER_QWEN: "QwenCloud",
                    PROVIDER_QWEN_CN: "Qwen China",
                    PROVIDER_NOVA: "Amazon Nova (Bedrock)",
                    PROVIDER_PERSONAPLEX: "fal.ai PersonaPlex",
                }.get(selected_provider, "Google Gemini")
            },
        )

    async def async_step_reconfigure(self, user_input=None):
        """Reconfigure an existing provider entry."""
        entry = self._get_reconfigure_entry()
        preserved = _usage_options(entry)
        config = {**entry.data, **entry.options}
        provider = _provider(config)
        if provider == PROVIDER_ELEVENLABS:
            return await _async_elevenlabs_step(
                self,
                "reconfigure",
                user_input,
                config,
                entry.title,
                lambda data: self.async_update_reload_and_abort(
                    entry, data_updates=data, options=preserved
                ),
            )
        if provider == PROVIDER_GEMINI:
            if form := await self._async_gemini_form("reconfigure", user_input, config):
                return form
        if user_input is not None:
            user_input[CONF_PROVIDER] = provider
            user_input = _strip_unsupported_settings(user_input)
            user_input.setdefault(CONF_SYSTEM_INSTRUCTION, "")
            return self.async_update_reload_and_abort(
                entry,
                data_updates=user_input,
                options=preserved,
            )
        return self.async_show_form(
            step_id="reconfigure",
            data_schema=_provider_schema(provider, config, self.hass),
        )

    @staticmethod
    @callback
    def async_get_options_flow(
        config_entry: config_entries.ConfigEntry,
    ) -> config_entries.OptionsFlow:
        """Return the options flow."""
        return GeminiLiveOptionsFlowHandler()


def _usage_options(entry: config_entries.ConfigEntry) -> dict:
    """Model forms replace model options without clearing separate limits."""
    return (
        {USAGE_OPTIONS: entry.options[USAGE_OPTIONS]}
        if USAGE_OPTIONS in entry.options
        else {}
    )


def _budget_schema(
    current: dict, currency: str, tokens: bool, *, duration_billed: bool = False
) -> vol.Schema:
    fields = {}
    for key in [
        *(f"limit_{period}_{metric}" for period in PERIODS for metric in LIMITS),
        *PRICE_KEYS,
    ]:
        if not tokens and (
            key.endswith("_tokens") or (key in PRICE_KEYS and key != "price_request")
        ):
            continue
        money = key in PRICE_KEYS or key.endswith("_cost")
        if duration_billed and money:
            continue
        fields[vol.Required(key, default=current.get(key, 0))] = (
            selector.NumberSelector(
                selector.NumberSelectorConfig(
                    min=0,
                    step="any" if money else 1,
                    mode=selector.NumberSelectorMode.BOX,
                    **({"unit_of_measurement": currency} if money else {}),
                )
            )
        )
    return vol.Schema(fields)


class GeminiLiveOptionsFlowHandler(_GeminiSpeechFlow, config_entries.OptionsFlow):
    """Manage live provider options."""

    async def async_step_init(self, user_input=None):
        """Keep usage controls independent of provider-specific model forms."""
        return self.async_show_menu(step_id="init", menu_options=["model", "budget"])

    async def async_step_budget(self, user_input=None):
        entry = self.config_entry
        provider = _provider({**entry.data, **entry.options})
        tokens = provider in (
            PROVIDER_GEMINI,
            PROVIDER_OPENAI,
            PROVIDER_OPENAI_LIVE,
            PROVIDER_NOVA,
            PROVIDER_QWEN,
            PROVIDER_QWEN_CN,
        )
        current = entry.options.get(USAGE_OPTIONS, {})
        errors = {}
        if user_input is not None:
            current = user_input
            flat = current.get("price_request")
            rates = any(current.get(key) for key in PRICE_KEYS[1:])
            cost_limit = any(current.get(f"limit_{p}_cost") for p in PERIODS)
            both_rates = current.get("price_input") and current.get("price_output")
            if (
                (flat and rates)
                or (rates and not both_rates)
                or (cost_limit and not (flat or rates))
            ):
                errors["base"] = "invalid_prices"
            else:
                return self.async_create_entry(
                    title="", data={**entry.options, USAGE_OPTIONS: current}
                )
        return self.async_show_form(
            step_id="budget",
            data_schema=_budget_schema(
                current, self.hass.config.currency, tokens,
                duration_billed=provider == PROVIDER_OPENAI_LIVE,
            ),
            errors=errors,
        )

    async def async_step_model(self, user_input=None):
        """Update the provider's connection and response settings."""
        config = {**self.config_entry.data, **self.config_entry.options}
        provider = _provider(config)
        if provider == PROVIDER_ELEVENLABS:
            return await _async_elevenlabs_step(
                self,
                "model",
                user_input,
                config,
                self.config_entry.title,
                lambda data: self.async_create_entry(
                    title="", data={**data, **_usage_options(self.config_entry)}
                ),
            )
        if provider == PROVIDER_GEMINI:
            if form := await self._async_gemini_form("model", user_input, config):
                return form
        if user_input is not None:
            user_input[CONF_PROVIDER] = provider
            user_input = _strip_unsupported_settings(user_input)
            user_input.setdefault(CONF_SYSTEM_INSTRUCTION, "")
            return self.async_create_entry(
                title="", data={**user_input, **_usage_options(self.config_entry)}
            )
        return self.async_show_form(
            step_id="model",
            data_schema=_provider_schema(provider, config, self.hass),
        )

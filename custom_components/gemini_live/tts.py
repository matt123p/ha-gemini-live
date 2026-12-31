"""Text-to-Speech platform for Gemini Live."""

import asyncio
import io
import logging
import wave
from collections.abc import AsyncGenerator
from contextlib import AsyncExitStack, aclosing
from typing import Any
from uuid import uuid4

from homeassistant.components.tts import (
    ATTR_PREFERRED_FORMAT,
    ATTR_PREFERRED_SAMPLE_BYTES,
    ATTR_PREFERRED_SAMPLE_CHANNELS,
    ATTR_PREFERRED_SAMPLE_RATE,
    TextToSpeechEntity,
    TtsAudioType,
)
from homeassistant.components.tts.entity import TTSAudioRequest, TTSAudioResponse
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.entity import EntityDescription
from homeassistant.helpers.entity_platform import AddEntitiesCallback

from .compat import supports_tts_interruption
from .const import (
    ANNOUNCE_SYSTEM_INSTRUCTION,
    ANNOUNCE_TIMEOUT_SECONDS,
    CONF_API_KEY,
    CONF_ENABLE_ANNOUNCEMENTS,
    CONF_MODEL,
    CONF_PROVIDER,
    CONF_SPEECH_LANGUAGE,
    CONF_SUPPORT_BARGE_IN,
    CONF_THINKING_LEVEL,
    CONF_USE_EXTENDED_VOICES,
    CONF_VOICE,
    DEFAULT_MODEL,
    DEFAULT_THINKING_LEVEL,
    DEFAULT_VOICE,
    DOMAIN,
    ELEVENLABS_SUPPORTED_LANGUAGES,
    GEMINI_LIVE_TTS_PLACEHOLDER,
    GEMINI_SESSION_MANAGER_KEY,
    GEMINI_SPEECH_LANGUAGES,
    GEMINI_TURN_STORE_KEY,
    MINIMAL_THINKING_LEVEL,
    MINIMAL_THINKING_MODELS,
    NOVA_SUPPORTED_LANGUAGES,
    PROVIDER_ELEVENLABS,
    PROVIDER_GEMINI,
    PROVIDER_NOVA,
    PROVIDER_OPENAI,
    PROVIDER_OPENAI_LIVE,
    PROVIDER_QWEN,
    PROVIDER_QWEN_CN,
    QWEN_SUPPORTED_LANGUAGES,
    SUPPORTED_LANGUAGES,
)
from .device import entry_device_info
from .live import LiveConfig
from .runtime import AudioStream
from .utils import PCMStreamResampler, pcm_to_wav, streaming_wav_header


def _preferred_rate(options: dict[str, Any]) -> int | None:
    """Read the satellite playback rate, independently of its microphone."""
    value = options.get(ATTR_PREFERRED_SAMPLE_RATE)
    if value is None:
        return None
    digits = str(value)
    if not (4 <= len(digits) <= 6 and digits.isdecimal() and 1000 <= int(digits) <= 384000):
        raise HomeAssistantError("Invalid preferred playback sample rate")
    return int(digits)


def _playback_wav(data: bytes, rate: int | None) -> bytes:
    """Adapt cached mono PCM or a bundled sound cue to the requested rate."""
    if rate is None:
        return data
    with wave.open(io.BytesIO(data), "rb") as wav:
        source = wav.getframerate()
        if rate == source:
            return data
        pcm = wav.readframes(wav.getnframes())
    stream = PCMStreamResampler(rate)
    return pcm_to_wav(stream.process(pcm, source) + stream.flush(), rate)


_LOGGER = logging.getLogger(__name__)


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up Gemini Live TTS platform."""
    config = {**config_entry.data, **config_entry.options}
    provider = config.get(CONF_PROVIDER, PROVIDER_GEMINI)
    entity_class = {
        PROVIDER_OPENAI: GPTRealtimeTTS,
        PROVIDER_OPENAI_LIVE: GPTLiveTTS,
        PROVIDER_QWEN: QwenRealtimeTTS,
        PROVIDER_QWEN_CN: QwenChinaTTS,
        PROVIDER_NOVA: NovaBedrockTTS,
        PROVIDER_ELEVENLABS: ElevenLabsAgentsTTS,
    }.get(provider, GeminiLiveTTS)
    async_add_entities([entity_class(config_entry)])


class GeminiLiveTTS(TextToSpeechEntity):
    """Gemini Live TTS Entity.

    Live replies use the native audio from the same pipeline turn. With
    announcements enabled, Gemini reads standalone text in a separate session.
    Disabled entries and missing live placeholders retain the silent fallback.
    """

    # Only the Gemini provider can read arbitrary text; the other realtime
    # providers keep the silent fallback.
    can_synthesize_text = True

    _attr_should_poll = False
    # Core refuses to stream from an unnamed engine. A description supplies a
    # fallback only when the platform has no translation for this entity.
    entity_description = EntityDescription(
        key="live_tts",
        has_entity_name=True,
        translation_key="live_tts",
        name="Text to speech",
    )
    integration_domain = DOMAIN
    integration_name = "Gemini Live"
    turn_store_key = GEMINI_TURN_STORE_KEY
    supported_language_codes = GEMINI_SPEECH_LANGUAGES

    def __init__(self, entry: ConfigEntry) -> None:
        """Initialize the TTS entity."""
        self.entry = entry
        config = {**entry.data, **entry.options}
        self._support_barge_in = bool(
            config.get(CONF_SUPPORT_BARGE_IN, False)
        ) and supports_tts_interruption()
        self._attr_device_info = entry_device_info(entry, self.integration_name)
        self._attr_unique_id = f"{entry.entry_id}_tts"

    @property
    def default_language(self) -> str:
        """Return the default language."""
        return "en"

    @property
    def supported_languages(self) -> list[str]:
        """Return supported languages."""
        return self.supported_language_codes

    @property
    def supported_options(self) -> list[str]:
        """Return supported options."""
        return [
            ATTR_PREFERRED_FORMAT,
            ATTR_PREFERRED_SAMPLE_RATE,
            ATTR_PREFERRED_SAMPLE_CHANNELS,
            ATTR_PREFERRED_SAMPLE_BYTES,
        ]

    @property
    def supports_audio_interrupt(self) -> bool:
        """Use Core's uncached, single-consumer stream when barge-in is enabled."""
        return self._support_barge_in

    @property
    def default_options(self) -> dict[str, Any]:
        """Keep cached announcements separate from disabled-mode silence."""
        options = {ATTR_PREFERRED_FORMAT: "wav"} if self._support_barge_in else {}
        if self._announcements_enabled:
            options[CONF_ENABLE_ANNOUNCEMENTS] = "enabled"
        return options

    @property
    def _announcements_enabled(self) -> bool:
        """Only an opted-in Gemini entry may send standalone text to Google."""
        config = {**self.entry.data, **self.entry.options}
        return (
            self.can_synthesize_text
            and config.get(CONF_PROVIDER, PROVIDER_GEMINI) == PROVIDER_GEMINI
            and config.get(CONF_ENABLE_ANNOUNCEMENTS) is True
        )

    async def async_get_tts_audio(
        self,
        message: str,
        language: str,
        options: dict[str, Any] | None = None,
    ) -> TtsAudioType:
        """Retrieve the cached audio response from hass.data."""
        entry_data = self.hass.data[self.integration_domain][self.entry.entry_id]
        audio = entry_data[self.turn_store_key].take_audio(message)
        preferred_rate = _preferred_rate(options or {}) or _preferred_rate(self.default_options)
        _LOGGER.warning(
            "TTS: async_get_tts_audio called | message=%r | matched_audio=%s",
            message[:80] if message else "(none)",
            len(audio) if isinstance(audio, bytes) else type(audio).__name__,
        )
        if isinstance(audio, bytes):
            return "wav", _playback_wav(audio, preferred_rate)

        if audio is None and self._should_synthesize(message):
            rate = _preferred_rate(options or {}) or self._default_synthesis_rate
            chunks = [chunk async for chunk in self._async_synthesize(message, rate, language)]
            return "wav", pcm_to_wav(b"".join(chunks), rate)

        _LOGGER.debug(
            "TTS: No cached audio found; returning silence so the pipeline can finish."
        )

        return "wav", _playback_wav(self._get_dummy_wav(), preferred_rate)

    async def async_stream_tts_audio(
        self,
        request: TTSAudioRequest,
    ) -> TTSAudioResponse:
        """Stream the live model's native audio response as it arrives."""
        options = getattr(request, "options", None) or {}
        preferred_rate = _preferred_rate(options) or _preferred_rate(self.default_options)
        if self._support_barge_in:
            native_options = {
                ATTR_PREFERRED_FORMAT: "wav",
                ATTR_PREFERRED_SAMPLE_CHANNELS: 1,
                ATTR_PREFERRED_SAMPLE_BYTES: 2,
            }
            for option, native_value in native_options.items():
                value = options.get(option, native_value)
                if str(value) != str(native_value):
                    raise HomeAssistantError(
                        "Barge-in requires mono, 16-bit PCM WAV playback"
                    )
        entry_data = self.hass.data[self.integration_domain][self.entry.entry_id]
        turn_store = entry_data[self.turn_store_key]
        message = "".join([chunk async for chunk in request.message_gen])
        audio = turn_store.take_audio(message)

        async def data_gen() -> AsyncGenerator[bytes]:
            if isinstance(audio, AudioStream):

                unsubscribe_interrupt = None
                if (
                    self._support_barge_in
                    and (
                        on_audio_interrupt := getattr(
                            request, "on_audio_interrupt", None
                        )
                    )
                    is not None
                ):
                    unsubscribe_interrupt = audio.subscribe_interrupt(
                        on_audio_interrupt
                    )
                try:
                    # Keep a single WAV rate through interruptions and replacements.
                    rate = preferred_rate or (
                        16000 if self._support_barge_in else audio.sample_rate or 24000
                    )
                    yield streaming_wav_header(rate)
                    async with aclosing(audio.async_chunks(rate)) as chunks:
                        async for chunk in chunks:
                            yield chunk
                finally:
                    if unsubscribe_interrupt is not None:
                        unsubscribe_interrupt()
                return
            if audio is None and self._should_synthesize(message):
                rate = preferred_rate or self._default_synthesis_rate
                language = getattr(request, "language", None)
                async with aclosing(self._async_synthesize(message, rate, language)) as chunks:
                    first = await anext(chunks)
                    yield streaming_wav_header(rate)
                    yield first
                    async for chunk in chunks:
                        yield chunk
                return
            buffered_audio = _playback_wav(audio or self._get_dummy_wav(), preferred_rate)
            if self._support_barge_in:
                with wave.open(io.BytesIO(buffered_audio), "rb") as wav:
                    header = streaming_wav_header(wav.getframerate())
                    pcm = wav.readframes(wav.getnframes())
                yield header
                yield pcm
                return
            yield buffered_audio

        _LOGGER.warning(
            "TTS: async_stream_tts_audio called | message=%r | streaming=%s",
            message[:80] if message else "(none)",
            isinstance(audio, AudioStream),
        )
        return TTSAudioResponse("wav", data_gen())

    @property
    def _default_synthesis_rate(self) -> int:
        """Playback rate when the satellite has no preference, as for live turns."""
        return 16000 if self._support_barge_in else 24000

    def _should_synthesize(self, message: str) -> bool:
        """Read text aloud only when no live turn produced audio for it."""
        text = (message or "").strip()
        return (
            self._announcements_enabled
            and bool(text)
            and not text.startswith(GEMINI_LIVE_TTS_PLACEHOLDER)
        )

    async def _async_create_client(self, api_key: str) -> Any:
        """Create the provider client (patched in tests)."""
        from .gemini import async_create_gemini_client

        return await async_create_gemini_client(self.hass, api_key)

    async def _async_synthesize(
        self, message: str, rate: int, language: str | None
    ) -> AsyncGenerator[bytes]:
        """Stream speech for text without a live turn, e.g. an announcement.

        Opens a short Gemini Live session with the configured model and voice
        and asks it to read the text verbatim. Yields 16-bit mono PCM at
        ``rate``. Failures must reach Core so it discards incomplete audio.
        """
        config = {**self.entry.data, **self.entry.options}
        model = config.get(CONF_MODEL, DEFAULT_MODEL)
        live_config = LiveConfig(
            model=model,
            voice=config.get(CONF_VOICE, DEFAULT_VOICE),
            speech_language=config.get(CONF_SPEECH_LANGUAGE) or language or "",
            use_extended_voices=config.get(CONF_USE_EXTENDED_VOICES, False),
            system_instruction=ANNOUNCE_SYSTEM_INSTRUCTION,
            transcribe_output=False,
            thinking_level=config.get(
                CONF_THINKING_LEVEL,
                MINIMAL_THINKING_LEVEL
                if model in MINIMAL_THINKING_MODELS
                else DEFAULT_THINKING_LEVEL,
            ),
        )
        resampler = PCMStreamResampler(rate)
        # The session manager counts the request and enforces any usage budget.
        session_manager = self.hass.data[self.integration_domain][self.entry.entry_id][
            GEMINI_SESSION_MANAGER_KEY
        ]
        session_id = f"announcement-{uuid4().hex}"
        produced = 0
        try:
            async with AsyncExitStack() as stack:
                async with asyncio.timeout(ANNOUNCE_TIMEOUT_SECONDS):
                    client = await self._async_create_client(config.get(CONF_API_KEY, ""))
                    session = await stack.enter_async_context(
                        session_manager.acquire(session_id, client, live_config)
                    )
                    session_manager.retire_session(session_id)
                    await session.send_text(message)
                events = aiter(session.receive())
                while True:
                    # Never leave a timeout armed while the caller plays a chunk.
                    async with asyncio.timeout(ANNOUNCE_TIMEOUT_SECONDS):
                        event = await anext(events, None)
                    if event is None:
                        raise HomeAssistantError("Announcement ended before completion")
                    if event.audio:
                        chunk = resampler.process(event.audio, event.audio_sample_rate)
                        if chunk:
                            produced += len(chunk)
                            yield chunk
                    if event.turn_complete:
                        break
            if tail := resampler.flush():
                produced += len(tail)
                yield tail
            if not produced:
                raise HomeAssistantError("Gemini returned no announcement audio")
        except HomeAssistantError:
            raise
        except Exception as err:
            # Core evicts failed requests. A silent WAV would be cached as success.
            raise HomeAssistantError("Gemini announcement failed") from err
        finally:
            session_manager.reset_conversation(session_id)
        _LOGGER.debug("TTS: read text aloud (%d chars, %d audio bytes)", len(message), produced)

    def _get_dummy_wav(self) -> bytes:
        """Return 1 second of silence as 16kHz mono 16-bit PCM WAV."""
        # 16000 samples/sec * 2 bytes/sample * 1 sec = 32000 bytes of zero
        pcm_data = b"\x00" * 32000
        return pcm_to_wav(pcm_data, 16000)


class GPTRealtimeTTS(GeminiLiveTTS):
    """Play native audio produced by the GPT Realtime turn."""

    can_synthesize_text = False

    supported_language_codes = SUPPORTED_LANGUAGES
    integration_name = "GPT Realtime"


class GPTLiveTTS(GeminiLiveTTS):
    """Play native audio produced by the GPT Live turn."""

    can_synthesize_text = False
    supported_language_codes = SUPPORTED_LANGUAGES
    integration_name = "GPT Live"

    @property
    def supported_options(self) -> list[str]:
        """Choose the PCM rate here; let Core handle other format conversions."""
        return [ATTR_PREFERRED_SAMPLE_RATE]

    @property
    def default_options(self) -> dict[str, Any]:
        """Default to the standard ESPHome speaker rate."""
        return {ATTR_PREFERRED_SAMPLE_RATE: 16000}


class QwenRealtimeTTS(GeminiLiveTTS):
    """Play the native 24 kHz Qwen audio using the shared TTS handoff."""

    can_synthesize_text = False

    integration_name = "Qwen Realtime"

    supported_language_codes = QWEN_SUPPORTED_LANGUAGES


class QwenChinaTTS(QwenRealtimeTTS):
    """Play native audio from the China mainland Qwen endpoint."""

    integration_name = "Qwen China"


class NovaBedrockTTS(GeminiLiveTTS):
    """Play native Amazon Nova Sonic audio using the shared TTS handoff."""

    can_synthesize_text = False

    integration_name = "Amazon Nova Sonic"
    supported_language_codes = NOVA_SUPPORTED_LANGUAGES


class ElevenLabsAgentsTTS(GeminiLiveTTS):
    """Play the ElevenLabs agent's 24 kHz voice using the shared TTS handoff."""

    can_synthesize_text = False

    integration_name = "ElevenLabs Agents"

    supported_language_codes = ELEVENLABS_SUPPORTED_LANGUAGES

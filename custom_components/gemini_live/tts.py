"""Text-to-Speech platform for Gemini Live."""

import asyncio
import io
import logging
from collections.abc import AsyncGenerator
from contextlib import aclosing, suppress
from typing import Any
import wave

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
    CONF_PROVIDER,
    CONF_SUPPORT_BARGE_IN,
    DOMAIN,
    GEMINI_TURN_STORE_KEY,
    PROVIDER_GEMINI,
    PROVIDER_OPENAI,
    PROVIDER_QWEN,
    PROVIDER_QWEN_CN,
    PROVIDER_NOVA,
    PROVIDER_ELEVENLABS,
    ELEVENLABS_SUPPORTED_LANGUAGES,
    QWEN_SUPPORTED_LANGUAGES,
    NOVA_SUPPORTED_LANGUAGES,
    SUPPORTED_LANGUAGES,
)
from .device import entry_device_info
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
        PROVIDER_QWEN: QwenRealtimeTTS,
        PROVIDER_QWEN_CN: QwenChinaTTS,
        PROVIDER_NOVA: NovaBedrockTTS,
        PROVIDER_ELEVENLABS: ElevenLabsAgentsTTS,
    }.get(provider, GeminiLiveTTS)
    async_add_entities([entity_class(config_entry)])


class GeminiLiveTTS(TextToSpeechEntity):
    """Gemini Live TTS Entity.

    This entity does NOT synthesise audio itself. Instead, it retrieves or
    streams the native audio from the Gemini Live turn handled by the STT
    stage of the same pipeline run.

    The conversation text is always delivered via the
    `gemini_live_conversation_entry` event fired by conversation.py. If no
    cached audio is available, a short silence lets the pipeline complete
    cleanly.
    """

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
    supported_language_codes = SUPPORTED_LANGUAGES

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
        """Use the native WAV format for interruptible playback."""
        return {ATTR_PREFERRED_FORMAT: "wav"} if self._support_barge_in else {}

    async def async_get_tts_audio(
        self,
        message: str,
        language: str,
        options: dict[str, Any] | None = None,
    ) -> TtsAudioType:
        """Retrieve the cached audio response from hass.data."""
        entry_data = self.hass.data[self.integration_domain][self.entry.entry_id]
        audio = entry_data[self.turn_store_key].take_audio(message)
        _LOGGER.warning(
            "TTS: async_get_tts_audio called | message=%r | matched_audio=%s",
            message[:80] if message else "(none)",
            len(audio) if isinstance(audio, bytes) else type(audio).__name__,
        )
        if isinstance(audio, bytes):
            return "wav", _playback_wav(audio, _preferred_rate(options or {}))

        _LOGGER.debug(
            "TTS: No cached audio found; returning silence so the pipeline can finish."
        )

        return "wav", _playback_wav(self._get_dummy_wav(), _preferred_rate(options or {}))

    async def async_stream_tts_audio(
        self,
        request: TTSAudioRequest,
    ) -> TTSAudioResponse:
        """Stream the live model's native audio response as it arrives."""
        options = getattr(request, "options", None) or {}
        preferred_rate = _preferred_rate(options)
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
        try:
            initial_text = await anext(request.message_gen)
        except StopAsyncIteration:
            initial_text = ""

        audio = turn_store.take_streaming_audio(initial_text)
        message = initial_text

        if audio is None:
            message += "".join([chunk async for chunk in request.message_gen])
            audio = turn_store.take_audio(message)

        async def data_gen() -> AsyncGenerator[bytes]:
            if isinstance(audio, AudioStream):

                async def drain_message_stream() -> None:
                    async for _chunk in request.message_gen:
                        pass

                drain_task = asyncio.create_task(drain_message_stream())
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
                    drain_task.cancel()
                    with suppress(asyncio.CancelledError):
                        await drain_task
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

    def _get_dummy_wav(self) -> bytes:
        """Return 1 second of silence as 16kHz mono 16-bit PCM WAV."""
        # 16000 samples/sec * 2 bytes/sample * 1 sec = 32000 bytes of zero
        pcm_data = b"\x00" * 32000
        return pcm_to_wav(pcm_data, 16000)


class GPTRealtimeTTS(GeminiLiveTTS):
    """Play native audio produced by the GPT Realtime turn."""

    integration_name = "GPT Realtime"


class QwenRealtimeTTS(GeminiLiveTTS):
    """Play the native 24 kHz Qwen audio using the shared TTS handoff."""

    integration_name = "Qwen Realtime"

    supported_language_codes = QWEN_SUPPORTED_LANGUAGES


class QwenChinaTTS(QwenRealtimeTTS):
    """Play native audio from the China mainland Qwen endpoint."""

    integration_name = "Qwen China"


class NovaBedrockTTS(GeminiLiveTTS):
    """Play native Amazon Nova Sonic audio using the shared TTS handoff."""

    integration_name = "Amazon Nova Sonic"
    supported_language_codes = NOVA_SUPPORTED_LANGUAGES


class ElevenLabsAgentsTTS(GeminiLiveTTS):
    """Play the ElevenLabs agent's 24 kHz voice using the shared TTS handoff."""

    integration_name = "ElevenLabs Agents"

    supported_language_codes = ELEVENLABS_SUPPORTED_LANGUAGES

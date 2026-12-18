"""Shared conversation platform for realtime model providers."""

import asyncio
import logging
import time
from typing import Any
from uuid import uuid4

from homeassistant.components import conversation
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import CONF_LLM_HASS_API
from homeassistant.core import HomeAssistant
from homeassistant.helpers import chat_session, llm
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.entity_platform import AddEntitiesCallback
from homeassistant.helpers.intent import IntentResponse

from .gemini import GeminiLiveClient, async_create_gemini_client
from .live import LiveConfig, LiveTool, LiveToolResponse
from .const import (
    CONF_API_KEY,
    CONF_AWS_SECRET_ACCESS_KEY,
    CONF_AFFECTIVE_DIALOG,
    CONF_ENCOURAGE_WEB_SEARCH,
    CONF_ENABLE_SOUND_RESPONSES,
    CONF_MODEL,
    CONF_PROVIDER,
    CONF_RESPONSE_TIMEOUT,
    CONF_SEARCH_GROUNDING,
    CONF_SYSTEM_INSTRUCTION,
    CONF_THINKING_LEVEL,
    CONF_TRANSCRIBE_GEMINI,
    CONF_TRANSCRIBE_GPT,
    CONF_TRANSCRIBE_NOVA,
    CONF_VOICE,
    CONF_SPEECH_LANGUAGE,
    CONF_USE_EXTENDED_VOICES,
    DEFAULT_AFFECTIVE_DIALOG,
    DEFAULT_RESPONSE_TIMEOUT,
    DEFAULT_SYSTEM_INSTRUCTION,
    DEFAULT_THINKING_LEVEL,
    DEFAULT_ENCOURAGE_WEB_SEARCH,
    DEFAULT_ENABLE_SOUND_RESPONSES,
    DEFAULT_TRANSCRIBE_GEMINI,
    DEFAULT_TRANSCRIBE_GPT,
    DEFAULT_SEARCH_GROUNDING,
    DOMAIN,
    GEMINI_4_DEFAULT_THINKING_LEVEL,
    GEMINI_4_LIVE_MODEL,
    GEMINI_LIVE_TTS_PLACEHOLDER,
    GEMINI_SESSION_MANAGER_KEY,
    GEMINI_TURN_STORE_KEY,
    NOVA_SUPPORTED_LANGUAGES,
    OPENAI_SYSTEM_INSTRUCTION,
    PROVIDER_GEMINI,
    PROVIDER_NOVA,
    PROVIDER_OPENAI,
    PROVIDER_QWEN,
    PROVIDER_ELEVENLABS,
    CONF_ELEVENLABS_AGENT_ID,
    CONF_TRANSCRIBE_ELEVENLABS,
    ELEVENLABS_CACHE_KEY,
    ELEVENLABS_CACHE_SAVE_KEY,
    ELEVENLABS_SUPPORTED_LANGUAGES,
    ELEVENLABS_SYSTEM_INSTRUCTION,
    CONF_TRANSCRIBE_QWEN,
    QWEN_SUPPORTED_LANGUAGES,
    SUPPORTED_LANGUAGES,
)
from .stt import (
    END_CONVERSATION_TOOL_NAME,
    KEEP_LISTENING_TOOL_NAME,
    _add_end_conversation_instruction,
    _add_end_conversation_tool,
    follow_up_only_after_question,
    _add_search_tool_instruction,
    _async_load_selected_llm_apis,
    _clear_api_issues,
    _format_tools_for_live,
    _is_connection_closed_ok,
    _report_api_error,
    _user_visible_api_error,
    _validate_tool_results,
)
from .openai import OpenAIRealtimeClient
from .nova import NovaBedrockClient
from .qwen import QwenRealtimeClient
from .elevenlabs import ElevenLabsAgentsClient
from .runtime import AudioStream, TextStream, is_esphome_satellite, new_conversation_id
from .sounds import PLAY_SOUND_TOOL_NAME, async_sound_response
from .utils import pcm_to_wav, resample_24k_to_16k

_LOGGER = logging.getLogger(__name__)

# Gemini sends output transcripts independently of
# other server messages, so the last words can arrive after turn_complete.
LATE_TRANSCRIPT_GRACE_SECONDS = 1.0
# stand-in answer text for voice turns without transcripts. It must be longer than
# Home Assistant's 60-character threshold (assist_pipeline STREAM_RESPONSE_CHARS) so speech starts streaming at once.
_FOLLOW_UP_PAD = "(spoken answer, text off for speed)"

_SENTENCE_END = (".", "!", "?", "…", '"', "”", "»", ")")


def _ends_sentence(text: str) -> bool:
    """Return True when a transcript already ends a sentence."""
    return text.rstrip().endswith(_SENTENCE_END)


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up the selected realtime provider's conversation platform."""
    config = {**config_entry.data, **config_entry.options}
    provider = config.get(CONF_PROVIDER, PROVIDER_GEMINI)
    entity_class = {
        PROVIDER_OPENAI: GPTRealtimeConversationAgent,
        PROVIDER_QWEN: QwenRealtimeConversationAgent,
        PROVIDER_NOVA: NovaBedrockConversationAgent,
        PROVIDER_ELEVENLABS: ElevenLabsAgentsConversationAgent,
    }.get(provider, GeminiLiveConversationAgent)
    async_add_entities([entity_class(hass, config_entry)])


class LiveModelConversationAgent(conversation.ConversationEntity):
    """Shared conversation pipeline for realtime model providers."""

    _attr_supported_features = conversation.ConversationEntityFeature.CONTROL
    _attr_supports_streaming = True
    integration_domain = DOMAIN
    integration_name = "Live Model"
    conversation_event = "live_model_conversation_entry"
    session_manager_key = GEMINI_SESSION_MANAGER_KEY
    turn_store_key = GEMINI_TURN_STORE_KEY
    tts_placeholder = GEMINI_LIVE_TTS_PLACEHOLDER
    transcribe_config_key = "transcribe_output"
    credential_config_key = CONF_API_KEY
    default_transcribe = True
    default_system_instruction = DEFAULT_SYSTEM_INSTRUCTION
    error_response = "Sorry, I could not get a response from the live model."
    supported_language_codes = SUPPORTED_LANGUAGES
    supports_search_grounding = False

    def __init__(self, hass: HomeAssistant, entry: ConfigEntry) -> None:
        """Initialize the agent."""
        self.hass = hass
        self.entry = entry
        self._name = self.integration_name
        self._unique_id = f"{entry.entry_id}_conversation"

    async def _async_create_client(self, api_key: str) -> Any:
        """Create the selected provider adapter."""
        raise NotImplementedError

    def _ensure_unique_tts_placeholder(self, assistant_text: str) -> str:
        """Make the placeholder unique so Home Assistant cannot cache a prior turn."""
        if assistant_text == self.tts_placeholder:
            return f"{self.tts_placeholder} {uuid4().hex[:8]}"
        return assistant_text

    @property
    def name(self) -> str:
        """Return the name of the entity."""
        return self._name

    @property
    def unique_id(self) -> str:
        """Return a unique ID."""
        return self._unique_id

    @property
    def supported_features(self) -> conversation.ConversationEntityFeature:
        """Return supported features."""
        return conversation.ConversationEntityFeature.CONTROL

    @property
    def supported_languages(self) -> list[str] | str:
        """Return supported languages."""
        return self.supported_language_codes

    def _fire_conversation_entry(
        self,
        user_transcript: str,
        assistant_text: str,
    ) -> None:
        """Fire the text event used by automations and dashboards."""
        self.hass.bus.async_fire(
            self.conversation_event,
            {
                "user_transcript": user_transcript,
                "assistant_text": assistant_text,
            },
        )
        _LOGGER.debug(
            "Fired gemini_live_conversation_entry: user=%r assistant=%r",
            (user_transcript or "")[:80],
            (assistant_text or "")[:80],
        )

    async def _async_get_llm_api(
        self,
        llm_context: llm.LLMContext,
    ) -> tuple[llm.APIInstance | None, list[LiveTool], str]:
        """Load HA Assist tools and the final live-model instruction."""
        config = {**self.entry.data, **self.entry.options}
        custom_instruction = config.get(CONF_SYSTEM_INSTRUCTION, "")
        sound_responses_enabled = bool(
            config.get(CONF_ENABLE_SOUND_RESPONSES, DEFAULT_ENABLE_SOUND_RESPONSES)
        )
        keep_listening = follow_up_only_after_question(config)
        if self.supports_search_grounding:
            encourage_web_search = bool(
                config.get(
                    CONF_SEARCH_GROUNDING,
                    DEFAULT_SEARCH_GROUNDING,
                )
            )
        else:
            encourage_web_search = bool(
                config.get(
                    CONF_ENCOURAGE_WEB_SEARCH,
                    DEFAULT_ENCOURAGE_WEB_SEARCH,
                )
            )
        system_instruction = custom_instruction or self.default_system_instruction

        api_ids = config.get(CONF_LLM_HASS_API, [llm.LLM_API_ASSIST])
        if not api_ids:
            live_tools = _add_end_conversation_tool(
                [],
                enable_sound_responses=sound_responses_enabled,
                keep_listening=keep_listening,
            )
            system_instruction = _add_search_tool_instruction(
                system_instruction,
                [],
                encourage_web_search,
                native_search_grounding=self.supports_search_grounding,
            )
            system_instruction = _add_end_conversation_instruction(
                system_instruction,
                enable_sound_responses=sound_responses_enabled,
                keep_listening=keep_listening,
            )
            return None, live_tools, system_instruction

        try:
            llm_api = await _async_load_selected_llm_apis(
                self.hass, api_ids, llm_context
            )
            api_prompt = llm_api.api_prompt
            if custom_instruction:
                system_instruction = f"{custom_instruction}\n\n{api_prompt}"
            else:
                system_instruction = (
                    self.default_system_instruction + "\n\n" + api_prompt
                )
            system_instruction = _add_search_tool_instruction(
                system_instruction,
                llm_api.tools,
                encourage_web_search,
                native_search_grounding=self.supports_search_grounding,
            )
            system_instruction = _add_end_conversation_instruction(
                system_instruction,
                enable_sound_responses=sound_responses_enabled,
                keep_listening=keep_listening,
            )

            live_tools = _add_end_conversation_tool(
                _format_tools_for_live(
                    llm_api.tools,
                    llm_api.custom_serializer,
                    encourage_web_search and not self.supports_search_grounding,
                ),
                enable_sound_responses=sound_responses_enabled,
                keep_listening=keep_listening,
            )

            _LOGGER.debug(
                "Conversation text path loaded %d Home Assistant LLM tools",
                len(live_tools),
            )
            return llm_api, live_tools, system_instruction
        except Exception as exc:  # noqa: BLE001
            _LOGGER.warning(
                "Could not load selected Home Assistant LLM APIs %s for text "
                "path: %s. Tools will be unavailable.",
                api_ids,
                exc,
            )
            live_tools = _add_end_conversation_tool(
                [],
                enable_sound_responses=sound_responses_enabled,
                keep_listening=keep_listening,
            )
            system_instruction = _add_search_tool_instruction(
                system_instruction,
                [],
                encourage_web_search,
                native_search_grounding=self.supports_search_grounding,
            )
            system_instruction = _add_end_conversation_instruction(
                system_instruction,
                enable_sound_responses=sound_responses_enabled,
                keep_listening=keep_listening,
            )
            return (
                None,
                live_tools,
                system_instruction,
            )

    async def _async_process_text_live(
        self,
        user_text: str,
        user_input: conversation.ConversationInput,
        conversation_id: str,
    ) -> str | None:
        """Send typed text to the live model and cache its audio for TTS."""
        turn_id = uuid4().hex[:8]
        conversation_ended = False
        started_at = time.monotonic()
        config = {**self.entry.data, **self.entry.options}
        api_key = config.get(self.credential_config_key)
        model = config.get(CONF_MODEL)
        voice = config.get(CONF_VOICE)
        if not api_key:
            _LOGGER.error("Credentials not configured for %s", self.integration_name)
            return None

        llm_api, live_tools, system_instruction = await self._async_get_llm_api(
            user_input.as_llm_context(self.integration_domain)
        )
        entry_data = self.hass.data[self.integration_domain][self.entry.entry_id]
        session_manager = entry_data[self.session_manager_key]
        turn_store = entry_data[self.turn_store_key]

        live_config = LiveConfig(
            model=model,
            voice=voice,
            speech_language=config.get(CONF_SPEECH_LANGUAGE, ""),
            use_extended_voices=config.get(CONF_USE_EXTENDED_VOICES, False),
            system_instruction=system_instruction,
            tools=live_tools,
            transcribe_output=True,
            affective_dialog=bool(
                config.get(CONF_AFFECTIVE_DIALOG, DEFAULT_AFFECTIVE_DIALOG)
            ),
            search_grounding=bool(
                self.supports_search_grounding
                and config.get(
                    CONF_SEARCH_GROUNDING,
                    DEFAULT_SEARCH_GROUNDING,
                )
            ),
            thinking_level=config.get(
                CONF_THINKING_LEVEL,
                GEMINI_4_DEFAULT_THINKING_LEVEL
                if model == GEMINI_4_LIVE_MODEL
                else DEFAULT_THINKING_LEVEL,
            ),
        )

        text_response_parts: list[str] = []
        audio_response_chunks: list[bytes] = []
        resampled_pcm_chunks: list[bytes] = []
        wav_data = b""
        sound_selected = False
        sound_responses_enabled = bool(
            config.get(CONF_ENABLE_SOUND_RESPONSES, DEFAULT_ENABLE_SOUND_RESPONSES)
        )
        native_audio_model = "native-audio" in (model or "")

        _LOGGER.warning(
            "[turn=%s] conversation text path start model=%s voice=%s tools=%d text=%r",
            turn_id,
            model,
            voice,
            len(live_tools),
            user_text[:120],
        )

        session = None
        try:
            client = await self._async_create_client(api_key)
            async with session_manager.acquire(
                conversation_id,
                client,
                live_config,
            ) as session:
                _clear_api_issues(self.hass, self.entry, self.integration_domain)
                await session.send_text(user_text)

                response_timeout = float(
                    config.get(CONF_RESPONSE_TIMEOUT, DEFAULT_RESPONSE_TIMEOUT)
                )
                async with asyncio.timeout(response_timeout):
                    async for response in session.receive():
                        if response.tool_calls:
                            function_responses = []
                            for call in response.tool_calls:
                                tool_name = call.name or ""
                                tool_args = call.arguments
                                call_id = call.call_id
                                _LOGGER.debug(
                                    "[turn=%s] LLM tool call name=%s id=%s arguments=%r",
                                    turn_id,
                                    tool_name,
                                    call_id,
                                    tool_args,
                                )

                                if tool_name == END_CONVERSATION_TOOL_NAME:
                                    conversation_ended = True
                                    session_manager.complete_conversation(
                                        conversation_id
                                    )
                                    tool_result = {
                                        "success": True,
                                        "conversation_ended": True,
                                    }
                                elif tool_name == KEEP_LISTENING_TOOL_NAME:
                                    session_manager.request_listen(conversation_id)
                                    tool_result = {"success": True, "will_listen": True}
                                elif tool_name == PLAY_SOUND_TOOL_NAME:
                                    if not sound_responses_enabled:
                                        tool_result = {
                                            "error": "Sound responses are disabled"
                                        }
                                    elif sound_selected:
                                        tool_result = {
                                            "error": "A sound was already selected for this response"
                                        }
                                    else:
                                        pcm, tool_result = await async_sound_response(
                                            tool_args
                                        )
                                        if pcm:
                                            conversation_ended = True
                                            session_manager.complete_conversation(
                                                conversation_id
                                            )
                                            sound_selected = True
                                            text_response_parts.clear()
                                            text_response_parts.append(
                                                f"[Sound: {tool_result['sound']}]"
                                            )
                                            wav_data = pcm_to_wav(pcm, 16000)
                                elif llm_api is not None:
                                    try:
                                        tool_result = await llm_api.async_call_tool(
                                            llm.ToolInput(
                                                tool_name=tool_name,
                                                tool_args=tool_args,
                                            )
                                        )
                                    except Exception as err:  # noqa: BLE001
                                        _LOGGER.error(
                                            "Tool %s failed: %s", tool_name, err
                                        )
                                        tool_result = {"error": str(err)}
                                else:
                                    tool_result = {"error": "HA LLM API not available"}
                                tool_result = _validate_tool_results(tool_result)

                                _LOGGER.debug(
                                    "[turn=%s] LLM tool response name=%s id=%s response=%r",
                                    turn_id,
                                    tool_name,
                                    call_id,
                                    tool_result,
                                )

                                function_responses.append(
                                    LiveToolResponse(tool_name, call_id, tool_result)
                                )

                            if function_responses:
                                await session.send_tool_responses(function_responses)

                        if response.text and not sound_selected:
                            text_response_parts.append(response.text)
                        if response.audio and not sound_selected:
                            audio_response_chunks.append(response.audio)
                            resampled_pcm_chunks.append(
                                resample_24k_to_16k(response.audio)
                            )
                            wav_data = pcm_to_wav(
                                b"".join(resampled_pcm_chunks),
                                16000,
                            )
                        if response.output_transcript and not sound_selected:
                            text_response_parts.append(response.output_transcript)

                        if response.turn_complete:
                            if (
                                native_audio_model
                                and not audio_response_chunks
                                and not sound_selected
                            ):
                                _LOGGER.warning(
                                    "[turn=%s] text path turnComplete before audio; waiting",
                                    turn_id,
                                )
                                continue
                            break
                # Late transcript pieces (seen as a trailing "…, " fragment): read for up to
                # 1 s more, only when the text does not already end a sentence.
                if (
                    not sound_selected
                    and text_response_parts
                    and not _ends_sentence("".join(text_response_parts))
                ):
                    try:
                        async with asyncio.timeout(LATE_TRANSCRIPT_GRACE_SECONDS):
                            async for late in session.receive():
                                if late.output_transcript:
                                    text_response_parts.append(late.output_transcript)
                                    if _ends_sentence("".join(text_response_parts)):
                                        break
                                if late.turn_complete or late.tool_calls or late.audio:
                                    break
                    except Exception as err:  # noqa: BLE001
                        # TimeoutError is the normal end; a closed session must not
                        # fail an answer that is already complete.
                        if not isinstance(err, TimeoutError):
                            _LOGGER.debug(
                                "[turn=%s] late transcript read ended: %r", turn_id, err
                            )
                if (
                    resampled_pcm_chunks
                    and not sound_selected
                    and not is_esphome_satellite(self.hass, user_input.device_id)
                ):
                    resampled_pcm_chunks.append(b"\x00" * (16000 * 2))
                    wav_data = pcm_to_wav(
                        b"".join(resampled_pcm_chunks),
                        16000,
                    )
        except TimeoutError:
            _LOGGER.error(
                "[turn=%s] %s text path timed out", turn_id, self.integration_name
            )
            return None
        except Exception as exc:  # noqa: BLE001
            if user_message := _user_visible_api_error(exc):
                _report_api_error(
                    self.hass, self.entry, self.integration_domain, user_message
                )
                session_manager.complete_conversation(conversation_id)
                _LOGGER.warning(
                    "%s API request failed: %s", self.integration_name, user_message
                )
                return user_message
            if _is_connection_closed_ok(exc):
                _LOGGER.warning(
                    "[turn=%s] %s text path connection closed normally",
                    turn_id,
                    self.integration_name,
                )
            else:
                _LOGGER.exception(
                    "[turn=%s] error in %s text path: %s (last outgoing client message: %s)",
                    turn_id,
                    self.integration_name,
                    exc,
                    getattr(session, "last_outgoing", "unknown"),
                )
                return None

        assistant_text = "".join(text_response_parts)

        if not assistant_text:
            if conversation_ended:
                # The model ended the conversation via the end_conversation
                # tool without producing any text; that is a normal outcome.
                _LOGGER.debug(
                    "[turn=%s] live-model ended conversation without text",
                    turn_id,
                )
                assistant_text = f"{self.tts_placeholder} {turn_id}"
            else:
                _LOGGER.error(
                    "[turn=%s] live-model text path returned no usable text",
                    turn_id,
                )
                return None

        turn_store.add_audio(assistant_text, wav_data)

        _LOGGER.warning(
            "[turn=%s] conversation text path complete text_chars=%d audio_chunks=%d wav_bytes=%d elapsed=%.3fs",
            turn_id,
            len(assistant_text),
            len(audio_response_chunks),
            len(wav_data),
            time.monotonic() - started_at,
        )
        return assistant_text

    async def _async_handle_message(
        self,
        user_input: conversation.ConversationInput,
        chat_log: conversation.ChatLog,
    ) -> conversation.ConversationResult:
        """Process voice pass-through responses and typed text input."""
        entry_data = self.hass.data[self.integration_domain][self.entry.entry_id]
        turn_store = entry_data[self.turn_store_key]
        language = user_input.language or "en"
        input_text = user_input.text or ""
        current_chat_session = chat_session.current_session.get()
        conversation_id = (
            current_chat_session.conversation_id
            if current_chat_session is not None
            else user_input.conversation_id
        ) or new_conversation_id()
        session_manager = entry_data[self.session_manager_key]
        if current_chat_session is not None:
            session_manager.register_chat_session(self.hass, current_chat_session)

        _LOGGER.debug("Conversation Agent received input text: %s", input_text)

        voice_turn = turn_store.take_voice_turn(conversation_id, input_text)
        if voice_turn:
            if voice_turn.complete_conversation:
                session_manager.complete_conversation(conversation_id)
            user_transcript = input_text
            fallback_assistant_text = self._ensure_unique_tts_placeholder(
                voice_turn.assistant_text
            )
            if voice_turn.assistant_text_stream is not None:
                if not isinstance(voice_turn.audio, AudioStream):
                    raise RuntimeError("Streaming transcript has no streaming audio")
                turn_store.add_streaming_audio(
                    voice_turn.assistant_text_stream,
                    voice_turn.audio,
                )

                async def transcript_deltas():
                    """Yield the live model's response transcript into Home Assistant."""
                    yield {"role": "assistant"}
                    received_text = False
                    async for chunk in voice_turn.assistant_text_stream.async_chunks():
                        received_text = True
                        yield {"content": chunk}
                    if not received_text:
                        yield {"content": fallback_assistant_text}

                async for _content in chat_log.async_add_delta_content_stream(
                    self.entity_id,
                    transcript_deltas(),
                ):
                    pass
                assistant_text = (
                    voice_turn.assistant_text_stream.text or fallback_assistant_text
                )
            elif isinstance(voice_turn.audio, AudioStream) and follow_up_only_after_question(
                {**self.entry.data, **self.entry.options}
            ):
                # without transcripts the follow-up decision was taken
                # as soon as the first audio arrived, so a keep_listening call made a moment later or
                # while Gemini speaks never counted, and Home Assistant never listened for the answer.
                # Stream a stand-in text (speech starts at once), keep the turn open until Gemini has
                # finished this answer, then decide.
                assistant_text = f"{fallback_assistant_text} {_FOLLOW_UP_PAD}"
                if len(assistant_text) <= 60:
                    assistant_text += " " + "." * (61 - len(assistant_text))
                placeholder_stream = TextStream()
                placeholder_stream.add_chunk(assistant_text)
                placeholder_stream.finish()
                turn_store.add_streaming_audio(placeholder_stream, voice_turn.audio)
                answer_audio = voice_turn.audio
                wait_seconds = float(
                    {**self.entry.data, **self.entry.options}.get(
                        CONF_RESPONSE_TIMEOUT, DEFAULT_RESPONSE_TIMEOUT
                    )
                )

                async def placeholder_deltas():
                    """Give Home Assistant the stand-in text, then wait for the answer's end."""
                    yield {"role": "assistant"}
                    yield {"content": assistant_text}
                    if not await answer_audio.async_wait_finished(wait_seconds):
                        _LOGGER.warning(
                            "Follow-up decision: the answer did not finish within %.0f s",
                            wait_seconds,
                        )

                async for _content in chat_log.async_add_delta_content_stream(
                    self.entity_id,
                    placeholder_deltas(),
                ):
                    pass
            else:
                assistant_text = fallback_assistant_text
                turn_store.add_audio(assistant_text, voice_turn.audio)
                chat_log.async_add_assistant_content_without_tools(
                    conversation.AssistantContent(
                        agent_id=self.entity_id,
                        content=assistant_text,
                    )
                )
        else:
            session_manager.reset_conversation(conversation_id)
            user_transcript = input_text
            assistant_text = (
                await self._async_process_text_live(
                    input_text,
                    user_input,
                    conversation_id,
                )
                or self.error_response
            )
            chat_log.async_add_assistant_content_without_tools(
                conversation.AssistantContent(
                    agent_id=self.entity_id,
                    content=assistant_text,
                )
            )

        self._fire_conversation_entry(user_transcript, assistant_text)

        intent_response = IntentResponse(language=language)
        intent_response.async_set_speech(assistant_text)

        return conversation.ConversationResult(
            response=intent_response,
            conversation_id=conversation_id,
            continue_conversation=(
                session_manager.should_continue_conversation(
                    conversation_id,
                    only_after_question=follow_up_only_after_question(
                        {**self.entry.data, **self.entry.options}
                    ),
                )
            ),
        )


class GeminiLiveConversationAgent(LiveModelConversationAgent):
    """Handle pipeline handoffs through a Gemini Live session."""

    integration_name = "Gemini Live"
    conversation_event = "gemini_live_conversation_entry"
    transcribe_config_key = CONF_TRANSCRIBE_GEMINI
    default_transcribe = DEFAULT_TRANSCRIBE_GEMINI
    error_response = "Sorry, I could not get a response from Gemini Live."
    supports_search_grounding = True

    async def _async_create_client(self, api_key: str) -> GeminiLiveClient:
        """Create the Gemini provider adapter."""
        affective_dialog = bool(
            {**self.entry.data, **self.entry.options}.get(
                CONF_AFFECTIVE_DIALOG, DEFAULT_AFFECTIVE_DIALOG
            )
        )
        return await async_create_gemini_client(
            self.hass, api_key, affective_dialog=affective_dialog
        )


class GPTRealtimeConversationAgent(LiveModelConversationAgent):
    """Handle pipeline handoffs through an OpenAI Realtime session."""

    integration_name = "GPT Realtime"
    conversation_event = "gpt_realtime_conversation_entry"
    transcribe_config_key = CONF_TRANSCRIBE_GPT
    default_transcribe = DEFAULT_TRANSCRIBE_GPT
    default_system_instruction = OPENAI_SYSTEM_INSTRUCTION
    error_response = "Sorry, I could not get a response from GPT Realtime."

    async def _async_create_client(self, api_key: str) -> OpenAIRealtimeClient:
        """Create an OpenAI Realtime WebSocket client."""
        return OpenAIRealtimeClient(async_get_clientsession(self.hass), api_key)


class QwenRealtimeConversationAgent(LiveModelConversationAgent):
    """Handle typed and voice-pipeline turns through QwenCloud."""

    integration_name = "Qwen Realtime"
    conversation_event = "qwen_realtime_conversation_entry"
    transcribe_config_key = CONF_TRANSCRIBE_QWEN
    default_transcribe = False
    error_response = "Sorry, I could not get a response from Qwen Realtime."

    supported_language_codes = QWEN_SUPPORTED_LANGUAGES

    async def _async_create_client(self, api_key: str) -> QwenRealtimeClient:
        return QwenRealtimeClient(async_get_clientsession(self.hass), api_key)


class NovaBedrockConversationAgent(LiveModelConversationAgent):
    """Handle typed and voice-pipeline turns through Amazon Nova Sonic."""

    integration_name = "Amazon Nova Sonic"
    conversation_event = "nova_bedrock_conversation_entry"
    credential_config_key = CONF_AWS_SECRET_ACCESS_KEY
    transcribe_config_key = CONF_TRANSCRIBE_NOVA
    default_transcribe = False
    error_response = "Sorry, I could not get a response from Amazon Nova Sonic."
    supported_language_codes = NOVA_SUPPORTED_LANGUAGES

    async def _async_create_client(self, api_key: str) -> NovaBedrockClient:
        return NovaBedrockClient(self.hass, {**self.entry.data, **self.entry.options})


class ElevenLabsAgentsConversationAgent(LiveModelConversationAgent):
    """Handle typed and voice-pipeline turns through an ElevenLabs agent."""

    integration_name = "ElevenLabs Agents"
    conversation_event = "elevenlabs_agents_conversation_entry"
    transcribe_config_key = CONF_TRANSCRIBE_ELEVENLABS
    default_transcribe = False
    default_system_instruction = ELEVENLABS_SYSTEM_INSTRUCTION
    error_response = "Sorry, I could not get a response from ElevenLabs Agents."

    supported_language_codes = ELEVENLABS_SUPPORTED_LANGUAGES

    async def _async_create_client(self, api_key: str) -> ElevenLabsAgentsClient:
        entry_data = self.hass.data[self.integration_domain][self.entry.entry_id]
        return ElevenLabsAgentsClient(
            async_get_clientsession(self.hass),
            api_key,
            entry_data[CONF_ELEVENLABS_AGENT_ID],
            entry_data[ELEVENLABS_CACHE_KEY],
            entry_data[ELEVENLABS_CACHE_SAVE_KEY],
        )

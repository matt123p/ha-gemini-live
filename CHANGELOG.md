# Changelog

All notable changes to Gemini Live for Home Assistant are documented here.

## Unreleased

### v1.0.16b2 — Nightly beta

- Gemini Live now uses the Assist **Speech-to-text** language as a
  transcription hint. You can select Hungarian (Hungary) (`hu-HU`) for both
  speech recognition and playback. Thanks to
  [@stvoreczlaszlo](https://github.com/stvoreczlaszlo) for
  [issue #38](https://github.com/matt123p/ha-gemini-live/issues/38).
- Gemini Live 1, Gemini 4 Live and both Gemini 3.8 Live models now follow
  the Assist **Text-to-speech** language for voice replies and the requested
  language for announcements. A saved **Speech language / region** still
  takes priority. Select **Use Home Assistant language** to clear it.

### v1.0.16b1 — Nightly beta

- The [nightly workflow](https://github.com/matt123p/ha-gemini-live/actions/workflows/nightly-beta.yml)
  checks for integration changes daily at 02:17 UTC. It publishes a beta
  after tests and validation pass. Stable updates remain the default.
- Gemini Live can now read satellite announcements, conversation opening
  messages and `tts.speak` text in the configured voice. Thanks to
  [@oerlich](https://github.com/oerlich) for
  [PR #35](https://github.com/matt123p/ha-gemini-live/pull/35).
- **Enable text-to-speech announcements** is off by default. Turn it on
  under **Model settings** for a Gemini entry. Each uncached announcement
  sends the text to Google, counts toward usage budgets and may incur charges.
  Other providers keep their existing playback behaviour.
- Slow playback no longer triggers the Gemini response timeout. Failed,
  incomplete or over-budget announcements report an error so Home Assistant
  can retry the same message without replaying cached silence.
- Added **OpenAI GPT Live** alongside GPT Realtime, with native Assist audio,
  delegated Home Assistant tools, optional web search and separate tracking
  for voice duration, delegated tokens and tool calls. Thanks to
  [@protyposis](https://github.com/protyposis) for
  [PR #37](https://github.com/matt123p/ha-gemini-live/pull/37).
- GPT Live closes false wakes five seconds after microphone input ends if
  no speech, reply or delegated work is detected. **Keep session during
  playback** is off by default. Set **Local context expiry** to zero to
  disable both history and connection reuse.
- GPT Live no longer waits for interrupted work before finishing a new
  reply. Late usage reports still count. Assist matches native audio to the
  specific pipeline run, even when two satellites receive identical replies.
- **First reply timeout** limits the wait after recognized speech to 10
  seconds by default. **Reply pause** allows five seconds between speech
  fragments by default. Both settings are adjustable under **Model settings**.
- GPT Live releases held connections early when a satellite reports that
  playback has finished.

## 1.0.15

### Clearer speech at the satellite’s playback rate

Thanks to [@oerlich](https://github.com/oerlich), author of
[PR #36](https://github.com/matt123p/ha-gemini-live/pull/36), for tracing
the hiss on “s” sounds to aliasing, proposing a Kaiser-windowed filter and
testing it on speakers.

- Voice and typed replies now use the satellite’s preferred playback rate.
  Matching PCM passes through unchanged.
- A streaming polyphase filter handles every rate conversion, including
  48 to 24 kHz and 44.1 to 16 kHz. It suppresses aliasing when downsampling
  and keeps the filter history across audio chunks.
- Barge-in clears pending audio from the interrupted reply and keeps the
  same playback rate for the replacement speech or sound cue.

### Voice entities

- All providers fall back to “Text to speech” when Home Assistant cannot
  find a translated engine name, so replies still play.
- Moved Gemini voice discovery off Home Assistant’s event loop and fixed a
  warning about how the integration registers the device manufacturer.
- Grouped speech-to-text, text-to-speech and conversation entities with
  their entry’s usage sensors. They now have translated names and retain
  their existing unique IDs. Thanks to
  [@Desmond-Dong](https://github.com/Desmond-Dong) for the entity naming
  changes in [PR #34](https://github.com/matt123p/ha-gemini-live/pull/34).

### Usage sensors and optional budgets

Thanks to [@Desmond-Dong](https://github.com/Desmond-Dong) for proposing
usage sensors and budget protection in
[PR #33](https://github.com/matt123p/ha-gemini-live/pull/33).

- Added diagnostic sensors for each integration entry. All providers share
  request and connection counts, timing and budget status. Token sensors
  appear when the provider reports usage.
- Added optional daily and monthly limits, local cost estimates in Home
  Assistant's currency and notifications at 80% and 100%. Changing the
  model or API key preserves the budget.

### Adaptive follow-up silence detection

Thanks to [@gabotechs](https://github.com/gabotechs) for identifying why
satellites could stay in “Thinking” after a silent follow-up and for proposing
a microphone level check with buffered audio in
[PR #31](https://github.com/matt123p/ha-gemini-live/pull/31).

- Added **Follow-up sensitivity** with High, Normal, Low and Off (default).
  The first command streams normally and sets the speech and background
  levels used to filter follow-ups on the same device in that conversation.
- The integration keeps 300 ms of audio before speech starts to preserve
  the beginning of short replies. With barge-in enabled, filtered follow-ups
  end silently after nine seconds if no speech is detected.

### Follow-up listening, timeouts and memory use

Thanks to [@imalleyesandears](https://github.com/imalleyesandears) for
identifying the issues behind these three fixes and sharing their testing
in [PR #27](https://github.com/matt123p/ha-gemini-live/pull/27).

- Conditional follow-ups now count `keep_listening` calls made during a
  spoken reply, even when response transcription is off.
- Typed and voice requests now share the configured response inactivity
  timeout. The default is 60 seconds. Saved settings are preserved.
- Unclaimed conversation and TTS results expire after two minutes, even
  when no new request arrives. Each integration entry keeps at most 20
  pending results.

### Qwen China and Chinese translations

Thanks to [@Desmond-Dong](https://github.com/Desmond-Dong) for both changes
in [PR #32](https://github.com/matt123p/ha-gemini-live/pull/32).

- Added **Qwen China** as a new provider. It uses the China mainland Qwen
  Omni Realtime endpoint (Beijing region) from the Alibaba Cloud console,
  while the existing QwenCloud provider keeps using the international
  endpoint. Models, voices, tool calling, barge-in, and transcripts work the
  same on both. Existing Qwen entries are unaffected.

- Added Simplified Chinese (`zh-Hans`) and Traditional Chinese (`zh-Hant`)
  translations for the config flow, options flow, error messages, and repair
  issues.

### Other changes

- Strengthened the prompt and `keep_listening` tool description for conditional
  follow-ups. The assistant is now instructed to clarify ambiguous requests
  and call `keep_listening` before speaking whenever it expects a reply.

- Added Gemini Live 1 (`gemini-live-1`), Google's successor to Gemini 4 Live.
  It shares Gemini 4 Live's **Minimal** (default), **Low**, **Medium**, and
  **High** thinking levels, speech language or region choice, extended voice
  library, and tool-call handling.
  [@srwi](https://github.com/srwi) implemented support and added tests in
  [PR #26](https://github.com/matt123p/ha-gemini-live/pull/26).
  [@reefbarman](https://github.com/reefbarman) contributed the documentation
  and tested on a Voice PE and Echo Dot 3 in
  [PR #28](https://github.com/matt123p/ha-gemini-live/pull/28).

- Replaced the AWS Bedrock SDK with a direct HTTP/2 client for Nova Sonic.
  Installing Gemini Live no longer downgrades the AWS CRT dependency used by
  LG ThinQ. Existing Nova credentials and model selections still work with
  the same Bedrock endpoint.
  [Issue #25](https://github.com/matt123p/ha-gemini-live/issues/25)

## 1.0.14

- Added **Amazon Nova (Bedrock)** as an Assist provider. Nova 2.5 Sonic is the
  default, and Nova 2 Sonic is also available. Both models support voice and
  typed turns, streamed spoken replies, and Home Assistant tool calls. Setup
  requires AWS IAM credentials and a supported Bedrock region. This provider
  does not accept API keys from nova.amazon.com.
  [Issue #23](https://github.com/matt123p/ha-gemini-live/issues/23)

- Added Gemini 4 Live with **Minimal** (the fast default), **Low**, **Medium**,
  and **High** thinking levels. With background thinking enabled, Assist keeps
  the turn open through interim spoken updates while Gemini finishes reasoning.
  The speech language or region dropdown for Gemini 4 Live and Gemini 3.8 Live
  includes **Use Gemini's default** to clear the selection. The opt-in extended
  voice library on Gemini 4 Live filters voices by the selected language or
  region. [Issue #24](https://github.com/matt123p/ha-gemini-live/issues/24)

## 1.0.13

- Added an optional **Listen for a follow-up only when the model needs more info**
  setting for Gemini, OpenAI, QwenCloud, and ElevenLabs Agents. When enabled,
  replies return the satellite to wake-word mode unless the model calls
  `keep_listening` before the continuation decision is handed to Home Assistant.
  This reduces unintended follow-up turns from room noise or a TV. Disabled by
  default, preserving existing follow-up behaviour. Added voice-handoff and
  typed-conversation regression tests and documented the tool-call timing limit.
  Refs [PR #20](https://github.com/matt123p/ha-gemini-live/pull/20).
  Thanks to [@oerlich](https://github.com/oerlich).

## 1.0.12

- Documented setup for Gemini, OpenAI, QwenCloud, and ElevenLabs Agents,
  including API-key links and matching Assist pipeline entities.

- Fixed Gemini voice turns sometimes timing out without a reply when server
  speech detection misses a short command or speech over background music.
  With barge-in disabled, use Home Assistant's turn boundaries and explicit
  Gemini activity signals. Typed Gemini turns use explicit client content
  completion in this mode. Fixes #19.
  Thanks to [@oerlich](https://github.com/oerlich).

- Bound provider connection cleanup to three seconds so a stalled WebSocket
  close cannot block follow-up requests. Streamed transcripts can progress
  before TTS begins consuming audio, preventing an audio-buffer deadlock.
  Delayed responses still use the configured inactivity timeout (30 seconds
  by default); early silence detection requires an explicit provider signal.
  Refs #16. Thanks to [@humani1](https://github.com/humani1).

- Preserve the live model's native 24 kHz response audio when barge-in and
  sound responses are both disabled, avoiding the integration's 16 kHz
  downsampling. Barge-in and sound responses continue to use 16 kHz. Refs #17.
  Thanks to [@humani1](https://github.com/humani1).

- Added ElevenLabs Agents as a provider for voice and typed conversations,
  with ElevenLabs voices (including your own designed or cloned voices), a
  selectable agent LLM, streaming audio, and Home Assistant function calling.
  The integration creates a dedicated agent per config entry, mirrors the
  selected Home Assistant tools as ElevenLabs client tools, and deletes both
  when the entry is removed. Failed cleanup retains the tool IDs and reports
  a warning so cloud resources are not silently forgotten. Barge-in is not
  offered for this provider yet. Refs #14.
  Thanks to [@seybsen](https://github.com/seybsen).
- Added a provider-neutral `no_speech` live event. When a provider reports that
  the user stayed silent, the voice turn stops listening right away and ends as
  "no text recognized" instead of waiting for Core's 15-second VAD timeout.

- Added QwenCloud Omni Realtime as a provider for voice and typed conversations,
  streaming audio, Home Assistant function calling, and barge-in. Supports
  Qwen3.8 Omni Flash and Qwen3.5 Omni Plus/Flash Realtime, including the documented
  2026-03-15 snapshots. Models without function calling are excluded.

- Added actionable API quota errors and Repairs issues for voice and typed
  conversations, with links to check Google AI limits, usage, and billing.
  Generic quota errors no longer imply that billing credit is exhausted, and
  provider-limit Repairs issues clear after a successful connection. Refs #13.
- Fixed normal WebSocket closures wrapped by the Google SDK being logged as
  unexpected errors. Preserve any usable response, retire closed sessions, and
  handle typed-conversation connection failures before a session is available.
- Close wake-word turns silently when the live model recognizes no speech,
  instead of surfacing a speech-to-text error on the remote satellite.
- Wait for a pending model response when a barge-in microphone stream closes
  before any reply audio arrives, including on a new request after silence.
- Simplified `play_sound` to a tool with no arguments that plays only the `done`
  cue. Removed the other sound assets and choices from the API.
- Successful sound responses now end both voice and typed conversations, just
  like `end_conversation`. Failed sound calls leave the conversation open.

## 1.0.11

- Added a `play_sound` model tool for nonverbal responses: `ok`, `done`,
  `complete`, `cancelled`, `bad`, and `good`. Bundled beep cues are generated
  statically with Python and played through the existing STT/TTS audio handoff
  instead of model speech, with support for typed conversations as well.
  Enable the optional **Sound responses** setting to expose the tool; it is
  disabled by default.
- Fixed voice turns being processed twice after Core's pipeline refactor by
  resolving the active STT run from its event engine rather than its removed
  provider attribute.
- Fixed buffered TTS audio and fallback silence being rejected by ESPHome
  during barge-in playback by sending an unknown-length WAV header.
- Fixed Home Assistant Core 2026.10 tool calls failing with a Gemini
  `FunctionResponse` validation error. Convert `llm.ToolResult` to JSON before
  sending it to the provider, preserve failed-call information, and continue
  supporting dictionary results from older Core versions. Fixes #12.
- Fixed the Gemini receiver closing after a normal `turnComplete` in barge-in
  mode. Keep listening across completed provider turns until the pipeline
  closes or cancels the microphone stream, allowing interruptions during
  satellite playback and subsequent user utterances.
- Corrected audio-sender cancellation logs to report whether a response has
  started, rather than attributing every cancellation to the model replying.
- Preserved completed live sessions between voice turns so continued
  conversations retain their context, while discarding unfinished turns.
- Strengthened Google Search grounding instructions to encourage proactive
  searches for external facts and current information when web search is enabled.

## 1.0.10

- Require `google-genai>=2.25.0` so the SDK follows Home Assistant updates
  and resolve the hassfest requirements conflict.

- Added a configurable response inactivity timeout, from 15 to 120 seconds. The
  existing 30-second behavior remains the default for existing entries.
- Fixed Gemini responses being interrupted when barge-in was disabled on
  satellites that continue sending microphone audio as the model starts its
  response, notably the ESP32 S3 Box 3. The Gemini session now explicitly uses
  `NO_INTERRUPTION` unless barge-in is enabled. Non-barge-in turns also keep
  consuming microphone input until Home Assistant's external VAD closes the
  stream, ensuring remote satellites receive `STT_VAD_END` and the provider
  receives the matching audio-stream end signal. Playback is not released until
  external VAD has closed that stream, preventing satellites from stalling when
  Gemini starts answering before Core finishes its STT stage. VAD negotiation
  and runtime behavior now use the same effective barge-in capability, including
  on Core versions without TTS interruption support. Timed-out or unusable live
  sessions are discarded so delayed responses and tool calls cannot leak into a
  later continued-conversation turn. Fixes #11.
- Removed the `Show text` setting and integration-owned `show_text` tool. Screen
  display behavior belongs in the remote satellite or client rather than the
  live-model tool API.
- Added a multi-select for Home Assistant LLM APIs to setup, reconfigure, and
  options screens. Third-party APIs such as AI Memory's Memory Management can
  now be enabled alongside Assist, and their tools and prompt are passed to
  both voice and typed live-model conversations. Assist is selected by default
  for new entries and existing entries upgraded from 1.0.9.

## 1.0.9

- Corrected Affective Dialog support: the option is now offered only for
  `gemini-2.5-flash-native-audio-preview-12-2025`, the only configured model
  that accepts it. The integration uses the `v1beta` API and sends
  `enable_affective_dialog` inside `generation_config`. The option is removed
  from Gemini 3.8 and Gemini 3.1 configurations because those models reject it
  with websocket close code 1007.
- Barge-in no longer fails setup on Home Assistant Core builds without TTS
  interruption support. The option is hidden from the config and options flows,
  any stored barge-in setting is ignored at runtime, and the previous
  `ConfigEntryError` was removed.
- Barge-in playback now requests uncached Core TTS streaming so interruption
  control messages reach compatible satellites immediately.
- Added `gemini-3.8-live-extended-thinking`, including its asynchronous tool
  declarations, configurable low/medium/high thinking level, and
  multi-utterance interaction lifecycle, and changed model selection to a
  dropdown. Model-specific settings are hidden when they do not apply.
- Added optional native Google Search grounding for every available Gemini Live
  model. This can run alongside Home Assistant Assist function tools and
  replaces the separate search-agent workaround for Gemini entries. When
  enabled, the system instruction now explicitly directs Gemini to use Search
  for current, changing, or explicitly requested online information.
- Preserve the originating Assist pipeline context for voice-triggered tool
  calls, so Home Assistant can retain satellite and pipeline provenance in
  downstream service calls and Logbook activity. Unavailable or invalid
  pipeline contexts continue to use an anonymous fallback.
- Fixed typed text turns failing with "live-model text path returned no usable
  text" when the model ended the conversation via `end_conversation` without
  producing any text. The text path now returns the unique `-- gemini live --`
  pipeline placeholder for that turn instead of the generic error response.

## 1.0.8

- Barge-in now keeps listening for the whole pipeline run: microphone audio
  continues to be forwarded after the model finishes a turn, so the user can
  interrupt while a response is still playing, and a follow-up run reuses the
  same provider session.
- Bound the response audio buffered between the live model and Home Assistant
  to roughly 200 milliseconds with producer backpressure, so a barge-in
  interruption discards almost all queued output and playback stops quickly.
- Preserve the 24-to-16 kHz resampler phase across provider audio packets and
  remove per-packet warning logs, preventing discontinuities and bursty
  playback during long streamed responses.
- Added `gemini-3.8-live` as a model choice. Tool declarations sent to it pin
  synchronous (blocking) function calling, preserving the integration's
  request/execute/respond flow on models that default to asynchronous
  execution.
- Added the initial Affective Dialog option. Model compatibility was corrected
  in version 1.0.9.
- Embedded the unique per-turn id in the pipeline placeholder whenever no
  input transcript is available, so Home Assistant's TTS message cache can no
  longer replay an earlier turn's audio.

## 1.0.7

- Encourage Gemini Live and OpenAI GPT Realtime to call `show_text` before
  speaking for detailed or information-dense answers, followed by a concise
  spoken summary.
- Removed the instruction that made short commands such as "stop" prioritize
  stopping an actively ringing alarm or timer.
- Fixed OpenAI GPT Realtime rejecting Home Assistant tools such as
  `HassStartTimer` whose parameter schemas use a top-level union.

## 1.0.6

- Added OpenAI GPT Realtime as a provider option with provider-specific models,
  voices, credentials, response transcription, and native audio streaming.
- Factored the live-model protocol into a provider-neutral contract, with peer
  Gemini SDK and OpenAI WebSocket adapters sharing the conversation, Assist tool,
  session, STT, and TTS pipeline logic.
- Kept existing config entries backward compatible by treating entries without
  a provider field as Google Gemini.
- Close provider sessions immediately after `end_conversation`, and evict sessions
  when their audio sender or response receiver reports a transport failure.
- Use the existing `-- gemini live --` pipeline placeholder for both providers so
  remote satellites can filter one consistent marker.
- Make OpenAI GPT Realtime call `end_conversation` before a farewell, so Home
  Assistant reliably stops listening when the user finishes the conversation.
- Tune OpenAI GPT Realtime responses for a balanced voice style: direct and
  concise by default, while preserving useful context and detail when needed.

## 1.0.5

- Fixed Home Assistant script parameters being omitted from Gemini tool
  declarations on newer Home Assistant releases.
- Retained schema-conversion compatibility with older Home Assistant releases.

## 1.0.4

- Added the satellite's device ID to the LLM context for voice turns so Home
  Assistant tells Gemini which area the microphone is in, and lets generic
  commands like "turn on the lights" target that area automatically.
- Added a user-visible response when the configured Google AI project exceeds
  its monthly spending cap, instead of failing the Assist pipeline silently.
- Added a persistent Home Assistant Repairs issue with a link to Google AI
  Studio. The issue clears automatically after Gemini Live reconnects.
- Added detailed debug logging for LLM tool calls and their responses in both
  voice and typed conversation paths.
- Removed obsolete instructions for patching Home Assistant Core now that the
  low-latency change is included upstream.

## 1.0.3

- Added an optional `show_text` tool so Gemini can display formatted text when
  response transcription is disabled.
- Kept conversation completion state isolated to the specific conversation
  that invoked `end_conversation`.
- Expanded setup and troubleshooting documentation.

## 1.0.2

- Added an `end_conversation` callback that lets Gemini tell Home Assistant when
  to stop listening for follow-up requests. Completion state is tracked
  independently for each conversation.
- Made short opening commands such as "stop" prioritize stopping an actively
  ringing alarm or timer before ending the conversation.
- Documented the Home Assistant Core custom-component override that reduces
  response latency on ESPHome Assist satellites.

## 1.0.1

- Fixed HACS and Hassfest validation metadata.

## 1.0.0

- Added Gemini Live speech-to-text, conversation, and cached native-audio
  text-to-speech entities.
- Added HACS metadata, brand assets, translations, validation workflow, and
  installation documentation.

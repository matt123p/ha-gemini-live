# Gemini Live, GPT Live, GPT Realtime, Qwen Realtime, Amazon Nova Sonic, and ElevenLabs Agents for Home Assistant

[![Validation](https://img.shields.io/github/actions/workflow/status/matt123p/ha-gemini-live/validate.yml?branch=main&label=validation)](https://github.com/matt123p/ha-gemini-live/actions/workflows/validate.yml)
[![GitHub release](https://img.shields.io/github/v/release/matt123p/ha-gemini-live)](https://github.com/matt123p/ha-gemini-live/releases)
[![License](https://img.shields.io/github/license/matt123p/ha-gemini-live)](LICENSE)

This custom Home Assistant integration connects the Home Assistant voice pipeline
directly to Google Gemini Live, OpenAI GPT Live, OpenAI Realtime, QwenCloud Omni Realtime,
Amazon Nova Sonic, or
ElevenLabs Agents.

Doing this has the advantage of reducing the time it takes to reply because the 
Speech-to-text and the Text-to-speech are done natively by the Live model.

It streams microphone audio to the selected provider, lets the model call Home
Assistant's exposed Assist tools, and plays the native spoken response back through
the pipeline. This bypasses separate Speech-To-Text (STT) and Text-to-Speech (TTS)
cloud calls.

**NOTE:** The model transcribes the user's speech, but response transcription is
optional. Enabling it can delay the start of playback in Home Assistant.

> [!IMPORTANT]
> This is an independent community integration. It is not the official Home
> Assistant Google Gemini integration and is not affiliated with Google, Google
> DeepMind, OpenAI, or the Open Home Foundation.


## How It Works

A normal Assist pipeline has three separate stages:

1. Speech-to-text turns microphone audio into text.
2. A conversation agent handles the text and returns response text.
3. Text-to-speech synthesizes that response for playback.

The integration deliberately bends that arrangement:

1. The selected live STT entity doesn't perform Speech-to-text but instead streams
   the microphone audio to the selected realtime provider.
2. In the same live turn, the model transcribes the user, calls any required Home
   Assistant Assist tools, and starts producing native audio.
3. The conversation entity passes a provider-specific, per-turn placeholder through
   Home Assistant. The unique ID prevents Home Assistant's
   persistent TTS cache from replaying audio from an earlier turn.
4. The matching TTS entity streams the native audio from that live turn.

This design avoids sending the request through separate STT, LLM, and TTS cloud
calls.

Most live connections are kept open per Home Assistant conversation ID.
Follow-up turns in the same conversation reuse the existing Live session, while
a new conversation receives a separate session. Home Assistant expires inactive
conversation sessions after its configured chat-session timeout, at which point
the matching Live connection is closed.

The shared pipeline talks to a provider-neutral live session contract. Google
Gemini SDK details live in `gemini.py`, OpenAI WebSocket details in
`openai.py` (Realtime) and `openai_live.py` (Live),
QwenCloud WebSocket details in `qwen.py`, Nova Sonic events in `nova.py`,
signed HTTP/2 streaming in `nova_stream.py`,
and ElevenLabs Agents details in `elevenlabs.py`. Provider protocol details stay outside
the shared STT, conversation, or session-manager code.

## Provider setup

After [installing the integration](#installation), open **Settings > Devices &
services > Add integration**, search for **Gemini Live**, and choose your provider.
Use the instructions below to prepare its API key and select a model and voice.
Then [create an Assist pipeline](#create-an-assist-pipeline) using all three
matching entities from that provider's config entry. You can add separate entries
and assistants for different providers.

### Google Gemini setup

1. Follow Home Assistant's [Gemini API-key instructions](https://www.home-assistant.io/integrations/google_generative_ai_conversation/#generate-an-api-key).
2. Add **Gemini Live**, choose **Google Gemini**, and enter the key.
3. Select a Live model and voice. **Gemini 4 Live** and **Gemini Live 1** use
   Google's fast default mode for voice replies and smart-home commands.
   Submit again if the form refreshes to show model-specific options.
4. Keep **Assist** selected under **LLM APIs** to enable Home Assistant control,
   and submit the form.
5. Select the matching **Gemini Live** conversation, STT, and TTS entities in
   your Assist pipeline.

In your Assist pipeline, choose the **Speech-to-text** language you speak
and the **Text-to-speech** language you want to hear. For Hungarian, select
Hungarian (Hungary) (`hu-HU`) in both. Gemini uses the input language as a
transcription hint. It can still misidentify speech. If no input language is
available, Gemini detects it automatically.

Gemini Live 1, Gemini 4 Live and both Gemini 3.8 Live models use the pipeline's
text-to-speech language for voice replies. Standalone announcements use the
language of the TTS request. A saved **Speech language / region** overrides
both. Select **Use Home Assistant language** to clear the override. If no
reply language is available, Gemini uses its default.

On Gemini Live 1 and Gemini 4 Live, enable **Use the extended voice library** and submit the form to load Google's
preset voices. After changing the locale, submit to refresh the voice picker,
then choose a voice and save.

Your account and region need access to the selected Live model. See Google's
[available regions](https://ai.google.dev/gemini-api/docs/available-regions),
[API pricing](https://ai.google.dev/gemini-api/docs/pricing), and
[rate limits](https://ai.google.dev/gemini-api/docs/rate-limits).
The [official Gemini integration](#recommended-set-up-both-integrations) can
also be useful for checking the key and Home Assistant control first.

When an Assist satellite using Gemini Live reports a wake word, the integration
automatically opens a connection to reduce response latency. The satellite must
expose an event entity with `detected` and either `answered_elsewhere` or
`no_speech`. If ESPHome wake words can select different pipelines, the integration
waits for the normal voice turn. Even a false detection can send session settings
and tool definitions to Gemini. Microphone audio starts with the normal voice
turn. Only a turn from the same device with matching settings can claim the
connection. Unused connections expire after 8 seconds.

### OpenAI GPT Realtime setup

1. Follow Home Assistant's [OpenAI API-key and billing instructions](https://www.home-assistant.io/integrations/openai_conversation/#prerequisites).
2. Add **Gemini Live**, choose **OpenAI GPT Realtime**, and enter the key.
3. Select a Realtime model and voice from the offered choices. The integration
   currently defaults to `gpt-realtime-2.1` and the `marin` voice.
4. Keep **Assist** selected under **LLM APIs** to enable Home Assistant control,
   and submit the form.
5. Select the matching **GPT Realtime** conversation, STT, and TTS entities in
   your Assist pipeline.

This provider uses OpenAI's Realtime API. Setup requires an OpenAI API key and
available API quota; this integration does not offer ChatGPT sign-in. Check your
[API usage](https://platform.openai.com/usage) and
[Realtime pricing](https://developers.openai.com/api/docs/pricing).

### OpenAI GPT Live setup

1. Follow the OpenAI API-key and billing instructions above.
2. Add **Gemini Live**, choose **OpenAI GPT Live**, and enter the key. The defaults
   are `gpt-live-1.2`, the `marin` voice, and `gpt-6-luna` for delegated work.
3. Keep **Assist** selected under **LLM APIs** for Home Assistant control and use
   the matching **GPT Live** conversation, STT, and TTS entities in your pipeline.

GPT Live waits for 60 ms above the microphone threshold before opening a
paid session. The initial threshold is 0.1% of full scale. With **Follow-up
sensitivity** enabled, subsequent requests use the speech and noise levels
measured during the first command when those measurements are reliable.

After the microphone stops, GPT Live waits up to five seconds if there is no
transcript, reply or delegated work. Background speech can still produce a
transcript. **First reply timeout** limits the wait for a response in that
case and for other recognized voice requests. It defaults to 10 seconds and
cannot exceed **Response inactivity timeout**. Delegated work has its own
deadline.

The [Live WebSocket](https://developers.openai.com/api/reference/resources/live/primary-websocket)
delivers transcript fragments without a turn boundary. **Reply pause** sets
how long to wait after the last audible speech or reply text before ending
the turn. The default is five seconds. Increase it up to 15 seconds if the
speaker pauses mid-sentence. Longer waits can increase latency and cost.

**Local context expiry** defaults to 15 minutes. Set it to zero to disable
both local recall and connection reuse. With recall enabled, a new request
from the same satellite and user can interrupt an active reply. After a
cancellation, GPT Live can hold the connection for up to three seconds while
waiting for replacement speech.

**Keep session during playback** is off by default. Enabling it with recall
allows interruptions to reuse the connection during estimated playback.
When a satellite changes from responding to idle, the held connection closes.
An audio-duration estimate with a one-second margin limits the hold even if
the satellite does not report completion. The maximum is 15 seconds. This may increase active voice charges.
Audio already sent to a satellite depends on its player, and late interruptions
may need a new connection.

For the earliest spoken progress on satellites that fetch streaming TTS, leave
**Transcribe replies** off. With transcripts enabled, Assist can wait for more
than 60 characters before notifying the satellite to fetch the audio. A short
acknowledgment can therefore be delivered together with the final reply.

OpenAI bills active voice time separately from
[delegated work](https://developers.openai.com/api/docs/guides/live-delegation);
see [Live session pricing](https://developers.openai.com/api/docs/pricing#live-session-duration).

### QwenCloud setup

For a mainland China account in the Beijing region, choose **Qwen China**
instead of **QwenCloud** and use the key for that region. The model and voice
choices are the same. Existing QwenCloud entries use the international endpoint.

1. Sign in to the [QwenCloud console](https://home.qwencloud.com/) and follow
   the [first API call guide](https://docs.qwencloud.com/developer-guides/getting-started/first-api-call)
   to create an API key and prepare your account for API usage.
2. Add **Gemini Live**, choose **QwenCloud**, and enter the key.
3. Select a realtime model and voice. The defaults are
   `qwen3.8-omni-flash-realtime` and `Tina`.
4. Keep **Assist** selected under **LLM APIs** to enable Home Assistant control,
   and submit the form.
5. Select the matching **Qwen Realtime** conversation, STT, and TTS entities in
   your Assist pipeline.

The Qwen provider supports only models with documented function calling:

- `qwen3.8-omni-flash-realtime` (default)
- `qwen3.5-omni-plus-realtime`
- `qwen3.5-omni-flash-realtime`
- The `2026-03-15` snapshots of the two Qwen3.5 models

Older Omni Turbo and Qwen3 Omni Flash Realtime models are excluded because they
do not support function calling. See the [model capability table](https://docs.qwencloud.com/developer-guides/speech/s2s-models).
Select the matching **Qwen Realtime** STT, conversation, and TTS entities in your
Assist pipeline. These share the existing audio handoff and conversation-session
lifecycle. Typed conversations, Assist function calls, optional response
transcripts, and experimental barge-in use the same pipeline as the other providers.

The adapter connects to
`wss://maas.qwencloudapi.com/api-ws/v1/realtime` using Bearer authentication and
the configured model. Audio input is raw 16 kHz mono PCM16; native output is
24 kHz PCM16. Qwen3.8 uses nested audio settings, while Qwen3.5 uses its documented
flat audio fields. No additional SDK is required; the adapter uses Home
Assistant's existing aiohttp session. [Protocol reference](https://docs.qwencloud.com/api-reference/real-time-multimodal/client-events).

Only Home Assistant function tools are exposed. Qwen's native web search and
hosted MCP tools are not enabled. The Google-specific grounding, thinking, and
affective-dialog settings are hidden for Qwen. As with other cloud providers,
microphone audio, typed messages, tool schemas, and tool results are sent to Qwen.

### Amazon Nova Sonic setup

Gemini Live connects directly to Amazon Bedrock Runtime over HTTP/2. It does
not install the AWS SDK or change the AWS CRT package used by LG ThinQ.
Existing Nova entries keep their settings.

AWS Free Tier and promotional credits use the same setup. Check that your
account can invoke the selected model and that your credits cover its usage.
AWS controls eligibility and billing. There is no free-only switch in Gemini Live.
See [AWS account plans](https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/free-tier-plans.html).

1. In Amazon Bedrock, choose a region where your account can access **Nova 2 Sonic**
   or **Nova 2.5 Sonic**. Use an AWS IAM identity allowed to call
   `bedrock:InvokeModel` on the selected model.
   [Bedrock IAM permissions](https://docs.aws.amazon.com/service-authorization/latest/reference/list_bedrock.html)
2. Add **Gemini Live**, choose **Amazon Nova (Bedrock)**, and enter the AWS
   access key ID and secret access key. Supply the session token if the credentials
   are temporary and update them when they expire. The
   [bidirectional streaming API](https://docs.aws.amazon.com/bedrock/latest/userguide/models-api-compatibility.html)
   requires AWS credentials. A standalone Bedrock API key or nova.amazon.com
   developer key cannot authenticate a Sonic stream.
3. Select the model, AWS region, and voice. Select **Assist** under **LLM APIs**
   for smart-home control.
4. Select the matching **Amazon Nova Sonic** conversation, STT, and TTS entities
   in your Assist pipeline.

### ElevenLabs Agents setup

Choose **ElevenLabs Agents** to answer with an ElevenLabs voice, including
voices you designed or cloned in your ElevenLabs account. Unlike the other
providers, ElevenLabs Agents is not a single speech-to-speech model: ElevenLabs
transcribes the user, asks the LLM you select, and synthesizes the reply,
all inside one streaming session. That is why the **Live model** setting picks
the agent's LLM rather than an audio model.

1. Get an [ElevenLabs API key](https://elevenlabs.io/app/settings/api-keys).
   See Home Assistant's [ElevenLabs account and API-key prerequisites](https://www.home-assistant.io/integrations/elevenlabs/#prerequisites).
   For this integration, the key needs to list your voices and create,
   read, update, and delete Agents and their client tools, as well as start
   agent conversations. See [ElevenLabs API-key permissions](https://elevenlabs.io/docs/overview/administration/workspaces/api-keys).
2. Add **Gemini Live**, choose **ElevenLabs Agents**, enter the key, and select
   an LLM. The offered models, led by the inexpensive default
   `gemini-3.1-flash-lite`, started speaking about two seconds after a
   tool-calling smart-home request in testing; any other LLM ID from the
   [ElevenLabs Agents documentation](https://elevenlabs.io/docs/eleven-agents/customization/llm)
   can be typed in.
3. Submit once. The integration checks the key and shows your account's
   voices; pick one and submit again.
4. Keep **Assist** selected under **LLM APIs** to enable Home Assistant control.
   Select the matching **ElevenLabs Agents** STT, conversation, and TTS entities
   in your Assist pipeline.

The integration manages these objects in your ElevenLabs account:

- **One agent per config entry**, named `Home Assistant (<entry title>)`. It
  fixes the audio formats (16 kHz PCM in, 24 kHz PCM out), the turn timing, and
  the agent language, which follows Home Assistant's language. These settings
  are reapplied whenever the entry is set up, so updates of this integration
  reach existing agents. The system instruction, LLM, voice, and the turn's
  tools are sent with each conversation, so changing them in Home Assistant
  needs no dashboard edits. Reconfiguring the entry repairs the agent, or
  creates a new one if it was deleted.
- **One client tool per Home Assistant tool.** ElevenLabs only lets an agent call
  tools that are attached to it, so the Assist tools are mirrored as client
  tools and attached to the agent; each conversation selects the ones of its
  own turn. They are only created or updated when Home Assistant's tool
  definitions change, for example after exposing a script, and are attached
  again if they were removed from the agent in the dashboard. Home Assistant
  still executes every call.

Removing the config entry deletes the agent and its tools. ElevenLabs bills
agent conversations per connected minute, plus the LLM it uses; see
[ElevenLabs pricing](https://elevenlabs.io/pricing). To avoid paying for idle
connections, a session is closed 20 seconds after a reply has finished. A
follow-up within that time keeps the conversation's context; a later question
starts a new ElevenLabs conversation. Barge-in is not offered for
this provider yet. Expressive voice models speak audio tags such as `[happy]`
as emotion; the tags are removed from response transcripts.

When a continued conversation gets no answer, ElevenLabs takes the silent turn
after 4 seconds (8 seconds right after the wake word) and would ask whether
you are still there. The integration drops that question and ends the
pipeline run as "no text recognized", which voice satellites treat as silence.

## Difference From The Official Gemini Integration

Home Assistant includes an official
[Google Gemini integration](https://www.home-assistant.io/integrations/google_generative_ai_conversation/).
Gemini Live can be used side-by-side with the official integration.

| Capability | Gemini Live, this repository | Official Google Gemini integration |
| --- | --- | --- |
| Primary goal | Native, end-to-end Gemini Live voice turns | General Gemini conversation and content generation |
| Microphone audio | Streamed directly into a Gemini Live session | Uses the normal Assist pipeline before the conversation agent |
| Spoken reply | Native audio returned by the same Live session | Provides a standalone Google Gemini TTS entity |
| Home control | Calls the Home Assistant Assist LLM API tools | Can control Home Assistant through configured LLM APIs |
| Barge-in | Experimental; supported with the required Home Assistant Core interrupt path and a compatible full-duplex satellite | Not provided by the integration |
| Typed conversation | Supported (but not recommended - use the offical Gemini integration instead) | Supported |
| Standalone TTS | Optional for Gemini Live, off by default | Supported with `tts.speak`, including voice options |
| Image/PDF analysis | Not supported - Use the offical Gemini integration instead | Supported by the `generate_content` action |
| Google Search option | Native Live API Search grounding, enabled per entry | Google Search support for its configured conversation models |
| Model stability | Includes stable Gemini 3.8 Live models and legacy preview models | Offers the models and settings supported by Home Assistant Core |
| Support channel | Community repository issues | Home Assistant Core issue tracker and documentation |

### Recommended: Set Up Both Integrations

It is recommended to set up the official Google Gemini integration first to
confirm that its conversation agent, Home Assistant control, and API key all
work correctly. This provides a known-good baseline before adding Gemini Live.

You *can* have two completely separate voice assistants in Home Assistant, so
once you have installed the official Gemini integration, you do not have to 
uninstall it to install the Gemini Live integration.

Use the standard Gemini assistant for typed conversations. Although Gemini Live
supports typed and text-only operation, it uses a Live audio-capable model to 
do so. That is generally more expensive than using a model intended for 
text-only requests. Use the Gemini Live assistant when you specifically want 
direct audio streaming and native spoken responses.

It is also a bit easier to debug the integration of Home Assistant with a the
voice assistant in the offical integration.  If you are having issues with Gemini
refusing to read or control something in Home Assistant, go back to the offical
integration and see if it works there first.

## Prerequisites

Before installing, you need:

- A working Home Assistant installation with Assist pipeline support.
- Administrator access to Home Assistant for installation through Marketplace.
- An API key and available API quota for your chosen provider: Google Gemini,
  OpenAI, QwenCloud, or ElevenLabs Agents. See [Provider setup](#provider-setup)
  for account requirements and API-key instructions.
- An Assist-capable voice device, browser, or companion app if you want to use
  voice input and playback.
- Entities and scripts exposed to Assist if you want the model to control them.

For current language support, see the provider documentation for
[Gemini Live](https://ai.google.dev/gemini-api/docs/live-api/capabilities#supported-languages)
and [OpenAI audio](https://developers.openai.com/api/docs/guides/text-to-speech#supported-languages).

Review Google's current
[Gemini API pricing](https://ai.google.dev/gemini-api/docs/pricing),
[rate limits](https://ai.google.dev/gemini-api/docs/rate-limits), and data-use
terms before sending household audio or entity information.

## Installation

### Marketplace

> [!NOTE]
> [Marketplace](https://www.home-assistant.io/integrations/marketplace/#coming-from-hacs)
> replaced the Home Assistant Community Store (HACS) in Home Assistant 2026.11.
> If you already installed Gemini Live through HACS, Home Assistant migrates it
> automatically. You don't need to reinstall it.

1. Go to **Settings > Marketplace** and search for **Gemini Live**.
2. If it isn't listed, select **Add from link**, enter
   `https://github.com/matt123p/ha-gemini-live` under **GitHub link**, and
   select **Add**. If prompted for a type, choose **Integration**.
3. Open **Gemini Live** and select **Install**.
4. Review the version, select **Install** to confirm, and restart Home Assistant
   if prompted.

### Stable and nightly beta updates

Stable releases are the default. Overnight beta builds let you try the latest
features before the next stable release.

> [!WARNING]
> Overnight builds may be unstable. Back up Home Assistant before installing
> a beta or rolling back to an earlier version.

In the Home Assistant Marketplace, open **Gemini Live**, open the three-dot
menu in the upper-right corner, and select **Include pre-releases**.

<img src="docs/images/include-pre-releases.png" width="360" alt="Marketplace menu with Include pre-releases highlighted below Install another version">

Check **Settings > Updates** for available builds. Restart Home Assistant
after installing an update if prompted.

**You can downgrade at any time.** In the same Marketplace menu, select
**Install another version** and choose an earlier build or the latest stable
release. Turn off pre-releases to stay on stable updates.

The [nightly workflow](https://github.com/matt123p/ha-gemini-live/actions/workflows/nightly-beta.yml)
checks `main` at 02:17 UTC. It publishes a beta only when the integration has
changed and the tests and validation pass. Updates may take time to appear.
Each [beta release](https://github.com/matt123p/ha-gemini-live/releases)
lists the changes since the previous build and links to its source commit.

### Manual

1. Download the latest release from GitHub.
2. Copy `custom_components/gemini_live` into your Home Assistant configuration
   directory at `custom_components/gemini_live`.
3. Restart Home Assistant.

The final path must contain:

```text
<config>/
└── custom_components/
    └── gemini_live/
        ├── __init__.py
        ├── manifest.json
        ├── stt.py
        ├── conversation.py
        └── tts.py
```

## Configure The Integration

1. In Home Assistant, open **Settings > Devices & services**.
2. Select **Add integration**.
3. Search for **Gemini Live**.
4. Select Google Gemini, OpenAI, QwenCloud, or ElevenLabs
   Agents as the provider. See [Provider setup](#provider-setup).
5. Enter that provider's API key and select a model and voice. ElevenLabs lists
   your account's voices after the first submission validates the key.
6. Optionally enter a system instruction.
7. Leave detailed logging disabled unless you are diagnosing a problem.
8. Select **Submit**.

### Configuration Options

| Option | Description |
| --- | --- |
| Provider | Google Gemini Live, OpenAI GPT Live, OpenAI GPT Realtime, QwenCloud, or ElevenLabs Agents. Existing entries default to Gemini. |
| API key | API key for the selected provider, used for every live connection. |
| Live model | Provider-specific Realtime model used for voice and typed conversations. |
| Voice | Provider-specific built-in voice used for native audio responses. |
| System instruction | Optional personality and behavior instruction. Instructions from the selected Home Assistant LLM APIs are appended automatically. |
| LLM APIs | Home Assistant APIs whose tools the model may call. Keep **Assist** selected for smart-home control; integrations such as AI Memory add their own choices, such as **Memory Management**. Multiple APIs can be enabled together. |
| Detailed logging | Enables verbose logs from this custom integration. These logs can contain transcripts, model details, and tool-call information. |
| Sound responses | Enables the optional `play_sound` tool for short beep responses instead of speech. Disabled by default. |
| Listen for a follow-up only when the model needs more info | Available for Gemini, OpenAI, QwenCloud, and ElevenLabs Agents. When enabled, the satellite returns to wake-word mode after each reply unless the model calls `keep_listening` to request an answer. Disabled by default, preserving the current follow-up behaviour. |
| Follow-up sensitivity | Experimental adaptive silence detection. Choose **High** for quieter replies, **Normal** as a starting point, **Low** to reject more background noise, or **Off** (default) to disable filtering. |
| Transcribe Gemini / GPT | Streams the model's spoken-response transcript into Home Assistant while native audio is still arriving. Disabled by default for the lowest playback latency. |
| Google Search grounding | Gemini only. Gives the Live model access to Google's built-in Search tool for current or verifiable web information. Optional and disabled by default. Search use may add Gemini API charges. |
| Thinking level | Gemini Live 1 and Gemini 4 Live offer **Minimal** (the fast default), **Low**, **Medium**, and **High**. For Gemini 3.8, select **Gemini 3.8 Live Extended Thinking** to use **Low** (default), **Medium**, or **High**. Higher levels may increase latency and cost. |
| Encourage web search | OpenAI only. Encourages the model to use an exposed search-like Assist tool. This is a prompt hint, not Gemini Search grounding. Disabled by default. |
| Enable text-to-speech announcements | Gemini only, off by default. In **Model settings**, enable this to read `assist_satellite.announce`, the opening message of `assist_satellite.start_conversation`, and `tts.speak` in the configured voice. Each uncached request sends the text to Google, counts toward usage budgets and may incur charges. Failed requests report an error so Home Assistant can retry the same text later. Live replies work with either setting. |
| Support barge-in | Experimental: keeps microphone audio streaming while the live model is speaking so the user can interrupt a response. Requires the Home Assistant Core interrupt path and a compatible full-duplex voice client or satellite. Disabled by default. |
| Response inactivity timeout | Closes and discards a live provider session after 15–120 seconds without response activity for voice or typed requests. Defaults to 60 seconds. Existing saved values are preserved. This does not change Home Assistant's external-VAD listening timeout. |

With **Listen for a follow-up only when the model needs more info** enabled,
"Turn off the lamp" normally ends the exchange, while "Which lamp?" keeps
listening if the model requests it. The integration asks the model to call
`keep_listening` before speaking a question and also accepts calls made
while the reply is streaming. Playback can start before the decision, even
with response transcription disabled. If the model omits the call or ends
the conversation, the satellite returns to wake-word mode.
The setting reduces unwanted follow-up windows. It does not filter background
noise while the microphone is open. PersonaPlex does not offer this setting.

**Adaptive follow-up silence detection** works with continuous and question-only
follow-ups. The first voice command streams normally. The integration estimates
speech and background levels from up to ten seconds of that command. It keeps
these measurements in memory for the same device and conversation. If the
recording lacks a clear difference between speech and noise, filtering is skipped.

For a filtered follow-up, audio starts streaming after 60 ms above the threshold.
The preceding 300 ms are included to preserve the beginning of the reply.
High, Normal and Low use 10%, 20% and 35% of the measured speech RMS respectively,
with a minimum of twice the estimated noise level and 0.1% of full scale.
Loud background sounds can still trigger streaming. If nobody speaks, the turn
ends silently when Home Assistant closes the microphone, or after nine seconds
with barge-in enabled. Detailed logging shows the measured levels and decision.

For most assistants, choose **Gemini 3.8 Live**: it is optimized for immediate,
low-latency conversation and direct smart-home commands. Choose **Gemini 3.8
Live Extended Thinking** for complex planning, multi-step analysis, or slower
tool workflows. Extended Thinking reasons in the background and may speak brief
progress updates before its final answer, so it can take longer to finish a
request. After selecting it, submit the form once to reveal its **Thinking
level** choice (low, medium, or high). The integration keeps the Home Assistant
turn open until Gemini reports that the full interaction is idle, rather than
treating an intermediate spoken update as the final reply. Settings that do not
apply to the selected model are omitted from the follow-up form.

> [!WARNING]
> Barge-in support is experimental. A standard Assist satellite will not work:
> it must continue sending microphone audio during speaker playback and respond
> to Home Assistant's playback-interrupt signal. Acoustic echo cancellation
> must support double-talk so the assistant does not hear and interrupt itself.
> For an ESPHome implementation, see
> [esphome-aec](https://github.com/matt123p/esphome-aec). See the
> [remote satellite barge-in guide](REMOTE_SATELLITE_BARGE_IN.md) for the full
> Home Assistant Core and satellite requirements.

To change the options later, open **Settings > Devices & services**, select
**Gemini Live**, and select **Configure** or **Reconfigure**.

### Usage sensors and budgets

Open **Settings → Devices & services → Gemini Live** and select the device
for your entry. Its **Diagnostics** section contains regular Home Assistant
sensor entities. You can add them to dashboards, view their history or use
them as automation triggers. Each entry has its own counters, even when
multiple entries use the same API key.

| Sensors | What they measure |
| --- | --- |
| Daily and monthly requests | One typed or voice request when the first input is sent. Audio chunks and tool continuations count as part of that request. A locally filtered silent turn sends no input. |
| Daily and monthly connections | New live sessions. Several requests can share one connection. |
| Time to first output and request duration | Milliseconds from the first input, including microphone time. First output includes a tool call. |
| Last request and period tokens | Provider-reported totals. Input, output, audio, text, cached and thinking breakdowns appear when available. |
| Last, daily and monthly estimated cost | Local estimates using the prices you enter. Pricing starts when configured. |
| Budget blocked | `yes` when a configured limit pauses new requests, otherwise `no`. |

Gemini Live, OpenAI Realtime, both Qwen regions and Amazon Nova Sonic can
report token usage. Providers without token reports, including ElevenLabs
Agents, still have request limits, timing and optional flat-rate estimates.
Optional sensors appear after their first measurement. Missing values are
unknown, not zero.

Select **Configure → Usage and budgets** to set daily or monthly limits.
All limits are off by default. Enter zero to disable an individual limit.
For cost estimates, use either a flat amount per request or both input and
output prices per million tokens, in the currency configured in Home Assistant.
Optional audio and cached input prices adjust the base rates. Leave them at
zero to use the base rates. Use **Model settings** to change the API key,
model or voice without clearing the budget.

Home Assistant issues a persistent notification at 80% and pauses new
requests at 100%. If a response lacks the measurements needed for a configured
limit, that limit pauses requests until the period resets or you disable it.
Counts persist across restarts and reset at local midnight or the start of
the month. Removing the entry deletes its local meter data.

These limits apply only to this integration entry. In-flight responses,
simultaneous requests, unreported charges and provider-specific pricing can
make the actual bill differ from the estimate. Use provider-side spending
controls when you need an account-wide limit.

## Create An Assist Pipeline

Each config entry creates three matching provider entities:

- A speech-to-text bridge.
- A conversation agent.
- A text-to-speech bridge.

Use all three together in the same pipeline:

1. Open **Settings > Voice assistants**.
2. Create a new assistant, or edit a dedicated experimental assistant.
3. Set **Conversation agent** to the configured **Gemini Live**, **GPT Realtime**,
   **GPT Live**, **Qwen Realtime**, or **ElevenLabs Agents** entity.
4. Turn **off** Prefer handling commands locally.
5. Select the matching provider entry for **Speech-to-text**.
6. Select the matching provider entry for **Text-to-speech**.
7. Save the assistant and test it from the Assist dialog before assigning it to
   voice hardware.

Although mixing the Gemini Live conversation agent with other Speech-to-text or Text-to-speech agents might
just work, it isn't a good idea because the point of using Gemini live is to get the native voice from Gemini
directly.

## Give The Model Access To Home Assistant

Keep **Assist** selected under **LLM APIs** to let the model control or inspect
what Home Assistant exposes through Assist. Keep the exposed set as small as
practical.

1. Open **Settings > Voice assistants**.
2. Open the **Expose** tab.
3. Expose only the entities and scripts Gemini should be allowed to use.
4. Give entities clear names, aliases, areas, and descriptions.
5. Test state queries before testing control commands.

Examples:

- "Turn off the downstairs lights."
- "What is the temperature in the nursery?"
- "Run the good night script."
- "Set the office thermostat to 20 degrees."

Tool execution is performed by Home Assistant through the selected LLM APIs.
The integration sends their tool definitions and results to the live provider
so it can decide what to call and describe the outcome. Third-party integrations
that register an LLM API, including AI Memory, appear in the same selector and
can be enabled alongside Assist.

## Nonverbal response sounds

The model can call `play_sound` with no arguments instead of speaking after an
action succeeds, or when you ask it to "just beep" after an action. It plays the
`done` cue (two ascending beeps) and ends the conversation, just like
`end_conversation`. Questions or failures needing an explanation use speech.

Enable **Sound responses** in the integration's setup or options to expose the
tool alongside the selected Home Assistant tools. It is disabled by default.
The model is instructed to perform actions first. A sound response uses the
existing STT-to-TTS audio handoff and suppresses subsequent model speech for that
response. Typed conversations support the same tool and show `[Sound: done]`;
audio plays through TTS when used. A failed sound call leaves the conversation open.

The `done.wav` file is bundled with the integration. To regenerate it after
changing the note pattern, run `python scripts/generate_sounds.py`. Runtime
playback does not require synthesis or an external audio service.

## Enable Google Search

Google's Live API now supports its built-in
[Google Search grounding tool](https://ai.google.dev/gemini-api/docs/live-api/tools)
in the same session as function-calling tools. This integration can therefore
give Gemini current web information while still exposing Home Assistant's
Assist tools; a second conversation agent, search script, and the official
integration's older workaround are not required.

Enable **Google Search grounding** in the Gemini Live integration options. It is
off by default. When enabled, Gemini decides when a request benefits from Search
and Google executes the search server-side. The integration also instructs
Gemini to use Search for current, changing, time-sensitive, or explicitly
requested online information instead of relying on its training data. This is
different from exposing a Home Assistant search script: Search grounding is a
native Gemini tool, needs no entity exposure, and grounds the answer directly
in web results. Search queries may be billed separately under the Gemini API
pricing for grounding.

All Gemini Live choices offered by this integration support Search grounding:

- Gemini 3.8 Live
- Gemini 3.8 Live Extended Thinking
- Gemini 3.1 Flash Live Preview
- Gemini 2.5 Flash Native Audio Preview (12-2025)

For the lowest latency and to avoid search charges, leave the option disabled
when the assistant only needs Home Assistant state and control. Enable it when
you want current events, changing facts, or web verification.

## Privacy And Security

- This is a cloud integration. Audio and text leave your Home Assistant
  instance and are sent to the provider selected for that entry.
- The provider API key is stored in the Home Assistant config entry.
- Home Assistant entity names, tool schemas, and tool results may be sent to
  Google when Assist control is available.
- Detailed logs can contain transcripts and tool-call details. Disable detailed
  logging after troubleshooting and inspect logs before sharing them.
- Treat prompts and model output as untrusted. Expose only the entities and
  scripts the assistant genuinely needs.
- Do not expose dangerous or irreversible actions without additional
  safeguards.

## Troubleshooting

### Gemini Live Does Not Appear

Confirm that the directory is exactly
`<config>/custom_components/gemini_live`, restart Home Assistant, and clear the
browser cache. Check **Settings > System > Logs** for manifest or dependency
installation errors.

### The Pipeline Returns Silence

Confirm that Gemini Live is selected for all three pipeline stages. Check that
your account can access the selected Live model. For standalone messages, turn on
**Enable text-to-speech announcements** in **Model settings** and check your
usage budget.

### Gemini Answers But Cannot Control Devices

Confirm that the entities are exposed to Assist, have clear names, and can be
controlled by the built-in Assist agent. Gemini cannot call entities or scripts
that Home Assistant does not expose through its Assist LLM API.

### Authentication, Quota, Or Model Errors

Create or verify the API key in Google AI Studio, check the selected project's
quota and billing status, and confirm that the configured preview model is
still available to that account.

### Detailed Logging

Enable **Detailed logging** in the integration options, reproduce one request,
then inspect **Settings > System > Logs**. Disable the option afterward.

## Removing

1. Open **Settings > Devices & services**.
2. Open **Gemini Live** and delete its config entry.
3. Go to **Settings > Marketplace**, open **Gemini Live**, and select
   **Uninstall** from the three-dot menu. For a manual installation, delete
   `custom_components/gemini_live` instead.
4. Restart Home Assistant.

## Development

### Publishing

For an early build, run **Actions → Nightly beta → Run workflow** on `main`.
Select **Preview** to test a candidate without publishing, even when there
are no new integration changes. Documentation-only changes do not trigger
a release.

Keep `manifest.json` on `main` at the latest stable version. For example,
after `v1.0.15`, the first beta is `v1.0.16b1`. Only the beta tag contains
the version change. The workflow never pushes to `main`.

To release stable, update the manifest and changelog on `main`, tag that
commit with the matching `vX.Y.Z` version and publish a regular GitHub
release marked as latest. Beta numbering restarts at `b1` for the next
patch. The workflow stops if the latest stable release and manifest disagree.

### Brand icon

Regenerate the brand icon with:

```bash
python3 scripts/generate_icon.py
```

The generator uses only the Python standard library.

## License

Gemini Live for Home Assistant is available under the [MIT License](LICENSE).

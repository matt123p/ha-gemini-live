"""Adaptive follow-up detection, including the STT to conversation handoff."""

import asyncio
import struct
from types import SimpleNamespace

import pytest

from gemini_live.const import (
    CONF_FOLLOW_UP_SENSITIVITY,
    CONF_FOLLOW_UP_ONLY_AFTER_QUESTION,
)
from gemini_live.conversation import GeminiLiveConversationAgent
from gemini_live.live import LiveEvent
from gemini_live.speech_gate import SpeechCalibration, SpeechGate, SpeechProfile
from gemini_live.stt import GeminiLiveSTT
from test_follow_up_handoff import RecordingChatLog
from test_stt_barge_in import (
    AUDIO_A,
    FakeHass,
    MicStream,
    ScriptedClient,
    ScriptedSession,
    _bind_client,
    _make_entity,
    _metadata,
)


def frame(level):
    return struct.pack("<hh", level, -level) * 160


QUIET = frame(32)
SPEECH = frame(1600)
COMMAND = QUIET * 15 + SPEECH * 25 + frame(30000) + QUIET * 10


def test_calibration_uses_active_frames_and_ignores_peak():
    calibration = SpeechCalibration()
    for i in range(0, len(COMMAND), 379):
        calibration.add(COMMAND[i : i + 379])
    profile = calibration.profile("kitchen")
    assert profile.speech == pytest.approx(4.8828125)
    assert profile.noise == pytest.approx(0.09765625)
    assert profile.threshold("high") == pytest.approx(profile.speech * 0.1)
    assert profile.threshold("normal") == pytest.approx(profile.speech * 0.2)
    assert profile.threshold("low") == pytest.approx(profile.speech * 0.35)
    assert SpeechProfile(None, 4, 1).threshold("high") == 2
    assert SpeechProfile(None, 0.5, 0).threshold("high") == 0.1


@pytest.mark.parametrize(
    "pcm",
    [
        b"",
        SPEECH * 5,
        QUIET * 30,
        SPEECH * 30,
        QUIET * 20 + SPEECH * 2,
        frame(700) * 15 + SPEECH * 20,
    ],
)
def test_uncertain_calibration_passes_audio_through(pcm):
    calibration = SpeechCalibration()
    calibration.add(pcm)
    assert calibration.profile(None).threshold("normal") is None


def test_gate_preserves_exact_pre_roll_and_partial_frames():
    gate = SpeechGate(1)
    assert not gate.feed(QUIET * 50 + SPEECH * 2 + QUIET * 16)
    assert not gate.feed(SPEECH * 2 + SPEECH[:-1])
    assert gate.feed(SPEECH[-1:] + b"x") == QUIET * 15 + SPEECH * 3 + b"x"
    assert gate.feed(QUIET * 100) == QUIET * 100


class ReplyAfterInput(ScriptedSession):
    def __init__(self):
        super().__init__(support_barge_in=False)

    async def end_audio(self):
        await super().end_audio()
        self.release_gate.set()

    async def receive(self):
        await self.release_gate.wait()
        self.release_gate.clear()
        yield LiveEvent(input_transcript="question")
        yield LiveEvent(audio=AUDIO_A)
        yield LiveEvent(turn_complete=True)


@pytest.mark.parametrize(
    "case",
    [
        "silence",
        "short",
        "different_device",
        "disabled",
        "no_follow_up",
        "barge_silence",
        "uncertain",
        "new_conversation",
    ],
)
async def test_follow_up_gate(case, monkeypatch):
    monkeypatch.setattr("gemini_live.stt.FOLLOW_UP_ONSET_TIMEOUT", 0.05)
    hass = FakeHass()
    entity, manager, turns = _make_entity(
        hass,
        {
            "api_key": "k",
            CONF_FOLLOW_UP_SENSITIVITY: "off" if case == "disabled" else "normal",
            CONF_FOLLOW_UP_ONLY_AFTER_QUESTION: case == "no_follow_up",
        },
        GeminiLiveSTT,
    )
    session = ReplyAfterInput()
    _bind_client(entity, ScriptedClient(session))
    agent = GeminiLiveConversationAgent(hass, entity.entry)
    agent._fire_conversation_entry = lambda *_: None

    async def run(pcm, device="kitchen", conversation="one", barge=False):
        mic = MicStream()
        mic.put(pcm)
        if not barge:
            mic.close()
        async with asyncio.timeout(2):
            return await entity._async_run_audio_stream_sdk(
                _metadata(),
                mic.chunks(),
                "k",
                "m",
                "v",
                "",
                False,
                False,
                barge,
                asyncio.Future(),
                conversation,
                device,
            )

    try:
        initial = SPEECH * 30 if case == "uncertain" else COMMAND
        result = await run(initial)
        assert b"".join(session.sent_audio) == initial
        decision = await agent._async_handle_message(
            SimpleNamespace(text=result.text, conversation_id="one", language="en"),
            RecordingChatLog(),
        )
        assert decision.continue_conversation == (case != "no_follow_up")
        session.sent_audio.clear()
        pcm = QUIET * 40
        if case == "short":
            pcm += frame(400) * 3
        result = await run(
            pcm,
            "hall" if case == "different_device" else "kitchen",
            "two" if case == "new_conversation" else "one",
            case == "barge_silence",
        )
        if case in ("silence", "barge_silence"):
            assert not session.sent_audio
            assert session.end_audio_count == 1
            assert turns.take_voice_turn("one", result.text).complete_conversation
            assert not manager.should_continue_conversation("one")
        elif case == "short":
            assert b"".join(session.sent_audio) == QUIET * 15 + frame(400) * 3
            # A quieter second answer must not lower the original threshold.
            await agent._async_handle_message(
                SimpleNamespace(text=result.text, conversation_id="one", language="en"),
                RecordingChatLog(),
            )
            session.sent_audio.clear()
            await run(frame(200) * 20)
            assert not session.sent_audio
        else:
            assert b"".join(session.sent_audio) == pcm
    finally:
        await manager.async_close_all()

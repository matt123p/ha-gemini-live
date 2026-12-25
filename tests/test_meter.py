"""Tests for usage metering and budget enforcement."""

import base64
from collections import deque
from datetime import datetime
import json
from types import SimpleNamespace

from aiohttp import WSMsgType
import pytest

from gemini_live import meter as meter_module
from gemini_live.const import (
    CONF_MODEL,
    CONF_PROVIDER,
    PROVIDER_QWEN,
    QWEN_DEFAULT_MODEL,
    QWEN_DEFAULT_VOICE,
)
from gemini_live.live import LiveConfig, LiveToolResponse
from gemini_live.meter import BudgetExceeded, Meter
from gemini_live.openai import OpenAIRealtimeSession
from gemini_live.qwen import QwenRealtimeSession
from gemini_live.runtime import LiveSessionManager


class _FakeStore:
    def __init__(self, hass, version, key):
        self.hass = hass
        self.version = version
        self.key = key
        self.saved = []
        self.removed = False

    async def async_load(self):
        return None

    async def async_save(self, data):
        self.saved.append(data)

    async def async_remove(self):
        self.removed = True

    def async_delay_save(self, func, delay):
        self.pending = (func, delay)


def _meter(monkeypatch, **options):
    monkeypatch.setattr(meter_module, "Store", _FakeStore)
    monkeypatch.setattr(
        meter_module,
        "dt",
        SimpleNamespace(now=lambda: datetime(2026, 12, 25, 12, 0)),
    )
    notifications = []
    monkeypatch.setattr(
        meter_module,
        "persistent_notification",
        SimpleNamespace(
            async_create=lambda *args, **kwargs: notifications.append((args, kwargs))
        ),
    )
    hass = SimpleNamespace(data={})
    entry = SimpleNamespace(entry_id="entry-1", title="Test Entry")
    config = {
        CONF_PROVIDER: PROVIDER_QWEN,
        CONF_MODEL: QWEN_DEFAULT_MODEL,
        "floor": 32,
        "price_input_text": 1,
        "price_input_audio": 2,
        "price_output_text": 3,
        "price_output_audio": 4,
        **options,
    }
    return Meter(hass, entry, config), notifications


def _usage_response(response_id="resp-1", **overrides):
    usage = {
        "total_tokens": 100,
        "input_tokens": 60,
        "output_tokens": 40,
        "input_tokens_details": {
            "cached_tokens": 0,
            "text_tokens": 10,
            "audio_tokens": 50,
        },
        "output_tokens_details": {
            "text_tokens": 5,
            "audio_tokens": 35,
        },
    }
    return {
        "id": response_id,
        "status": "completed",
        "usage": usage,
        **overrides,
    }


def test_meter_records_tokens_cost_and_blocks_at_limit(monkeypatch):
    meter, notifications = _meter(monkeypatch, limit_day_tokens=100)

    meter.record(_usage_response(), None, None)

    snapshot = meter.snapshot()
    assert snapshot["tokens"] == 100
    assert snapshot["input_text"] == 10
    assert snapshot["input_audio"] == 50
    assert snapshot["output_text"] == 5
    assert snapshot["output_audio"] == 35
    assert snapshot["cost"] == pytest.approx(265 / 1_000_000)
    assert snapshot["day_tokens"] == 100
    assert snapshot["day_requests"] == 1

    assert meter.blocked() is True
    assert len(notifications) == 1
    assert "New requests are paused." in notifications[0][0][1]

    # Duplicate response IDs are ignored.
    meter.record(_usage_response(), None, None)
    assert meter.snapshot()["day_tokens"] == 100


def test_meter_missing_usage_blocks_and_is_not_zero(monkeypatch):
    meter, _ = _meter(monkeypatch, limit_day_tokens=1000)
    meter.record({"id": "resp-missing", "status": "completed"}, None, None)

    assert meter.blocked() is True
    snapshot = meter.snapshot()
    assert "tokens" not in snapshot
    assert "day_tokens" not in snapshot
    assert "day_cost" not in snapshot


def test_meter_missing_price_blocks_cost_limit(monkeypatch):
    meter, _ = _meter(
        monkeypatch,
        limit_day_cost=10,
        price_input_text=0,
        price_input_audio=0,
        price_output_text=0,
        price_output_audio=0,
    )
    meter.record(_usage_response(), None, None)

    assert meter.blocked() is True
    assert "day_cost" not in meter.snapshot()


class _Socket:
    def __init__(self, events=()):
        self.events = deque(events)
        self.sent = []
        self.closed = False

    async def send_json(self, event):
        self.sent.append(event)

    async def receive(self):
        if not self.events:
            return SimpleNamespace(type=WSMsgType.CLOSED)
        return SimpleNamespace(
            type=WSMsgType.TEXT, data=json.dumps(self.events.popleft())
        )

    async def close(self):
        self.closed = True


class _FakeMeter:
    def __init__(self):
        self.c = {"floor": 32}
        self.blocked_flag = False
        self.records = []

    def blocked(self):
        return self.blocked_flag

    def record(self, response, start, first):
        self.records.append(response)
        self.blocked_flag = True


async def test_qwen_tool_response_is_blocked_when_budget_is_exhausted():
    socket = _Socket(
        [
            {"type": "session.updated"},
            {
                "type": "response.done",
                "response": {
                    "id": "resp-1",
                    "status": "completed",
                    "usage": _usage_response()["usage"],
                    "output": [
                        {
                            "type": "function_call",
                            "name": "turn_on",
                            "call_id": "call-1",
                            "arguments": "{}",
                        }
                    ],
                },
            },
        ]
    )
    session = QwenRealtimeSession(socket)
    await session.async_configure(
        LiveConfig(
            model=QWEN_DEFAULT_MODEL,
            voice=QWEN_DEFAULT_VOICE,
            system_instruction="Be helpful.",
        )
    )
    session.meter = _FakeMeter()

    stream = session.receive()
    event = await anext(stream)
    assert event.tool_calls
    sent_before = len(socket.sent)

    with pytest.raises(BudgetExceeded):
        await session.send_tool_responses(
            [LiveToolResponse(name="turn_on", call_id="call-1", response=True)]
        )

    assert len(socket.sent) == sent_before
    await stream.aclose()


async def test_openai_tool_response_is_blocked_when_budget_is_exhausted():
    websocket = _Socket(
        [
            {"type": "session.updated"},
            {
                "type": "response.done",
                "response": {
                    "id": "resp-1",
                    "status": "completed",
                    "usage": _usage_response()["usage"],
                    "output": [
                        {
                            "type": "function_call",
                            "name": "turn_on",
                            "call_id": "call-1",
                            "arguments": "{}",
                        }
                    ],
                },
            },
        ]
    )
    session = OpenAIRealtimeSession(websocket, support_barge_in=False)
    await session.async_configure(
        LiveConfig(
            model="gpt-realtime-2.1",
            voice="marin",
            system_instruction="Be helpful.",
        )
    )
    session.meter = _FakeMeter()

    stream = session.receive()
    event = await anext(stream)
    assert event.tool_calls
    sent_before = len(websocket.sent)

    with pytest.raises(BudgetExceeded):
        await session.send_tool_responses(
            [LiveToolResponse(name="turn_on", call_id="call-1", response=True)]
        )

    assert len(websocket.sent) == sent_before
    await stream.aclose()


async def test_runtime_refuses_to_open_a_session_when_budget_is_exhausted():
    manager = LiveSessionManager(meter=SimpleNamespace(blocked=lambda: True))
    opened = []

    class Client:
        def connect(self, _config):
            opened.append(True)
            raise AssertionError("connect must not be called when blocked")

    with pytest.raises(BudgetExceeded):
        async with manager.acquire(
            "conversation-1",
            Client(),
            LiveConfig(model="m", voice="v", system_instruction="s"),
        ):
            pass

    assert opened == []


def test_tracker_ignores_duplicate_response_usage_after_speech(monkeypatch):
    meter, _ = _meter(monkeypatch, limit_day_tokens=1000)

    class Session(meter_module.Tracker):
        pass

    session = Session()
    session.meter = meter
    session.observe({"type": "input_audio_buffer.speech_stopped"})
    session.observe(
        {
            "type": "response.audio.delta",
            "delta": base64.b64encode(b"a").decode("ascii"),
        }
    )
    session.observe(
        {
            "type": "response.done",
            "response": _usage_response(),
        }
    )
    session.observe(
        {
            "type": "response.done",
            "response": _usage_response(),
        }
    )

    assert meter.snapshot()["day_requests"] == 1
    assert meter.snapshot()["day_tokens"] == 100

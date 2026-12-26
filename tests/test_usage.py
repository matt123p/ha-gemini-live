"""Local accounting tests. No provider credentials or billed requests."""

from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from gemini_live import meter, sensor
from gemini_live.config_flow import GeminiLiveConfigFlow, GeminiLiveOptionsFlowHandler
from gemini_live.const import DOMAIN, GEMINI_SESSION_MANAGER_KEY
from gemini_live.gemini import GeminiLiveSession
from gemini_live.live import LiveConfig, LiveEvent
from gemini_live.meter import BudgetExceeded, MeteredTurn, USAGE_OPTIONS, UsageMeter
from gemini_live.nova import NovaBedrockSession
from gemini_live.runtime import LiveSessionManager
from test_gemini import _FakeSDKSession, _sdk_response, _server_content
from test_openai import _configured_session
from test_qwen import configured
from test_stt_barge_in import ScriptedClient


@pytest.fixture
def make_meter(monkeypatch):
    monkeypatch.setattr(meter, "persistent_notification", Mock())
    monkeypatch.setattr(
        meter, "dt", SimpleNamespace(now=Mock(return_value=datetime(2026, 12, 26)))
    )

    def make(data=None, **settings):
        entry = SimpleNamespace(
            entry_id="example",
            title="Kitchen",
            data={},
            options={USAGE_OPTIONS: settings},
            async_on_unload=Mock(),
        )
        hass = SimpleNamespace(config=SimpleNamespace(currency="GBP"), data={})
        return UsageMeter(hass, entry, Mock(), data if data is not None else {})

    return make


class Session:
    is_open = True

    def __init__(self, *events):
        self.events = events
        self.send_audio = AsyncMock()
        self.end_audio = AsyncMock()
        self.send_text = AsyncMock()
        self.send_tool_responses = AsyncMock()

    async def receive(self):
        for event in self.events:
            yield event


async def consume(usage, *events):
    turn = MeteredTurn(Session(*events), usage)
    await turn.send_text("private message")
    result = [event async for event in turn.receive()]
    turn.finish()
    return result


async def test_usage_without_token_reports(make_meter):
    usage = make_meter(price_request=0.25, limit_day_cost=0.25)
    await consume(usage, LiveEvent(audio=b"reply"), LiveEvent(turn_complete=True))
    values = usage.snapshot()
    assert values["cost"] == values["day_cost"] == values["month_cost"] == 0.25
    assert values["day_requests"] == 1
    assert "day_tokens" not in values and "tokens" not in values
    assert values["duration_ms"] >= values["first_ms"] >= 0
    assert "private message" not in str(usage.data)
    with pytest.raises(BudgetExceeded):
        usage.check()


async def test_connection_reuse_and_block_before_connect(make_meter):
    usage = make_meter(limit_day_requests=2)
    manager = LiveSessionManager(usage)
    client = ScriptedClient(Session())
    config = LiveConfig("m", "v", "system")
    for _ in range(2):
        async with manager.acquire("one", client, config) as session:
            await session.send_audio(b"first")
            await session.send_audio(b"second")
            await session.end_audio()
    with pytest.raises(BudgetExceeded):
        async with manager.acquire("two", client, config):
            pytest.fail("budget should block before opening a new connection")
    assert client.connect_count == usage.snapshot()["month_connections"] == 1
    assert usage.snapshot()["day_requests"] == 2
    await manager.async_close_all()


async def test_concurrent_admission_and_silent_follow_up(make_meter):
    usage = make_meter(limit_month_requests=1)
    a, b = [MeteredTurn(Session(), usage) for _ in range(2)]
    b.finish()
    assert usage.snapshot()["month_requests"] == 0
    await a.send_audio(b"audio")
    with pytest.raises(BudgetExceeded):
        await b.send_text("another satellite")
    b.session.send_text.assert_not_awaited()


@pytest.mark.parametrize("provider", ["openai", "qwen"])
async def test_realtime_tool_budget(provider, make_meter):
    suffix = "_token_details" if provider == "openai" else "_tokens_details"
    done = {
        "type": "response.done",
        "response": {
            "id": "r1",
            "status": "completed",
            "output": [
                {
                    "type": "function_call",
                    "call_id": "t",
                    "name": "test",
                    "arguments": "{}",
                }
            ],
            "usage": {
                "total_tokens": 100,
                "input_tokens": 70,
                "output_tokens": 30,
                "input" + suffix: {
                    "audio_tokens": 20,
                    "text_tokens": 50,
                    "cached_tokens": 10,
                },
                "output" + suffix: {"audio_tokens": 25, "text_tokens": 5},
            },
        },
    }
    if provider == "openai":
        session, ws = await _configured_session(False, [done])
    else:
        session, ws = await configured(events=[done])
    usage = make_meter(
        limit_day_tokens=100,
        price_input=2,
        price_output=4,
        price_input_audio=3,
        price_output_audio=5,
        price_cached=1,
    )
    turn = MeteredTurn(session, usage)
    await turn.send_text("test")
    assert (await anext(turn.receive())).tool_calls
    before = len(ws.sent)
    with pytest.raises(BudgetExceeded):
        await turn.send_tool_responses([Mock()])
    assert len(ws.sent) == before
    turn.finish()
    values = usage.snapshot()
    assert values["day_tokens"] == 100 and values["cached"] == 10
    assert values["month_cost"] == pytest.approx((70 * 2 + 30 * 4 + 20 + 25 - 10) / 1e6)


async def test_gemini_snapshot_and_modality(make_meter):
    def response(count, done):
        metadata = SimpleNamespace(
            total_token_count=count,
            prompt_token_count=8,
            response_token_count=count - 8,
            thoughts_token_count=2,
            response_tokens_details=[SimpleNamespace(modality="AUDIO", token_count=4)],
        )
        return _sdk_response(
            _server_content(turn_complete=done), usage_metadata=metadata
        )

    session = GeminiLiveSession(
        _FakeSDKSession([response(10, False), response(14, True)])
    )
    events = [event async for event in session.receive()]
    usage = make_meter()
    result = await consume(usage, *events)
    assert len(result) == 1 and result[0].turn_complete
    assert usage.snapshot()["month_tokens"] == 14
    assert usage.snapshot()["output_audio"] == 4
    assert usage.snapshot()["thoughts"] == 2


async def test_nova_counts_deltas_only(make_meter):
    delta = {
        "input": {"textTokens": 2, "speechTokens": 3},
        "output": {"textTokens": 1, "speechTokens": 4},
    }
    event = NovaBedrockSession._translate(
        None, "usageEvent", {"details": {"delta": delta, "total": {"input": 1000}}}
    )
    usage = make_meter()
    await consume(usage, event, event, LiveEvent(turn_complete=True))
    assert usage.snapshot()["day_tokens"] == 20


async def test_duplicate_reports_and_missing_prices(make_meter):
    usage = make_meter(limit_month_cost=1, price_input=2, price_output=1)
    event = LiveEvent(usage={"tokens": 10}, usage_id="id")
    await consume(usage, event, event, LiveEvent(turn_complete=True))
    assert usage.snapshot()["tokens"] == 10
    assert "month_cost" not in usage.snapshot()
    assert usage.blocked()


def test_reload_notifications_and_local_rollover(make_meter):
    usage = make_meter(limit_day_tokens=10)
    usage.add(tokens=8)
    usage.add(tokens=1)
    assert meter.persistent_notification.async_create.call_count == 1
    usage.add(tokens=1)
    assert meter.persistent_notification.async_create.call_count == 2
    restored = make_meter(usage.data, limit_day_tokens=10)
    with pytest.raises(BudgetExceeded):
        restored.check()
    meter.dt.now.return_value = datetime(2026, 12, 27)
    restored.check()
    assert restored.snapshot()["month_tokens"] == 10
    assert "day_tokens" not in restored.snapshot()
    meter.dt.now.return_value = datetime(2027, 1, 1)
    restored.changed()
    assert "month_tokens" not in restored.snapshot()


async def test_entity_creation_and_updates(monkeypatch, make_meter):
    usage = make_meter()
    usage.hass.data[DOMAIN] = {
        "example": {GEMINI_SESSION_MANAGER_KEY: LiveSessionManager(usage)}
    }
    monkeypatch.setattr(sensor, "async_track_time_change", Mock())
    entities = []
    await sensor.async_setup_entry(usage.hass, usage.entry, entities.extend)
    assert len(entities) == 5
    usage.add(tokens=4, cost=0.2)
    usage.add(tokens=5, cost=0.3)
    by_key = {e.key: e for e in entities}
    assert len(entities) == len(by_key)
    assert by_key["month_tokens"].native_value == 9
    assert by_key["day_cost"].native_unit_of_measurement == "GBP"
    assert by_key["day_cost"].native_value == 0.5
    assert by_key["month_tokens"].unique_id == "example_usage_month_tokens"


@pytest.mark.parametrize(
    "provider",
    ["openai", "elevenlabs", "gemini", "qwen", "qwen_cn", "nova", "personaplex"],
)
async def test_budget_form(monkeypatch, provider):
    entry = SimpleNamespace(data={"provider": provider}, options={"voice": "preserved"})
    monkeypatch.setattr(GeminiLiveOptionsFlowHandler, "config_entry", entry)
    flow = GeminiLiveOptionsFlowHandler()
    flow.hass = SimpleNamespace(config=SimpleNamespace(currency="GBP"))
    flow.flow_id = "id"
    flow.handler = "entry"
    assert (await flow.async_step_init())["menu_options"] == ["model", "budget"]
    schema = (await flow.async_step_budget())["data_schema"]
    values = schema({"limit_day_cost": 1})
    assert ("price_input" in values) == (provider not in ("elevenlabs", "personaplex"))
    assert (await flow.async_step_budget(values))["errors"]["base"] == "invalid_prices"
    result = await flow.async_step_budget(
        schema({"limit_day_cost": 1, "price_request": 0.1})
    )
    assert result["data"]["voice"] == "preserved"
    assert result["data"][USAGE_OPTIONS]["limit_day_cost"] == 1


async def test_reconfigure_preserves_budget():
    entry = SimpleNamespace(
        data={"provider": "openai"},
        options={USAGE_OPTIONS: {"limit_day_tokens": 100}, "voice": "old"},
    )
    flow = SimpleNamespace(
        _get_reconfigure_entry=lambda: entry,
        async_update_reload_and_abort=lambda entry, **kw: kw,
    )
    update = await GeminiLiveConfigFlow.async_step_reconfigure(
        flow, {"model": "gpt-realtime"}
    )
    assert update["options"] == {USAGE_OPTIONS: {"limit_day_tokens": 100}}


async def test_missing_realtime_usage_cannot_trigger_another_paid_response(make_meter):
    usage = make_meter(limit_month_tokens=100)
    usage.per_response_usage = True
    session = Session(LiveEvent(tool_calls=[Mock()]))
    turn = MeteredTurn(session, usage)
    await turn.send_text("test")
    await anext(turn.receive())
    with pytest.raises(BudgetExceeded):
        await turn.send_tool_responses([Mock()])
    session.send_tool_responses.assert_not_awaited()
    assert "month_tokens" not in usage.snapshot()


async def test_metered_audio_without_usage_respects_flat_price(make_meter):
    usage = make_meter(price_request=0.1, limit_month_cost=1)
    for _ in range(10):
        turn = MeteredTurn(
            Session(LiveEvent(audio=b"reply"), LiveEvent(turn_complete=True)), usage
        )
        await turn.send_audio(b"audio")
        await turn.end_audio()
        async for _ in turn.receive():
            pass
        turn.finish()
    assert usage.snapshot()["budget_blocked"] == "yes"
    assert usage.snapshot()["month_cost"] == pytest.approx(1)
    assert usage.snapshot()["cost"] == 0.1


def test_usage_translations():
    import json
    from pathlib import Path

    root = Path(__file__).parents[1] / "custom_components" / "gemini_live"
    source = json.loads((root / "strings.json").read_text(encoding="utf-8"))
    for file in (root / "translations").glob("*.json"):
        language = json.loads(file.read_text(encoding="utf-8"))
        assert language["entity"]["sensor"].keys() == source["entity"]["sensor"].keys()
        assert (
            language["options"]["step"]["budget"]["data"].keys()
            == source["options"]["step"]["budget"]["data"].keys()
        )
        assert "invalid_prices" in language["options"]["error"]

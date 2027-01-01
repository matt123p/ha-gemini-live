"""Tests for Gemini Live integration setup."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from homeassistant.helpers.device_registry import DeviceInfo

from custom_components.gemini_live import (
    async_setup_entry,
    async_unload_entry,
    conversation,
    gemini,
    stt,
    tts,
)
from custom_components.gemini_live.const import CONF_SUPPORT_BARGE_IN, DOMAIN
from custom_components.gemini_live.device import entry_device_info


@pytest.mark.parametrize(
    "provider", ["gemini", "openai", "qwen", "qwen_cn", "nova", "elevenlabs"]
)
async def test_voice_entity_names_and_registry_identity(provider):
    entry = SimpleNamespace(
        entry_id="kitchen",
        title="Kitchen assistant",
        data={"provider": provider, "model": "old"},
        options={"model": "selected"},
    )
    device = {
        "identifiers": {(DOMAIN, "kitchen")},
        "name": entry.title,
        "model": "selected",
    }
    assert entry_device_info(entry) == DeviceInfo(**device)
    for platform, suffix in (
        (stt, "stt"),
        (tts, "tts"),
        (conversation, "conversation"),
    ):
        entities = []
        await platform.async_setup_entry(SimpleNamespace(), entry, entities.extend)
        (entity,) = entities
        assert entity.has_entity_name
        assert entity.translation_key == f"live_{suffix}"
        assert entity.unique_id == f"kitchen_{suffix}"
        assert entity.device_info == DeviceInfo(
            **device, manufacturer=entity.integration_name
        )


def test_voice_entity_translations():
    root = Path(__file__).parents[1] / "custom_components" / DOMAIN
    for path in (root / "strings.json", *(root / "translations").glob("*.json")):
        names = json.loads(path.read_text(encoding="utf-8"))["entity"]
        for platform in ("stt", "tts", "conversation"):
            assert names[platform][f"live_{platform}"]["name"]


async def test_setup_succeeds_with_barge_in_without_core_interrupt_support(
    monkeypatch,
) -> None:
    """Stale barge-in configuration no longer blocks setup; it is just inert."""
    monkeypatch.setattr(
        "custom_components.gemini_live.usage_store",
        lambda *_: AsyncMock(async_load=AsyncMock(return_value=None)),
    )
    hass = SimpleNamespace(
        config=SimpleNamespace(currency="GBP"),
        data={},
        config_entries=SimpleNamespace(
            async_forward_entry_setups=AsyncMock(return_value=None)
        ),
    )
    entry = SimpleNamespace(
        data={CONF_SUPPORT_BARGE_IN: True},
        options={},
        entry_id="test-entry",
        async_on_unload=lambda _: None,
        add_update_listener=lambda _listener: lambda: None,
    )

    assert await async_setup_entry(hass, entry) is True
    assert DOMAIN in hass.data
    assert "sensor" in hass.config_entries.async_forward_entry_setups.await_args.args[1]
    assert hass.data[DOMAIN]["test-entry"][CONF_SUPPORT_BARGE_IN] is True


async def test_voice_and_text_share_client_until_entry_unloads(monkeypatch):
    monkeypatch.setattr(
        "custom_components.gemini_live.usage_store",
        lambda *_: AsyncMock(async_load=AsyncMock(return_value=None)),
    )
    hass = SimpleNamespace(
        config=SimpleNamespace(currency="GBP"),
        data={},
        async_create_task=lambda coro, name: asyncio.create_task(coro, name=name),
        config_entries=SimpleNamespace(
            async_forward_entry_setups=AsyncMock(),
            async_unload_platforms=AsyncMock(return_value=True),
        ),
    )
    entry = SimpleNamespace(
        data={"api_key": "key"},
        options={"affective_dialog": True},
        entry_id="test-entry",
        title="Test",
        async_on_unload=lambda _: None,
        add_update_listener=lambda _listener: lambda: None,
    )
    client = AsyncMock(spec=gemini.GeminiLiveClient)
    factory = AsyncMock(return_value=client)
    monkeypatch.setattr(gemini, "async_create_gemini_client", factory)
    await async_setup_entry(hass, entry)
    factory.assert_not_awaited()
    voice = stt.GeminiLiveSTT(entry)
    voice.hass = hass
    agent = conversation.GeminiLiveConversationAgent(hass, entry)
    assert await voice._async_create_client("key") is client
    assert await agent._async_create_client("key") is client
    factory.assert_awaited_once_with(hass, "key", True)
    assert await async_unload_entry(hass, entry)
    client.async_close.assert_awaited_once_with(hass)

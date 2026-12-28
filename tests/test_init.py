"""Tests for Gemini Live integration setup."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from custom_components import gemini_live
from custom_components.gemini_live import async_setup_entry, conversation, stt, tts
from custom_components.gemini_live.const import CONF_SUPPORT_BARGE_IN, DOMAIN
from custom_components.gemini_live.device import entry_device_info


async def test_migrate_gpt_live_settings_in_data_and_options():
    entry = SimpleNamespace(
        version=1,
        minor_version=1,
        data={
            "provider": "openai_live", "live_reasoning_effort": "high",
            "live_follow_up_timeout": 0, "transcribe_openai_live": True,
        },
        options={
            "live_reasoning_effort": "minimal", "live_web_search": False,
            "backend_model": "selected", "live_backend_model": "legacy",
        },
    )
    updates = {}
    hass = SimpleNamespace(config_entries=SimpleNamespace(
        async_update_entry=lambda _entry, **kwargs: updates.update(kwargs)
    ))

    assert await gemini_live.async_migrate_entry(hass, entry)
    assert updates["minor_version"] == 2
    assert updates["data"] == {
        "provider": "openai_live", "thinking_level": "high",
        "follow_up_timeout": 0, "transcribe": True,
    }
    assert updates["options"] == {
        "thinking_level": "minimal", "web_search": False, "backend_model": "selected",
    }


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
    device = entry_device_info(entry)
    assert device["identifiers"] == {(DOMAIN, "kitchen")}
    assert device["name"] == entry.title
    assert device["model"] == "selected"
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
        assert entity.device_info == {**device, "manufacturer": entity.integration_name}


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

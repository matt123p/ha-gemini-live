"""Shared Home Assistant device for a live provider entry."""

from homeassistant.config_entries import ConfigEntry
from homeassistant.helpers.device_registry import DeviceInfo

from .const import CONF_MODEL, DOMAIN


def entry_device_info(
    entry: ConfigEntry, provider_name: str | None = None
) -> DeviceInfo:
    """Use the same registry identifier as the existing usage sensors."""
    device = DeviceInfo(
        identifiers={(DOMAIN, entry.entry_id)},
        name=getattr(entry, "title", None) or provider_name or "Gemini Live",
        model=entry.options.get(CONF_MODEL, entry.data.get(CONF_MODEL)),
    )
    if provider_name:
        device["manufacturer"] = provider_name
    return device

"""Usage and cost diagnostics for realtime providers reporting per-response usage."""

from homeassistant.components.sensor import SensorEntity
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import EntityCategory
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.entity_platform import AddEntitiesCallback
from homeassistant.helpers.event import async_track_time_change

from .const import DOMAIN
from .meter import KEYS


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up the usage sensors for entries that report usage."""
    meter = hass.data[DOMAIN][entry.entry_id].get("meter")
    if meter is None:
        return
    async_add_entities(UsageSensor(meter, key) for key in KEYS)

    @callback
    def midnight(_now) -> None:
        meter.changed()

    entry.async_on_unload(
        async_track_time_change(hass, midnight, hour=0, minute=0, second=0)
    )


class UsageSensor(SensorEntity):
    """One diagnostic sensor backed by the entry's usage meter."""

    _attr_should_poll = False
    _attr_has_entity_name = True
    _attr_entity_category = EntityCategory.DIAGNOSTIC

    def __init__(self, meter, key: str) -> None:
        """Initialize the usage sensor."""
        self.meter = meter
        self.key = key
        self._attr_unique_id = f"{meter.id}_{key}"
        self._attr_translation_key = key
        self._attr_device_info = meter.device_info
        self._attr_native_unit_of_measurement = (
            "CNY"
            if key.endswith("cost")
            else "ms"
            if key.endswith("_ms")
            else None
            if key.endswith(("connections", "requests"))
            else "tokens"
        )
        if key.endswith("cost"):
            self._attr_suggested_display_precision = 2

    async def async_added_to_hass(self) -> None:
        """Subscribe to meter updates."""
        self.meter.listeners.add(self.async_write_ha_state)
        self.async_on_remove(
            lambda: self.meter.listeners.discard(self.async_write_ha_state)
        )

    @property
    def available(self) -> bool:
        """Only expose the sensor once a value was measured."""
        return self.native_value is not None

    @property
    def native_value(self):
        """Return the latest measured value."""
        return self.meter.snapshot().get(self.key)

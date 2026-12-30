"""Home Assistant diagnostic sensors for each live model entry."""

from homeassistant.components.sensor import SensorEntity, SensorStateClass
from homeassistant.const import EntityCategory
from homeassistant.core import callback
from homeassistant.helpers.device_registry import DeviceInfo
from homeassistant.helpers.event import async_track_time_change

from .const import DOMAIN, GEMINI_SESSION_MANAGER_KEY
from .device import entry_device_info
from .meter import UsageMeter


async def async_setup_entry(hass, entry, async_add_entities) -> None:
    """Only add optional metrics once a provider has supplied a value."""
    data = hass.data[DOMAIN][entry.entry_id]
    meter = data[GEMINI_SESSION_MANAGER_KEY].meter
    device = entry_device_info(entry)
    added: set[str] = set()

    @callback
    def discover() -> None:
        new = meter.snapshot().keys() - added
        if new:
            added.update(new)
            async_add_entities([UsageSensor(meter, key, device) for key in sorted(new)])

    @callback
    def midnight(_now) -> None:
        meter.changed()

    discover()
    meter.listeners.add(discover)
    entry.async_on_unload(lambda: meter.listeners.discard(discover))
    entry.async_on_unload(
        async_track_time_change(hass, midnight, hour=0, minute=0, second=0)
    )


class UsageSensor(SensorEntity):
    """One local counter or measurement, updated without polling."""

    _attr_has_entity_name = True
    _attr_should_poll = False
    _attr_entity_category = EntityCategory.DIAGNOSTIC

    def __init__(self, meter: UsageMeter, key: str, device: DeviceInfo) -> None:
        self.meter = meter
        self.key = key
        self._attr_unique_id = f"{meter.entry.entry_id}_usage_{key}"
        self._attr_translation_key = key
        self._attr_device_info = device
        if key == "budget_blocked":
            return
        if key.endswith("cost"):
            self._attr_native_unit_of_measurement = meter.currency
            self._attr_suggested_display_precision = 6
        elif key.endswith("_ms"):
            self._attr_native_unit_of_measurement = "ms"
        elif key.endswith("voice_seconds"):
            self._attr_native_unit_of_measurement = "s"
        elif not key.endswith(("requests", "connections", "_calls", "_sessions", "_responses")):
            self._attr_native_unit_of_measurement = "tokens"
        self._attr_state_class = (
            SensorStateClass.TOTAL_INCREASING
            if key.startswith(("day_", "month_"))
            else SensorStateClass.MEASUREMENT
        )

    async def async_added_to_hass(self) -> None:
        self.meter.listeners.add(self.async_write_ha_state)
        self.async_on_remove(
            lambda: self.meter.listeners.discard(self.async_write_ha_state)
        )

    @property
    def native_value(self):
        return self.meter.snapshot().get(self.key)

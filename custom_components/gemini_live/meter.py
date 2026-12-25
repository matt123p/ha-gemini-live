"""Per-entry usage and cost counters. Missing measurements are not zero."""

from time import monotonic

from homeassistant.components import persistent_notification
from homeassistant.helpers.device_registry import DeviceInfo
from homeassistant.helpers.storage import Store
from homeassistant.util import dt

from .const import (
    CONF_FLOOR,
    CONF_MODEL,
    CONF_PROVIDER,
    DEFAULT_SILENCE_FLOOR,
    DOMAIN,
    PROVIDER_NAMES,
)

PARTS = ("input_text", "input_audio", "output_text", "output_audio")
PERIODS = ("day", "month")
LIMITS = ("tokens", "cost")
KEYS = (
    "tokens",
    "input",
    "output",
    *PARTS,
    "cached",
    "duration_ms",
    "first_ms",
    "cost",
    *(f"{p}_{k}" for p in PERIODS for k in (*LIMITS, "requests", "connections")),
)


class BudgetExceeded(RuntimeError):
    """Raised when a metered provider may not start another paid response."""


class Meter:
    """Track per-response usage and enforce optional token/cost limits."""

    def __init__(self, hass, entry, config):
        self.hass = hass
        self.id = entry.entry_id
        provider = config.get(CONF_PROVIDER)
        self.name = (
            getattr(entry, "title", None)
            or PROVIDER_NAMES.get(provider)
            or DOMAIN
        )
        self.c = {
            k: v
            for k, v in config.items()
            if k.startswith(("limit_", "price_"))
            or k in (CONF_PROVIDER, CONF_FLOOR)
        }
        self.store = Store(hass, 1, f"{DOMAIN}.usage.{self.id}")
        self.data = {}
        self.listeners = set()
        self.device_info = DeviceInfo(
            identifiers={(DOMAIN, self.id)},
            name=self.name,
            manufacturer=PROVIDER_NAMES.get(provider, provider),
            model=config.get(CONF_MODEL),
        )

    def periods(self):
        date = dt.now().date().isoformat()
        for p, key in zip(PERIODS, (date, date[:7])):
            if self.data.get(p, {}).get("date") != key:
                self.data[p] = {"date": key}
            d = self.data[p]
            if d.get("unpriced") and all(self.c.get("price_" + k) for k in PARTS):
                pending = d.pop("unpriced")
                d["cost"] = (
                    d.get("cost", 0)
                    + sum(pending[k] * self.c["price_" + k] for k in PARTS) / 1e6
                )
            yield p, d

    def snapshot(self):
        result = dict(self.data.get("last", {}))
        for p, d in self.periods():
            for k in ("connections", "requests", "tokens", "cost"):
                if (
                    k in d
                    and not d.get("missing_" + k)
                    and not (k == "cost" and d.get("unpriced"))
                ):
                    result[p + "_" + k] = d[k]
        return result

    def changed(self):
        self.store.async_delay_save(lambda: self.data, 1)
        for fn in tuple(self.listeners):
            fn()

    def opened(self):
        for _, d in self.periods():
            d["connections"] = d.get("connections", 0) + 1
        self.changed()

    def blocked(self):
        blocked = False
        for p, d in self.periods():
            for k in LIMITS:
                cap = self.c.get(f"limit_{p}_{k}", 0)
                if not cap:
                    continue
                ratio = d.get(k, 0) / cap
                unknown = d.get("missing_" + k) or (
                    k == "cost" and not all(self.c.get("price_" + x) for x in PARTS)
                )
                level = 2 if unknown or ratio >= 1 else 1 if ratio >= 0.8 else 0
                blocked |= level == 2
                if level > d.get("warn_" + k, 0):
                    d["warn_" + k] = level
                    reason = "missing usage or price" if unknown else f"{ratio:.1%}"
                    persistent_notification.async_create(
                        self.hass,
                        f"{p} {k}: {reason}. "
                        + (
                            "New requests are paused."
                            if level == 2
                            else "Warning threshold reached."
                        )
                        + " Costs are estimates; the official bill is authoritative.",
                        "Gemini Live",
                        f"{self.id}_{p}_{k}",
                    )
                    self.changed()
        return blocked

    def record(self, response, start, first):
        rid = response.get("id")
        seen = self.data.setdefault("seen", [])
        if rid:
            if rid in seen:
                return
            seen.append(rid)
            del seen[:-512]
        usage = response.get("usage") or {}
        suffix = (
            "_token_details"
            if self.c.get(CONF_PROVIDER) == "openai"
            else "_tokens_details"
        )
        i = usage.get("input" + suffix) or {}
        o = usage.get("output" + suffix) or {}
        row = dict(
            tokens=usage.get("total_tokens"),
            input=usage.get("input_tokens"),
            output=usage.get("output_tokens"),
            cached=i.get("cached_tokens"),
            input_text=i.get("text_tokens"),
            input_audio=i.get("audio_tokens"),
            output_text=o.get("text_tokens"),
            output_audio=o.get("audio_tokens"),
        )
        row = {k: v for k, v in row.items() if type(v) is int and v >= 0}
        if start is not None:
            row["duration_ms"] = round((monotonic() - start) * 1000)
            if first is not None:
                row["first_ms"] = round((first - start) * 1000)
        if all(k in row and self.c.get("price_" + k) for k in PARTS):
            row["cost"] = sum(row[k] * self.c["price_" + k] for k in PARTS) / 1e6
        self.data["last"] = row
        for _, d in self.periods():
            d["requests"] = d.get("requests", 0) + 1
            for k in LIMITS:
                if k in row:
                    d[k] = d.get(k, 0) + row[k]
                elif k == "cost" and all(part in row for part in PARTS):
                    pending = d.setdefault("unpriced", {})
                    for part in PARTS:
                        pending[part] = pending.get(part, 0) + row[part]
                else:
                    d["missing_" + k] = True
        self.blocked()
        self.changed()


class Tracker:
    """Mixin that feeds provider events into the entry's meter."""

    meter = None
    start = None
    first = None

    def ensure_budget(self) -> None:
        """Raise when the entry may not start another paid response."""
        if self.meter is not None and self.meter.blocked():
            raise BudgetExceeded("Voice budget exhausted")

    def begin(self):
        self.start = monotonic()
        self.first = None

    def observe(self, event):
        kind = event.get("type", "")
        if kind == "input_audio_buffer.speech_stopped":
            self.begin()
        if (
            kind.startswith("response.")
            and kind.endswith(".delta")
            and self.first is None
        ):
            self.first = monotonic()
        if kind == "response.done" and self.meter:
            response = dict(event.get("response") or {})
            if not response.get("id"):
                response["id"] = event.get("event_id")
            self.meter.record(response, self.start, self.first)
            self.start = self.first = None


__all__ = [
    "BudgetExceeded",
    "KEYS",
    "LIMITS",
    "PARTS",
    "PERIODS",
    "DEFAULT_SILENCE_FLOOR",
    "Meter",
    "Tracker",
]

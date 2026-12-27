"""Local usage accounting for one Home Assistant config entry."""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import AsyncIterator, Callable
from time import monotonic
from typing import Any

from homeassistant.components import persistent_notification
from homeassistant.helpers.storage import Store
from homeassistant.util import dt

from .const import (
    CONF_PROVIDER,
    DOMAIN,
    PROVIDER_OPENAI,
    PROVIDER_OPENAI_LIVE,
    PROVIDER_QWEN,
    PROVIDER_QWEN_CN,
)
from .live import LiveEvent, LiveSession, LiveToolResponse
from .usage import realtime_usage

USAGE_OPTIONS = "usage_budget"
PERIODS = ("day", "month")
LIMITS = ("requests", "tokens", "cost")
PRICE_KEYS = (
    "price_request",
    "price_input",
    "price_output",
    "price_input_audio",
    "price_output_audio",
    "price_cached",
)
LIVE_USAGE_TOTALS = (
    "voice_seconds", "unconfirmed_sessions", "delegated_responses",
    "delegated_input", "delegated_output", "delegated_cached", "delegated_tokens",
    "function_calls", "web_search_calls",
)


class BudgetExceeded(Exception):
    """An optional local limit prevents another request."""


def usage_store(hass, entry_id: str) -> Store:
    return Store(hass, 1, f"{DOMAIN}.usage.{entry_id}")


def estimate_cost(counts: dict[str, int], rates: dict[str, float]) -> float | None:
    """Apply base input/output rates and optional modality overrides."""
    if not rates.get("price_input") or not rates.get("price_output"):
        return None
    amount = 0.0
    for side in ("input", "output"):
        if side not in counts:
            return None
        base = rates[f"price_{side}"]
        amount += counts[side] * base
        overrides = ("input_audio", "cached") if side == "input" else ("output_audio",)
        remaining = counts[side]
        for key in overrides:
            if rate := rates.get(f"price_{key}"):
                # Cache and audio can overlap. Do not quote a price if these
                # categories cannot be reconciled with the reported total.
                if key not in counts or counts[key] > remaining:
                    return None
                remaining -= counts[key]
                amount += counts[key] * (rate - base)
    return amount / 1_000_000


class UsageMeter:
    """Keep calendar totals and the latest measurements, never user content."""

    def __init__(self, hass, entry, store: Store, data: dict[str, Any]) -> None:
        self.hass = hass
        self.entry = entry
        self.options = entry.options.get(USAGE_OPTIONS, {})
        self.duration_billed = entry.data.get(CONF_PROVIDER) == PROVIDER_OPENAI_LIVE
        self.per_response_usage = entry.data.get(CONF_PROVIDER) in (
            PROVIDER_OPENAI,
            PROVIDER_QWEN,
            PROVIDER_QWEN_CN,
        )
        self.store = store
        self.data = data
        self.currency = hass.config.currency
        self.listeners: set[Callable[[], None]] = set()
        self.seen: deque[str] = deque(maxlen=512)
        self.rollover()

    def rollover(self) -> None:
        today = dt.now().date().isoformat()
        for period, date in zip(PERIODS, (today, today[:7]), strict=True):
            if self.data.get(period, {}).get("date") != date:
                self.data[period] = {"date": date, "requests": 0, "connections": 0}
        if self.data.get("currency") != self.currency:
            for key in (*PERIODS, "last"):
                self.data.get(key, {}).pop("cost", None)
            self.data["currency"] = self.currency

    def snapshot(self) -> dict:
        result = dict(self.data.get("last", {}))
        result.update(self.data.get("last_live", {}))
        for period in PERIODS:
            row = self.data[period]
            for key in (*LIMITS, "connections", *LIVE_USAGE_TOTALS):
                if key in row and not row.get("missing_" + key):
                    result[f"{period}_{key}"] = row[key]
        result["budget_blocked"] = "yes" if self.blocked() else "no"
        return result

    def blocked(self, *, continuation: bool = False, notify: bool = False) -> bool:
        blocked = False
        for period in PERIODS:
            row = self.data[period]
            for key in LIMITS:
                cap = self.options.get(f"limit_{period}_{key}")
                # A fixed-price request is charged once at admission. Let that
                # request finish, including tools, even if it used the last slot.
                if not cap or (
                    continuation
                    and (
                        key == "requests"
                        or (key == "cost" and self.options.get("price_request"))
                    )
                ):
                    continue
                unknown = row.get("missing_" + key)
                ratio = round(row.get(key, 0) / cap, 12)
                level = 2 if unknown or ratio >= 1 else 1 if ratio >= 0.8 else 0
                blocked |= level == 2
                if notify and level > row.get("warn_" + key, 0):
                    row["warn_" + key] = level
                    reason = "usage unavailable" if unknown else f"{ratio:.0%} used"
                    action = (
                        "New requests paused." if level == 2 else "Approaching limit."
                    )
                    persistent_notification.async_create(
                        self.hass,
                        f"{self.entry.title} — {period} {key} ({reason}). {action}",
                        "Gemini Live budget",
                        f"{DOMAIN}_{self.entry.entry_id}_{period}_{key}",
                    )
        return blocked

    def check(self, *, continuation: bool = False) -> None:
        self.rollover()
        if self.blocked(continuation=continuation, notify=True):
            raise BudgetExceeded(
                "Local usage limit reached or usage unavailable. Check Usage and budgets."
            )

    def changed(self) -> None:
        self.rollover()
        self.blocked(notify=True)
        self.store.async_delay_save(lambda: self.data, 1)
        for listener in tuple(self.listeners):
            listener()

    def add(self, **values: int | float | None) -> None:
        self.rollover()
        for period in PERIODS:
            row = self.data[period]
            for key, value in values.items():
                if value is None:
                    row["missing_" + key] = True
                else:
                    row[key] = row.get(key, 0) + value
        self.changed()

    def record_live_backend(self, response: dict) -> None:
        """Record one distinct delegated response's usage for token budgets."""
        response_id = response.get("id")
        if response_id in self.seen:
            return
        if response_id:
            self.seen.append(response_id)
        usage = {}
        if isinstance(response.get("usage"), dict):
            usage = realtime_usage(response).usage or {}
        self.add(
            tokens=usage.get("tokens"),
            delegated_responses=1,
            **{f"delegated_{key}": usage[key]
               for key in ("input", "output", "cached", "tokens") if key in usage},
        )

    def reserve_live_start(self) -> None:
        """Check and reserve together before attempting a billable session.start."""
        self.check()
        self.add(requests=1, connections=1)

    def record_unfinished_live_backend(self) -> None:
        """Do not admit new work under a token cap with unmeasured usage."""
        if any(self.options.get(f"limit_{period}_tokens") for period in PERIODS):
            self.add(tokens=None)

    def record_live_session(
        self, seconds: int | None, finalized: bool, function_calls: int, web_search_calls: int
    ) -> None:
        """Record one duration snapshot; partial reports are explicitly unconfirmed."""
        counts = {
            "unconfirmed_sessions": int(not finalized or seconds is None),
            "function_calls": function_calls,
            "web_search_calls": web_search_calls,
        }
        if seconds is not None:
            counts["voice_seconds"] = seconds
        self.data["last_live"] = counts
        self.add(**counts)


class MeteredTurn:
    """Wrap one acquisition, including tool continuations on the same session."""

    def __init__(self, session: LiveSession, meter: UsageMeter) -> None:
        self.session = session
        self.meter = meter
        self.started: float | None = None
        self.first: float | None = None
        self.completed: float | None = None
        self.pending: Counter[str] = Counter()
        self.total: Counter[str] = Counter()
        self.responded = False
        self.reported = False
        self.missing: set[str] = set()

    @property
    def last_outgoing(self):
        return getattr(self.session, "last_outgoing", "unknown")

    @property
    def is_open(self) -> bool:
        return self.session.is_open

    def _start(self) -> None:
        if self.started is not None:
            return
        if self.meter.duration_billed:
            # GPT Live reserves at session.start, before any input is sent.
            self.started = monotonic()
            return
        # Recheck after connection setup. Another satellite may have used the
        # last available request while this one was connecting.
        self.meter.check()
        self.started = monotonic()
        if flat := self.meter.options.get("price_request"):
            self.total["cost"] = flat
            self.meter.add(requests=1, cost=flat)
        else:
            self.meter.add(requests=1)

    async def send_audio(self, audio: bytes) -> None:
        if audio:
            self._start()
        await self.session.send_audio(audio)

    async def end_audio(self) -> None:
        if not self.meter.duration_billed:
            self.meter.check(continuation=True)
        await self.session.end_audio()

    async def send_text(self, text: str) -> None:
        self._start()
        await self.session.send_text(text)

    async def send_tool_responses(self, responses: list[LiveToolResponse]) -> None:
        self.meter.check(continuation=True)
        await self.session.send_tool_responses(responses)

    def _record(self, *, final: bool = False) -> None:
        if self.started is None:
            return
        rates = self.meter.options
        updates = {}
        if self.pending or (
            final and self.responded and not self.reported and not self.meter.duration_billed
        ):
            self.reported = True
            updates["tokens"] = self.pending.get("tokens")
            if rates.get("price_input"):
                updates["cost"] = estimate_cost(self.pending, rates)
            self.missing.update(key for key, value in updates.items() if value is None)
            self.total.update(self.pending)
            self.pending.clear()
            if updates.get("cost") is not None:
                self.total["cost"] += updates["cost"]
        if not final and not updates:
            return
        row = dict(self.total)
        for key in self.missing:
            row.pop(key, None)
        row["duration_ms"] = round(
            ((self.completed or monotonic()) - self.started) * 1000
        )
        if self.first is not None:
            row["first_ms"] = round((self.first - self.started) * 1000)
        self.meter.data["last"] = row
        self.meter.add(**updates)

    def finish(self) -> None:
        self._record(final=True)

    async def receive(self) -> AsyncIterator[LiveEvent]:
        async for event in self.session.receive():
            if event.usage is not None:
                if event.usage_id:
                    if event.usage_id in self.meter.seen:
                        continue
                    self.meter.seen.append(event.usage_id)
                if event.usage_snapshot:
                    self.pending.clear()
                self.pending.update(event.usage)
                continue
            if event.text or event.audio or event.output_transcript or event.tool_calls:
                self.responded = True
                self.completed = None
                if self.first is None:
                    self.first = monotonic()
            if event.turn_complete or event.tool_calls or event.interrupted:
                if event.turn_complete:
                    self.completed = monotonic()
                # In OpenAI and Qwen a tool call ends a billed response. Other
                # providers may report usage only after the tool has returned.
                boundary = event.turn_complete or (
                    bool(event.tool_calls) and self.meter.per_response_usage
                )
                self._record(final=boundary and not event.interrupted)
                if boundary:
                    self.responded = self.reported = False
            yield event

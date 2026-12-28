"""Live voice-model integration for Gemini and OpenAI."""

import logging

from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.storage import Store

from . import conversation, stt, tts  # noqa: F401
from .const import (
    CONF_API_KEY,
    CONF_BACKEND_INSTRUCTIONS,
    CONF_BACKEND_MODEL,
    CONF_CONTEXT_EXPIRY,
    CONF_DETAILED_LOGGING,
    CONF_ELEVENLABS_AGENT_ID,
    CONF_FOLLOW_UP_TIMEOUT,
    CONF_PROVIDER,
    CONF_SPEECH_EAGERNESS,
    CONF_THINKING_LEVEL,
    CONF_TRANSCRIBE,
    CONF_WEB_SEARCH,
    DOMAIN,
    ELEVENLABS_CACHE_KEY,
    ELEVENLABS_CACHE_SAVE_KEY,
    ELEVENLABS_CACHE_STORE_KEY,
    GEMINI_SESSION_MANAGER_KEY,
    GEMINI_TURN_STORE_KEY,
    OPENAI_LIVE_CLIENT_KEY,
    PROVIDER_ELEVENLABS,
    PROVIDER_OPENAI_LIVE,
)
from .elevenlabs import (
    ElevenLabsAgentsError,
    agent_language,
    async_delete_agent,
    async_delete_tools,
    async_update_agent,
)
from .meter import UsageMeter, usage_store
from .openai_live import OpenAILiveClient
from .runtime import LiveSessionManager, TurnStore
from .utils import set_detailed_logging

_LOGGER = logging.getLogger(__name__)
_ELEVENLABS_STORE_VERSION = 1
_GPT_LIVE_LEGACY_SETTINGS = {
    "transcribe_openai_live": CONF_TRANSCRIBE,
    "live_backend_model": CONF_BACKEND_MODEL,
    "live_backend_instructions": CONF_BACKEND_INSTRUCTIONS,
    "live_reasoning_effort": CONF_THINKING_LEVEL,
    "live_speech_eagerness": CONF_SPEECH_EAGERNESS,
    "live_web_search": CONF_WEB_SEARCH,
    "live_follow_up_timeout": CONF_FOLLOW_UP_TIMEOUT,
    "live_context_expiry": CONF_CONTEXT_EXPIRY,
}
PLATFORMS = ["stt", "tts", "conversation", "sensor"]


def _elevenlabs_store(hass: HomeAssistant, entry_id: str) -> Store[dict]:
    """Return the store recording the ElevenLabs tools created for an entry."""
    return Store(hass, _ELEVENLABS_STORE_VERSION, f"{DOMAIN}.elevenlabs.{entry_id}")


async def async_migrate_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Keep settings saved by early GPT Live installs under the shared keys."""
    if entry.version != 1:
        return False
    if entry.minor_version < 2:
        data, options = dict(entry.data), dict(entry.options)
        if options.get(CONF_PROVIDER, data.get(CONF_PROVIDER)) == PROVIDER_OPENAI_LIVE:
            for settings in (data, options):
                for old, new in _GPT_LIVE_LEGACY_SETTINGS.items():
                    if old in settings:
                        settings.setdefault(new, settings.pop(old))
        hass.config_entries.async_update_entry(entry, data=data, options=options, minor_version=2)
    return True


async def async_setup_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Set up a live voice-model provider from a config entry."""
    config = {**entry.data, **entry.options}
    hass.data.setdefault(DOMAIN, {})
    set_detailed_logging(bool(config.get(CONF_DETAILED_LOGGING, False)))

    storage = usage_store(hass, entry.entry_id)
    meter = UsageMeter(hass, entry, storage, await storage.async_load() or {})
    use_openai_live = config.get(CONF_PROVIDER) == PROVIDER_OPENAI_LIVE
    hass.data[DOMAIN][entry.entry_id] = entry_data = {
        **config,
        GEMINI_SESSION_MANAGER_KEY: LiveSessionManager(meter, close_after_turn=use_openai_live),
        GEMINI_TURN_STORE_KEY: TurnStore(),
    }
    if use_openai_live:
        # GPT Live has no reusable socket. Its adapter keeps local history across
        # STT and typed turns and finalizes outstanding usage when the entry unloads.
        entry_data[OPENAI_LIVE_CLIENT_KEY] = OpenAILiveClient(
            async_get_clientsession(hass), config, meter
        )

    if config.get(CONF_PROVIDER) == PROVIDER_ELEVENLABS:
        store = _elevenlabs_store(hass, entry.entry_id)
        cache = await store.async_load() or {}
        hass.data[DOMAIN][entry.entry_id][ELEVENLABS_CACHE_KEY] = cache
        hass.data[DOMAIN][entry.entry_id][ELEVENLABS_CACHE_STORE_KEY] = store
        hass.data[DOMAIN][entry.entry_id][ELEVENLABS_CACHE_SAVE_KEY] = (
            lambda: store.async_delay_save(lambda: cache, 1)
        )
        # Bring the agent up to date with this version's base settings, so an
        # update needs no reconfigure. A failure only delays that until the
        # next start; conversations still work with the older settings.
        entry.async_create_background_task(
            hass,
            _async_refresh_agent(hass, config),
            f"{DOMAIN} refresh ElevenLabs agent",
        )

    # Register options update listener to reload integration when changed
    entry.async_on_unload(entry.add_update_listener(update_listener))

    # Forward setup to the platforms
    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    return True

async def async_unload_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Unload a config entry."""
    unload_ok = await hass.config_entries.async_unload_platforms(
        entry, PLATFORMS
    )
    if unload_ok:
        entry_data = hass.data[DOMAIN][entry.entry_id]
        if live_client := entry_data.get(OPENAI_LIVE_CLIENT_KEY):
            live_client.unload()
        await entry_data[GEMINI_SESSION_MANAGER_KEY].async_close_all()
        if live_client:
            await live_client.async_close_sessions()
        entry_data[GEMINI_TURN_STORE_KEY].clear()
        meter = entry_data[GEMINI_SESSION_MANAGER_KEY].meter
        await meter.store.async_save(meter.data)
        if store := entry_data.get(ELEVENLABS_CACHE_STORE_KEY):
            # Write now, so a reload reads the latest tool IDs and no delayed
            # write recreates the file after the entry is removed.
            await store.async_save(entry_data[ELEVENLABS_CACHE_KEY])
        hass.data[DOMAIN].pop(entry.entry_id)
    return unload_ok

async def update_listener(hass: HomeAssistant, entry: ConfigEntry) -> None:
    """Handle options update by reloading the entry."""
    _LOGGER.debug("Live model entry updated, reloading")
    await hass.config_entries.async_reload(entry.entry_id)


async def _async_refresh_agent(hass: HomeAssistant, config: dict) -> None:
    """Reapply the integration's base settings to the entry's agent."""
    agent_id = config.get(CONF_ELEVENLABS_AGENT_ID)
    if not agent_id:
        return
    try:
        await async_update_agent(
            async_get_clientsession(hass),
            config.get(CONF_API_KEY, ""),
            agent_id,
            agent_language(hass.config.language),
        )
    except ElevenLabsAgentsError as exc:
        _LOGGER.warning("Could not update the ElevenLabs agent: %s", exc)


async def async_remove_entry(hass: HomeAssistant, entry: ConfigEntry) -> None:
    """Remove local usage history and any managed ElevenLabs resources."""
    await usage_store(hass, entry.entry_id).async_remove()
    config = {**entry.data, **entry.options}
    if config.get(CONF_PROVIDER) != PROVIDER_ELEVENLABS:
        return
    store = _elevenlabs_store(hass, entry.entry_id)
    cache = await store.async_load() or {}
    http_session = async_get_clientsession(hass)
    api_key = config.get(CONF_API_KEY, "")
    errors: list[ElevenLabsAgentsError] = []
    # Detach the tools by removing their dedicated agent first. An error
    # deleting one resource must not skip cleanup of all the others.
    if agent_id := config.get(CONF_ELEVENLABS_AGENT_ID):
        try:
            await async_delete_agent(http_session, api_key, agent_id)
        except ElevenLabsAgentsError as exc:
            if exc.status != 404:
                errors.append(exc)
    try:
        await async_delete_tools(http_session, api_key, cache)
    except ElevenLabsAgentsError as exc:
        errors.append(exc)
    if errors:
        _LOGGER.warning(
            "Could not delete the ElevenLabs agent and tools for %s; remove "
            "them in the ElevenLabs dashboard: %s",
            entry.title,
            "; ".join(str(exc) for exc in errors),
        )
        # Keep the remaining IDs for diagnosis or a later cleanup attempt.
        await store.async_save(cache)
    else:
        await store.async_remove()

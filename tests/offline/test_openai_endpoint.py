"""Offline checks for the custom-endpoint rules, without Home Assistant.

Run from the repository root:

    python -B -m unittest discover -s tests/offline -v

The component package imports Home Assistant in ``__init__.py``, so the
adapter modules are loaded under a private package alias whose ``__path__``
points at the real component directory. No production code is duplicated.
"""

from __future__ import annotations

import asyncio
import importlib
import sys
import types
import unittest
from pathlib import Path

COMPONENT = Path(__file__).resolve().parents[2] / "custom_components" / "gemini_live"
ALIAS = "_offline_gemini_live"


def _load(name: str):
    package = sys.modules.get(ALIAS)
    if package is None:
        package = types.ModuleType(ALIAS)
        package.__path__ = [str(COMPONENT)]
        sys.modules[ALIAS] = package
    return importlib.import_module(f"{ALIAS}.{name}")


adapter = _load("openai")
contract = _load("live")


class FakeMessage:
    def __init__(self, payload: str) -> None:
        from aiohttp import WSMsgType

        self.type = WSMsgType.TEXT
        self.data = payload


class FakeSocket:
    """A websocket that replays scripted frames, then repeats the last one."""

    def __init__(self, frames: list[str], *, closed: bool = False) -> None:
        self.frames = frames
        self.closed = closed
        self.close_code: int | None = None
        self.sent: list[dict] = []
        self.close_calls = 0

    async def receive(self):
        # Yield so an asyncio timeout around a quiet socket can fire.
        await asyncio.sleep(0.005)
        payload = self.frames.pop(0) if len(self.frames) > 1 else self.frames[0]
        return FakeMessage(payload)

    async def send_json(self, event) -> None:
        self.sent.append(event)

    async def close(self) -> None:
        self.close_calls += 1
        self.closed = True


class FakeSession:
    def __init__(self, socket_factory) -> None:
        self.socket_factory = socket_factory
        self.calls: list[tuple[str, dict]] = []

    async def ws_connect(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.socket_factory()


def config(**overrides):
    settings = {
        "model": "gpt-realtime",
        "voice": "marin",
        "system_instruction": "be brief",
        "tools": [],
        "transcribe_output": False,
        "support_barge_in": False,
    }
    settings.update(overrides)
    return contract.LiveConfig(**settings)


ACK = '{"type": "session.updated", "session": {}}'


class EndpointValidationTests(unittest.TestCase):
    def test_cloud_needs_an_api_key(self):
        errors = adapter.validate_endpoint_settings(
            endpoint="", api_key="", bearer_token=""
        )
        self.assertEqual(errors, {"api_key": "api_key_required"})

    def test_bearer_needs_an_endpoint(self):
        errors = adapter.validate_endpoint_settings(
            endpoint="  ", api_key="sk-test", bearer_token="tok"
        )
        self.assertEqual(errors, {"bearer_token": "bearer_requires_endpoint"})

    def test_custom_endpoint_is_valid_without_credentials(self):
        errors = adapter.validate_endpoint_settings(
            endpoint="ws://127.0.0.1:8080/v1/realtime",
            api_key="",
            bearer_token="",
        )
        self.assertEqual(errors, {})

    def test_invalid_endpoints_are_rejected(self):
        for bad in (
            "http://127.0.0.1:8080/v1/realtime",
            "ws://127.0.0.1:8080/v1/realtime?model=x",
            "ws://user:pass@127.0.0.1:8080/v1/realtime",
            "ws://127.0.0.1:8080/v1/realtime#frag",
            "ws://127.0.0.1:notaport/v1/realtime",
            "ws:///v1/realtime",
        ):
            with self.assertRaises(adapter.RealtimeEndpointError, msg=bad):
                adapter.resolve_realtime_endpoint(bad)
            self.assertEqual(
                adapter.validate_endpoint_settings(
                    endpoint=bad, api_key="", bearer_token=""
                ),
                {"base_url": "invalid_endpoint"},
                msg=bad,
            )

    def test_path_and_trailing_slash_are_preserved(self):
        self.assertEqual(
            adapter.resolve_realtime_endpoint("  ws://mac.local:9000/v1/realtime/  "),
            "ws://mac.local:9000/v1/realtime/",
        )


class TransportTests(unittest.IsolatedAsyncioTestCase):
    async def _connect(self, client, cfg=None):
        socket = FakeSocket([ACK])
        session = FakeSession(lambda: socket)
        client._session = session
        async with client.connect(cfg or config()):
            pass
        return session.calls[0], socket

    async def test_cloud_defaults_are_unchanged(self):
        client = adapter.OpenAIRealtimeClient(None, "sk-test")
        (url, kwargs), _ = await self._connect(client)
        self.assertEqual(url, "wss://api.openai.com/v1/realtime")
        self.assertEqual(kwargs["headers"], {"Authorization": "Bearer sk-test"})
        self.assertEqual(kwargs["params"], {"model": "gpt-realtime"})
        self.assertEqual(kwargs["heartbeat"], 20)

    async def test_custom_endpoint_never_reuses_the_cloud_key(self):
        client = adapter.OpenAIRealtimeClient(
            None, "sk-OLD", base_url="ws://127.0.0.1:8080/v1/realtime"
        )
        (url, kwargs), _ = await self._connect(client)
        self.assertEqual(url, "ws://127.0.0.1:8080/v1/realtime")
        self.assertIsNone(kwargs["headers"])

    async def test_custom_endpoint_uses_only_its_own_bearer(self):
        client = adapter.OpenAIRealtimeClient(
            None,
            "sk-OLD",
            base_url="ws://127.0.0.1:8080/v1/realtime",
            bearer_token="endpoint-token",
        )
        (_, kwargs), _ = await self._connect(client)
        self.assertEqual(
            kwargs["headers"], {"Authorization": "Bearer endpoint-token"}
        )

    async def test_cloud_without_a_key_is_refused_before_connecting(self):
        with self.assertRaises(adapter.RealtimeEndpointError):
            adapter.OpenAIRealtimeClient(None, "")

    async def test_bearer_without_endpoint_is_refused_before_connecting(self):
        with self.assertRaises(adapter.RealtimeEndpointError):
            adapter.OpenAIRealtimeClient(None, "sk-test", bearer_token="tok")

    async def test_missing_ack_reports_the_configure_phase(self):
        original = adapter._CONFIGURE_TIMEOUT
        adapter._CONFIGURE_TIMEOUT = 0.05
        try:
            socket = FakeSocket(['{"type": "session.created"}'])
            session = FakeSession(lambda: socket)
            client = adapter.OpenAIRealtimeClient(
                None, "sk-test", base_url="ws://127.0.0.1:8080/v1/realtime"
            )
            client._session = session
            with self.assertRaises(adapter.OpenAIRealtimeError) as caught:
                async with client.connect(config()):
                    pass
            self.assertEqual(caught.exception.stage, "configure")
            self.assertIn("session.updated", str(caught.exception))
            self.assertEqual(socket.close_calls, 1)
        finally:
            adapter._CONFIGURE_TIMEOUT = original

    async def test_contradictory_audio_echo_fails_the_configure_phase(self):
        ack = (
            '{"type": "session.updated", "session": {"audio": {"output": '
            '{"format": {"rate": 44100}}}}}'
        )
        socket = FakeSocket([ack])
        session = FakeSession(lambda: socket)
        client = adapter.OpenAIRealtimeClient(
            None, "sk-test", base_url="ws://127.0.0.1:8080/v1/realtime"
        )
        client._session = session
        with self.assertRaises(adapter.OpenAIRealtimeError) as caught:
            async with client.connect(config()):
                pass
        self.assertEqual(caught.exception.stage, "configure")
        self.assertIn("44100", str(caught.exception))

    async def test_a_rejected_update_keeps_code_and_param(self):
        error = (
            '{"type": "error", "error": {"message": "unknown field", '
            '"code": "invalid_value", "param": "session.audio.input.transcription"}}'
        )
        socket = FakeSocket([error])
        session = FakeSession(lambda: socket)
        client = adapter.OpenAIRealtimeClient(
            None, "sk-test", base_url="ws://127.0.0.1:8080/v1/realtime"
        )
        client._session = session
        with self.assertRaises(adapter.OpenAIRealtimeError) as caught:
            async with client.connect(config()):
                pass
        self.assertEqual(caught.exception.stage, "configure")
        self.assertEqual(caught.exception.code, "invalid_value")
        self.assertEqual(
            caught.exception.param, "session.audio.input.transcription"
        )


if __name__ == "__main__":
    unittest.main()

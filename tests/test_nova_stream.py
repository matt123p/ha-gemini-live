"""Wire compatibility and HTTP/2 transport tests without AWS or credentials."""

import asyncio
from datetime import UTC, datetime
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from h2.config import H2Configuration
from h2.connection import H2Connection
from h2.events import DataReceived, RequestReceived, StreamEnded
import pytest

from gemini_live import nova_stream as wire


def test_manifest_avoids_aws_dependencies():
    manifest = json.loads(Path(wire.__file__).with_name("manifest.json").read_text())
    assert not any(
        req.startswith(("aws", "smithy")) for req in manifest["requirements"]
    )


def test_signatures_match_bedrock_sdk():
    # Captured at the SDK 0.13.1 transport boundary with dummy credentials.
    signer = wire._Signer("us-east-1", "test-id", "secret", "token")
    now = datetime(2026, 12, 16, 20, 58, 4, 230000, tzinfo=UTC)
    headers = dict(signer.headers("amazon.nova-2-sonic-v1:0", now))
    assert headers["authorization"].endswith(
        "Signature=c878c09bbfbd4d5ee6b5c12d83d60f3ea0ed49f4ba7d0911952068de1e8590e2"
    )
    chunk = signer.event(b"hello", now)
    assert (
        chunk[47:79].hex()
        == "e13988ec71b86c2b85f40bae1bbe97585eb85a085662af3413d5d36e26fde238"
    )
    assert chunk[-4:] == b"r*W&"
    assert list(wire._events(bytearray(chunk[79:-4]))) == [b"hello"]
    assert (
        signer.event(None, now)[47:79].hex()
        == "7238b6f0da2485ff056d206359137e5ec9fd799294fa940276a11d138e1f0acf"
    )


def test_fragmented_events_checksums_and_exceptions():
    chunk = wire._frame(wire._CHUNK, b'{"bytes":"aGk="}')
    buffer = bytearray(chunk[:17])
    assert not list(wire._events(buffer))
    buffer.extend(chunk[17:] + chunk)
    assert list(wire._events(buffer)) == [b"hi", b"hi"]
    for index in (0, -1):
        bad = bytearray(chunk)
        bad[index] ^= 1
        with pytest.raises(wire.NovaBedrockError):
            list(wire._events(bad))
    error = wire._header(b":message-type", b"exception") + wire._header(
        b":exception-type", b"validationException"
    )
    with pytest.raises(wire.NovaBedrockError, match="validationException"):
        list(wire._events(bytearray(wire._frame(error, b"{}"))))


@pytest.mark.parametrize("status", ["200", "403"])
async def test_duplex_flow_control_and_shutdown(monkeypatch, status):
    server = H2Connection(
        config=H2Configuration(client_side=False, header_encoding="utf-8")
    )
    server.initiate_connection()
    reader = asyncio.StreamReader()
    sent = bytearray()
    ended = False

    def write(data):
        nonlocal ended
        for event in server.receive_data(data):
            if isinstance(event, RequestReceived):
                assert "x-amz-security-token" not in dict(event.headers)
                server.send_headers(1, [(":status", status)])
                if status == "200":
                    server.send_data(1, wire._frame(wire._CHUNK, b'{"bytes":"aGk="}'))
            if isinstance(event, DataReceived):
                sent.extend(event.data)
                server.acknowledge_received_data(event.flow_controlled_length, 1)
            if isinstance(event, StreamEnded):
                ended = True
        if outgoing := server.data_to_send():
            reader.feed_data(outgoing)

    writer = SimpleNamespace(
        write=write,
        drain=AsyncMock(),
        close=reader.feed_eof,
        wait_closed=AsyncMock(),
        get_extra_info=lambda name: SimpleNamespace(
            selected_alpn_protocol=lambda: "h2"
        ),
    )
    monkeypatch.setattr(
        asyncio, "open_connection", AsyncMock(return_value=(reader, writer))
    )
    async with asyncio.timeout(3):
        async with wire.open_stream(
            "amazon.nova-2-5-sonic", "us-east-1", "id", "secret", None
        ) as stream:
            if status == "403":
                with pytest.raises(wire.NovaBedrockError, match="403"):
                    await anext(stream.receive())
            else:
                await stream.send(b"x" * 100000)
                assert await anext(stream.receive()) == b"hi"
                await stream.send(None)
                assert ended and len(sent) > 100000
    writer.wait_closed.assert_awaited_once()

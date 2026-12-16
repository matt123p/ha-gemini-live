"""Signed Amazon EventStream messages over a single full-duplex HTTP/2 stream."""

from __future__ import annotations

import asyncio
import base64
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime
from hashlib import sha256
import hmac
import json
import ssl
import struct
from urllib.parse import quote
from zlib import crc32

from h2.config import H2Configuration
from h2.connection import H2Connection
from h2.events import (
    ConnectionTerminated,
    DataReceived,
    RemoteSettingsChanged,
    ResponseReceived,
    StreamEnded,
    StreamReset,
    TrailersReceived,
    WindowUpdated,
)

from .const import NOVA_REGIONS

_STREAM = 1
_MAX_FRAME = 16 * 1024 * 1024
_PAYLOAD_HASH = "STREAMING-AWS4-HMAC-SHA256-EVENTS"


class NovaBedrockError(Exception):
    """An Amazon Nova transport or protocol error."""


def _frame(headers: bytes, payload: bytes) -> bytes:
    prelude = struct.pack(">II", 16 + len(headers) + len(payload), len(headers))
    body = prelude + struct.pack(">I", crc32(prelude)) + headers + payload
    return body + struct.pack(">I", crc32(body))


def _header(name: bytes, value: bytes) -> bytes:
    return bytes([len(name)]) + name + struct.pack(">BH", 7, len(value)) + value


_CHUNK = (
    _header(b":message-type", b"event")
    + _header(b":event-type", b"chunk")
    + _header(b":content-type", b"application/json")
)


class _Signer:
    """Seed the SigV4 chain from the HTTP request and sign each outgoing event."""

    def __init__(self, region: str, access_key: str, secret: str, token: str | None):
        if region not in NOVA_REGIONS:
            raise NovaBedrockError("Unsupported Nova region")
        self.host = f"bedrock-runtime.{region}.amazonaws.com"
        self._region = region
        self._access_key = access_key
        self._token = token
        self._secret = ("AWS4" + secret).encode()
        self._date = ""
        self._signature = b""

    def _sign(self, now: datetime, algorithm: str, digest: str) -> None:
        timestamp = now.strftime("%Y%m%dT%H%M%SZ")
        if self._date != timestamp[:8]:
            self._date = timestamp[:8]
            self._scope = f"{self._date}/{self._region}/bedrock/aws4_request"
            self._key = self._secret
            for part in self._scope.split("/"):
                self._key = hmac.digest(self._key, part.encode(), "sha256")
        data = f"AWS4-HMAC-SHA256{algorithm}\n{timestamp}\n{self._scope}\n{digest}"
        self._signature = hmac.digest(self._key, data.encode(), "sha256")

    def headers(self, model: str, now: datetime) -> list[tuple[str, str]]:
        path = f"/model/{quote(model, safe='')}/invoke-with-bidirectional-stream"
        fields = {
            "content-type": "application/vnd.amazon.eventstream",
            "host": self.host,
            "x-amz-content-sha256": _PAYLOAD_HASH,
            "x-amz-date": now.strftime("%Y%m%dT%H%M%SZ"),
        }
        if self._token:
            fields["x-amz-security-token"] = self._token
        names = ";".join(sorted(fields))
        lines = "".join(f"{name}:{fields[name]}\n" for name in sorted(fields))
        # SigV4 escapes the already URL-encoded path again (e.g. a model's :0).
        canonical = f"POST\n{quote(path)}\n\n{lines}\n{names}\n{_PAYLOAD_HASH}"
        self._sign(now, "", sha256(canonical.encode()).hexdigest())
        fields["authorization"] = (
            f"AWS4-HMAC-SHA256 Credential={self._access_key}/{self._scope}, "
            f"SignedHeaders={names}, Signature={self._signature.hex()}"
        )
        return [
            (":method", "POST"),
            (":scheme", "https"),
            (":authority", fields.pop("host")),
            (":path", path),
            *fields.items(),
        ]

    def event(self, data: bytes | None, now: datetime) -> bytes:
        # A signed empty envelope terminates the request, without an inner chunk.
        payload = b""
        if data is not None:
            payload = _frame(_CHUNK, b'{"bytes":"' + base64.b64encode(data) + b'"}')
        date = b"\x05:date\x08" + struct.pack(">q", int(now.timestamp() * 1000))
        self._sign(
            now,
            "-PAYLOAD",
            f"{self._signature.hex()}\n{sha256(date).hexdigest()}\n{sha256(payload).hexdigest()}",
        )
        return _frame(
            date + b"\x10:chunk-signature\x06\x00\x20" + self._signature, payload
        )


def _decode(headers: bytes, body: bytes) -> bytes:
    """Decode Bedrock's string event headers and JSON blob, excluding diagnostics."""
    fields = {}
    pos = 0
    try:
        while pos < len(headers):
            size = headers[pos]
            pos += 1
            name = headers[pos : pos + size]
            pos += size
            kind, length = struct.unpack_from(">BH", headers, pos)
            pos += 3
            if kind != 7 or pos + length > len(headers):
                raise ValueError
            fields[name] = headers[pos : pos + length].decode()
            pos += length
        if fields.get(b":message-type") != "event":
            error = fields.get(b":exception-type") or fields.get(b":error-code")
            raise NovaBedrockError(f"Bedrock stream error: {error or 'unknown'}")
        if fields[b":event-type"] != "chunk":
            raise NovaBedrockError("Unexpected Bedrock event type")
        return base64.b64decode(json.loads(body)["bytes"], validate=True)
    except (KeyError, TypeError, ValueError, struct.error) as exc:
        raise NovaBedrockError("Invalid Bedrock event") from exc


def _events(buffer: bytearray) -> Iterator[bytes]:
    """HTTP/2 DATA boundaries need not coincide with EventStream messages."""
    while len(buffer) >= 12:
        total, size, check = struct.unpack_from(">III", buffer)
        if check != crc32(buffer[:8]) or not 16 + size <= total <= _MAX_FRAME:
            raise NovaBedrockError("Invalid Bedrock event prelude")
        if len(buffer) < total:
            return
        if crc32(buffer[: total - 4]) != struct.unpack_from(">I", buffer, total - 4)[0]:
            raise NovaBedrockError("Invalid Bedrock event checksum")
        data = _decode(
            bytes(buffer[12 : 12 + size]), bytes(buffer[12 + size : total - 4])
        )
        del buffer[:total]
        yield data


def _ssl_context() -> ssl.SSLContext:
    context = ssl.create_default_context()
    context.set_alpn_protocols(["h2"])
    return context


class NovaStream:
    """Keep reading flow-control updates even while Assist is only sending audio."""

    def __init__(self, writer: asyncio.StreamWriter, signer: _Signer):
        self._writer = writer
        self._signer = signer
        self._http = H2Connection(config=H2Configuration(header_encoding="utf-8"))
        self._window = asyncio.Event()
        self._messages: asyncio.Queue[bytes | Exception] = asyncio.Queue()
        self._queued = 0
        self._error: Exception | None = None

    def _flush(self) -> None:
        if data := self._http.data_to_send():
            self._writer.write(data)

    async def _read(self, reader: asyncio.StreamReader) -> None:
        buffer = bytearray()
        try:
            while data := await reader.read(65536):
                for event in self._http.receive_data(data):
                    if isinstance(event, (ResponseReceived, TrailersReceived)):
                        headers = dict(event.headers)
                        status = headers.get(":status", "200")
                        error = headers.get("x-amzn-errortype")
                        if status != "200" or error:
                            raise NovaBedrockError(
                                f"Bedrock HTTP {status}: {error or 'request failed'}"
                            )
                    elif isinstance(event, DataReceived):
                        self._http.acknowledge_received_data(
                            event.flow_controlled_length, _STREAM
                        )
                        buffer.extend(event.data)
                        for message in _events(buffer):
                            self._queued += len(message)
                            if (
                                self._queued > _MAX_FRAME
                                or self._messages.qsize() >= 4096
                            ):
                                raise NovaBedrockError("Nova response buffer full")
                            self._messages.put_nowait(message)
                    elif isinstance(event, (WindowUpdated, RemoteSettingsChanged)):
                        self._window.set()
                    elif isinstance(
                        event, (StreamEnded, StreamReset, ConnectionTerminated)
                    ):
                        raise NovaBedrockError("Bedrock closed the stream")
                self._flush()
            raise NovaBedrockError("Bedrock disconnected")
        except Exception as exc:
            self._error = exc
            self._messages.put_nowait(exc)
            self._window.set()

    async def receive(self) -> AsyncIterator[bytes]:
        while True:
            item = await self._messages.get()
            if isinstance(item, Exception):
                raise item
            self._queued -= len(item)
            yield item

    async def send(self, data: bytes | None) -> None:
        # NovaBedrockSession serializes writes. Never resume a partially sent
        # signature chain after cancellation.
        remaining = memoryview(self._signer.event(data, datetime.now(UTC)))
        try:
            while remaining:
                if self._error:
                    raise self._error
                size = min(
                    self._http.local_flow_control_window(_STREAM),
                    self._http.max_outbound_frame_size,
                )
                if size <= 0:
                    self._window.clear()
                    async with asyncio.timeout(15):
                        await self._window.wait()
                    continue
                self._http.send_data(
                    _STREAM,
                    bytes(remaining[:size]),
                    end_stream=data is None and size >= len(remaining),
                )
                remaining = remaining[size:]
                self._flush()
                await self._writer.drain()
        except BaseException:
            self._writer.close()
            raise


@asynccontextmanager
async def open_stream(
    model: str, region: str, access_key: str, secret: str, token: str | None
) -> AsyncIterator[NovaStream]:
    """Open one verified TLS connection per Nova session."""
    signer = _Signer(region, access_key, secret, token)
    async with asyncio.timeout(15):
        context = await asyncio.to_thread(_ssl_context)
        reader, writer = await asyncio.open_connection(signer.host, 443, ssl=context)
    try:
        if writer.get_extra_info("ssl_object").selected_alpn_protocol() != "h2":
            raise NovaBedrockError("Bedrock requires HTTP/2")
        stream = NovaStream(writer, signer)
        stream._http.initiate_connection()
        stream._http.send_headers(_STREAM, signer.headers(model, datetime.now(UTC)))
        stream._flush()
        task = asyncio.create_task(stream._read(reader))
        try:
            yield stream
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    finally:
        writer.close()
        with suppress(OSError, TimeoutError):
            async with asyncio.timeout(2):
                await writer.wait_closed()

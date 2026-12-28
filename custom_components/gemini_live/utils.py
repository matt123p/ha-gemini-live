"""Utility functions for audio processing."""

import logging
import math
import struct
from functools import lru_cache

try:
    import numpy as np
except ImportError:  # pragma: no cover - numpy is supplied by Home Assistant
    np = None


def set_detailed_logging(enabled: bool) -> None:
    """Set package logging verbosity for live model providers."""
    level = logging.DEBUG if enabled else logging.ERROR
    logging.getLogger("custom_components.gemini_live").setLevel(level)


def pcm_to_wav(pcm_data: bytes, sample_rate: int = 16000) -> bytes:
    """Wrap raw 16-bit signed PCM mono audio in a WAV container."""
    num_channels = 1
    sample_width = 2  # 16-bit

    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + len(pcm_data),
        b"WAVE",
        b"fmt ",
        16,
        1,  # PCM format code
        num_channels,
        sample_rate,
        sample_rate * num_channels * sample_width,
        num_channels * sample_width,
        sample_width * 8,
        b"data",
        len(pcm_data),
    )
    return header + pcm_data


def streaming_wav_header(sample_rate: int = 16000) -> bytes:
    """Return a WAV header whose data length is terminated by end-of-stream."""
    num_channels = 1
    sample_width = 2
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        0xFFFFFFFF,
        b"WAVE",
        b"fmt ",
        16,
        1,
        num_channels,
        sample_rate,
        sample_rate * num_channels * sample_width,
        num_channels * sample_width,
        sample_width * 8,
        b"data",
        0xFFFFFFFF,
    )


def resample_24k_to_16k(data: bytes) -> bytes:
    """Convert a complete 24 kHz model reply."""
    stream = PCMStreamResampler()
    return stream.process(data) + stream.flush()


def _i0(x: float) -> float:
    """Modified Bessel I0 for the Kaiser window (0 <= x <= 8)."""
    total = term = 1.0
    for k in range(1, 24):
        term *= (x / (2 * k)) ** 2
        total += term
        if term < total * 1e-16:
            break
    return total


# Bound filter storage for unusual rates relatively prime to the output rate.
# The clock stays exact even when the fractional delay uses the preceding phase.
_MAX_PHASES = 512


@lru_cache(maxsize=8)
def _filters(up: int, down: int):
    """Build a Kaiser-windowed sinc bank with unity gain in each phase."""
    # At 24 -> 16 kHz this splits the 97-tap prototype into 49 and 48
    # coefficients, padding the shorter phase with one zero.
    scale = max(1, down / up)
    radius = 16 * scale
    half = math.ceil(radius)
    phases = min(up, _MAX_PHASES)
    if np is not None:
        offsets = np.arange(-half, half + 1)
        distance = offsets - np.arange(phases)[:, None] / phases
        window = np.i0(8 * np.sqrt(np.maximum(0, 1 - (distance / radius) ** 2)))
        taps = np.sinc(0.95 * distance / scale) * window
        taps[np.abs(distance) > radius] = 0
        return taps / taps.sum(axis=1, keepdims=True)

    bank = []
    for phase in range(phases):
        row = []
        for offset in range(-half, half + 1):
            distance = offset - phase / phases
            if abs(distance) > radius:
                row.append(0.0)
                continue
            angle = math.pi * 0.95 * distance / scale
            sinc = math.sin(angle) / angle if angle else 1.0
            row.append(sinc * _i0(8 * math.sqrt(1 - (distance / radius) ** 2)))
        gain = sum(row)
        bank.append(tuple(tap / gain for tap in row))
    return bank


class PCMStreamResampler:
    """Stream signed mono PCM16LE at a fixed playback rate."""

    def __init__(self, output_rate: int = 16000) -> None:
        self.output_rate = output_rate
        self.reset()

    def reset(self) -> None:
        """Discard history on interruption."""
        self._rate = None
        self._buffer = b""
        self._position = 0

    def process(self, data: bytes, sample_rate: int | None = None) -> bytes:
        """Keep the last advertised rate until a new rate or end of reply."""
        rate = sample_rate or self._rate or 24000
        tail = self.flush() if self._rate and rate != self._rate else b""
        if self._rate is None:
            self._rate = rate
            divisor = math.gcd(rate, self.output_rate)
            self._up = self.output_rate // divisor
            self._down = rate // divisor
            self._half = math.ceil(16 * max(1, rate / self.output_rate))
            self._buffer = bytes(2 * self._half) if rate != self.output_rate else b""
        if rate == self.output_rate:
            return tail + data
        self._buffer += data
        return tail + self._render()

    def flush(self) -> bytes:
        """Zero-pad the final half window and start fresh for the next turn."""
        tail = b""
        if self._rate and self._rate != self.output_rate:
            self._buffer = self._buffer[: len(self._buffer) // 2 * 2] + bytes(
                2 * self._half
            )
            tail = self._render()
        self.reset()
        return tail

    def _render(self) -> bytes:
        # Position is in units of 1/up input samples relative to the first
        # window centre. Integer steps prevent drift across arbitrary chunks.
        size = len(self._buffer) // 2
        width = 2 * self._half + 1
        available = (size - width + 1) * self._up - self._position
        if available <= 0:
            return b""
        count = (available + self._down - 1) // self._down
        bank = _filters(self._up, self._down)
        if np is None:
            samples = struct.unpack_from(f"<{size}h", self._buffer)
            output = []
            for i in range(count):
                start, phase = divmod(self._position + i * self._down, self._up)
                taps = bank[phase * len(bank) // self._up]
                value = math.sumprod(samples[start : start + width], taps)
                output.append(max(-32768, min(32767, round(value))))
            result = struct.pack(f"<{count}h", *output)
        else:
            samples = np.frombuffer(self._buffer, dtype="<i2", count=size).astype(float)
            windows = np.lib.stride_tricks.sliding_window_view(samples, width)
            output = np.empty(count)
            # Each phase repeats every 'up' outputs, advancing 'down' inputs.
            if self._up <= 8:
                for i in range(min(count, self._up)):
                    start, phase = divmod(self._position + i * self._down, self._up)
                    output[i :: self._up] = windows[start :: self._down] @ bank[phase]
            else:
                # Batch many phases (e.g. 160 for 44.1 -> 16 kHz) while
                # bounding temporary arrays for long, non-streaming replies.
                for i in range(0, count, 1024):
                    indices = np.arange(i, min(i + 1024, count))
                    starts, phases = np.divmod(
                        self._position + indices * self._down, self._up
                    )
                    taps = bank[phases * len(bank) // self._up]
                    output[i : i + 1024] = np.einsum("ij,ij->i", windows[starts], taps)
            result = np.clip(np.rint(output), -32768, 32767).astype("<i2").tobytes()
        consumed, self._position = divmod(self._position + count * self._down, self._up)
        self._buffer = self._buffer[2 * consumed :]
        return result


PCM24kTo16kStreamResampler = PCMStreamResampler


def resample_16k_to_24k(data: bytes) -> bytes:
    """Resample raw 16-bit signed PCM mono audio from 16kHz to 24kHz."""
    num_samples = len(data) // 2
    if num_samples == 0:
        return b""
    samples = struct.unpack(f"<{num_samples}h", data[: num_samples * 2])
    output: list[int] = []
    for index in range(0, num_samples - 1, 2):
        first = samples[index]
        second = samples[index + 1]
        output.extend((first, (first + second) // 2, second))
    if num_samples % 2:
        output.append(samples[-1])
    return struct.pack(f"<{len(output)}h", *output)

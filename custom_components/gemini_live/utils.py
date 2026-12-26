"""Utility functions for audio processing."""

import logging
import struct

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
    """Resample raw 16-bit signed PCM mono audio from 24kHz to 16kHz."""
    if np is not None:
        decimator = _AntiAliasDecimator()
        return decimator.process(data) + decimator.flush()
    return _resample_24k_to_16k_pure(data)


# 24 kHz -> 16 kHz is upsampling by 2 then downsampling by 3. Without a low-pass
# filter first, speech energy between 8 and 12 kHz (sibilants: "s", "sh", "t")
# folds back below 8 kHz and is heard as hiss or fuzz. A Kaiser-windowed sinc
# low-pass at 7.6 kHz removes it; the 1 ms group delay is compensated so the
# output stays aligned with the input.
_AA_TAPS_COUNT = 97
_AA_DELAY = (_AA_TAPS_COUNT - 1) // 2
_AA_TAPS = None


def _aa_taps():
    global _AA_TAPS
    if _AA_TAPS is None:
        cutoff = 7600 / 48000
        n = np.arange(_AA_TAPS_COUNT) - _AA_DELAY
        taps = 2 * cutoff * np.sinc(2 * cutoff * n) * np.kaiser(_AA_TAPS_COUNT, 8.0)
        # Zero-stuffing halves the level, so the filter has a DC gain of 2.
        _AA_TAPS = (taps / taps.sum() * 2).astype(np.float64)
    return _AA_TAPS


class _AntiAliasDecimator:
    """Streaming 24 kHz -> 16 kHz conversion with an anti-aliasing filter."""

    def __init__(self) -> None:
        self._history = np.zeros(_AA_TAPS_COUNT - 1)
        self._filtered = 0  # filter outputs produced so far
        self._upsampled = 0  # upsampled input samples consumed so far
        self._odd_byte = b""

    def _run(self, upsampled, limit: int | None = None) -> bytes:
        extended = np.concatenate((self._history, upsampled))
        filtered = np.convolve(extended, _aa_taps(), mode="valid")
        self._history = extended[-(_AA_TAPS_COUNT - 1) :]
        index = self._filtered + np.arange(len(filtered)) - _AA_DELAY
        self._filtered += len(filtered)
        keep = (index >= 0) & (index % 3 == 0)
        if limit is not None:
            keep &= index < limit
        out = np.clip(np.rint(filtered[keep]), -32768, 32767)
        return out.astype("<i2").tobytes()

    def process(self, data: bytes) -> bytes:
        data = self._odd_byte + data
        usable = len(data) - (len(data) % 2)
        self._odd_byte = data[usable:]
        if not usable:
            return b""
        samples = np.frombuffer(data[:usable], dtype="<i2").astype(np.float64)
        upsampled = np.zeros(len(samples) * 2)
        upsampled[0::2] = samples
        self._upsampled += len(upsampled)
        return self._run(upsampled)

    def flush(self) -> bytes:
        self._odd_byte = b""
        if not self._upsampled:
            return b""
        return self._run(np.zeros(_AA_DELAY), limit=self._upsampled)


class PCM24kTo16kStreamResampler:
    """Preserve 24-to-16 kHz conversion state across streaming chunks."""

    def __init__(self) -> None:
        self._pending = b""
        self._decimator = _AntiAliasDecimator() if np is not None else None

    def process(self, data: bytes) -> bytes:
        """Convert the next chunk, keeping filter state between chunks."""
        if self._decimator is not None:
            return self._decimator.process(data)
        data = self._pending + data
        complete_bytes = len(data) // 6 * 6
        self._pending = data[complete_bytes:]
        if complete_bytes == 0:
            return b""
        return resample_24k_to_16k(data[:complete_bytes])

    def flush(self) -> bytes:
        """Convert what is left at the end of the response."""
        if self._decimator is not None:
            out = self._decimator.flush()
            self._decimator = _AntiAliasDecimator()
            return out
        pending = self._pending
        self._pending = b""
        return resample_24k_to_16k(pending)

    def reset(self) -> None:
        """Discard conversion state belonging to an interrupted response."""
        self._pending = b""
        if self._decimator is not None:
            self._decimator = _AntiAliasDecimator()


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


def _resample_24k_to_16k_numpy(data: bytes) -> bytes:
    """Resample using NumPy while matching the pure-Python implementation."""
    num_samples = len(data) // 2
    if num_samples == 0:
        return b""

    samples = np.frombuffer(data[: num_samples * 2], dtype="<i2")
    triplets = num_samples // 3
    if triplets == 0:
        return data[:2]

    triples = samples[: triplets * 3].reshape(triplets, 3)
    output = np.empty(triplets * 2, dtype="<i2")
    output[0::2] = triples[:, 0]
    output[1::2] = (
        (triples[:, 1].astype(np.int32) + triples[:, 2]) // 2
    ).astype(np.int16)
    if num_samples > triplets * 3:
        output = np.concatenate(
            (output, samples[triplets * 3 : triplets * 3 + 1])
        )
    return output.tobytes()


def _resample_24k_to_16k_pure(data: bytes) -> bytes:
    """Resample using the dependency-free linear interpolation fallback."""
    num_samples = len(data) // 2
    if num_samples == 0:
        return b""

    samples = struct.unpack(f"<{num_samples}h", data[: num_samples * 2])
    output = []
    i = 0
    while i < num_samples - 2:
        output.append(samples[i])
        output.append((samples[i+1] + samples[i+2]) // 2)
        i += 3
    if i < num_samples:
        output.append(samples[i])

    return struct.pack(f"<{len(output)}h", *output)

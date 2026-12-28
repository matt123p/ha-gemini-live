"""Response PCM sample rate, streaming and anti-aliasing tests."""

import math
import struct

import pytest

from gemini_live import utils
from gemini_live.utils import PCMStreamResampler, resample_24k_to_16k


def _tone(rate, frequency, count):
    return struct.pack(
        f"<{count}h",
        *(
            round(16000 * math.sin(2 * math.pi * frequency * i / rate))
            for i in range(count)
        ),
    )


def _convert(data, rate, target=16000):
    stream = PCMStreamResampler(target)
    return stream.process(data, rate) + stream.flush()


@pytest.mark.parametrize("rate", [8000, 16000, 22050, 24000, 44100, 44101, 48000])
@pytest.mark.parametrize("target", [16000, 24000])
def test_streaming(rate, target):
    count = rate // 8 + 1
    data = _tone(rate, 1000, count)
    expected = _convert(data, rate, target)
    assert len(expected) == 2 * math.ceil(count * target / rate)
    if rate == target:
        assert expected == data
    samples = struct.unpack(f"<{len(expected) // 2}h", expected)
    reference = _tone(target, 1000, len(samples))
    ideal = struct.unpack(f"<{len(samples)}h", reference)
    assert max(abs(a - b) for a, b in zip(samples[80:-80], ideal[80:-80])) < 30

    stream = PCMStreamResampler(target)
    chunks = [stream.process(data[:1], rate)]
    chunks.extend(stream.process(data[i : i + 317]) for i in range(1, len(data), 317))
    assert b"".join(chunks) + stream.flush() == expected
    assert stream.flush() == b""


@pytest.mark.parametrize("rate", [24000, 44100, 48000])
@pytest.mark.parametrize(("frequency", "max_ratio"), [(8500, 0.02), (10000, 0.001)])
def test_alias_rejection(rate, frequency, max_ratio):
    converted = _convert(_tone(rate, frequency, rate // 10), rate)
    # Exclude boundary transients when measuring steady-state rejection.
    samples = struct.unpack("<1600h", converted)[40:-40]
    assert max(map(abs, samples)) < 16000 * max_ratio


def test_changed_rate_and_reset():
    stream = PCMStreamResampler()
    a = _tone(48000, 1000, 515)
    b = _tone(44100, 3000, 601)
    actual = stream.process(a, 48000) + stream.process(b, 44100) + stream.flush()
    assert actual == _convert(a, 48000) + _convert(b, 44100)
    stream.process(a[:51], 48000)
    stream.reset()
    assert stream.process(b) + stream.flush() == resample_24k_to_16k(b)


def test_against_direct_fir():
    np = pytest.importorskip("numpy")
    pcm = _tone(24000, 6300, 2402)
    upsampled = np.zeros(len(pcm))
    upsampled[::2] = np.frombuffer(pcm, dtype="<i2")
    taps = np.sinc(2 * 7600 / 48000 * np.arange(-48, 49)) * np.kaiser(97, 8)
    direct = np.convolve(upsampled, 2 * taps / taps.sum(), mode="same")[::3]
    actual = np.frombuffer(resample_24k_to_16k(pcm), dtype="<i2")
    np.testing.assert_allclose(actual, np.rint(direct), atol=1)


def test_without_numpy(monkeypatch):
    pcm = _tone(44100, 3500, 4410)
    expected = _convert(pcm, 44100)
    monkeypatch.setattr(utils, "np", None)
    utils._filters.cache_clear()
    try:
        assert _convert(pcm, 44100) == expected
    finally:
        utils._filters.cache_clear()

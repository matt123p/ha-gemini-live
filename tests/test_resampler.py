"""Tests for the 24 kHz -> 16 kHz response audio conversion."""

import numpy as np

from custom_components.gemini_live.utils import (
    PCM24kTo16kStreamResampler,
    resample_24k_to_16k,
)

RATE = 24000


def _tone(freq: float, seconds: float = 1.0, amplitude: float = 0.5) -> bytes:
    t = np.arange(int(RATE * seconds)) / RATE
    return (amplitude * 32767 * np.sin(2 * np.pi * freq * t)).astype("<i2").tobytes()


def _rms(pcm: bytes) -> float:
    samples = np.frombuffer(pcm, dtype="<i2").astype(float)
    return float(np.sqrt((samples**2).mean()))


def test_speech_band_passes_unchanged() -> None:
    """A 1 kHz tone keeps its level."""
    tone = _tone(1000)
    assert abs(_rms(resample_24k_to_16k(tone)) / _rms(tone) - 1) < 0.02


def test_frequencies_above_8khz_do_not_alias() -> None:
    """A 10 kHz tone would fold back to 6 kHz (heard as hiss on "s" sounds)."""
    tone = _tone(10000)
    assert _rms(resample_24k_to_16k(tone)) < _rms(tone) * 0.01


def test_output_length_is_two_thirds() -> None:
    pcm = _tone(440, seconds=0.5)
    assert len(resample_24k_to_16k(pcm)) // 2 == len(pcm) // 2 * 2 // 3


def test_streaming_matches_one_shot_across_odd_chunks() -> None:
    pcm = _tone(3000) + _tone(9000)
    resampler = PCM24kTo16kStreamResampler()
    streamed = b"".join(
        [
            resampler.process(pcm[:5]),
            resampler.process(pcm[5:1001]),
            resampler.process(pcm[1001:]),
            resampler.flush(),
        ]
    )
    assert streamed == resample_24k_to_16k(pcm)


def test_reset_starts_a_fresh_response() -> None:
    first, second = _tone(500), _tone(700)
    resampler = PCM24kTo16kStreamResampler()
    resampler.process(first[:3001])
    resampler.reset()
    assert resampler.process(second) + resampler.flush() == resample_24k_to_16k(second)

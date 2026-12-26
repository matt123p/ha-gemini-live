"""Measure the first voice command and filter only the start of follow-ups."""

from collections import deque
from dataclasses import dataclass
import math
import struct

FRAME_BYTES = 640  # 20 ms of mono 16-bit PCM at 16 kHz
PRE_ROLL_FRAMES = 15  # 300 ms before the first qualifying frame
ONSET_FRAMES = 3
SPEECH_FRACTIONS = {"high": 0.10, "normal": 0.20, "low": 0.35}


def _level(frame: bytes) -> float:
    """Return RMS as a percentage of full scale."""
    samples = struct.unpack("<320h", frame)
    return math.sqrt(sum(x * x for x in samples) / len(samples)) * 100 / 32768


@dataclass(frozen=True, slots=True)
class SpeechProfile:
    """Only scalar levels survive the first command."""

    device_id: str | None
    speech: float
    noise: float

    def threshold(self, sensitivity: str) -> float | None:
        """Fail open for weak speech or an ambiguous noise floor."""
        if self.speech < max(0.3, 3 * self.noise):
            return None
        return max(self.speech * SPEECH_FRACTIONS[sensitivity], 2 * self.noise, 0.1)


class SpeechCalibration:
    """Sample up to ten seconds without holding back the original command."""

    def __init__(self) -> None:
        self._partial = bytearray()
        self._levels: list[float] = []

    def add(self, pcm: bytes) -> None:
        remaining = (500 - len(self._levels)) * FRAME_BYTES - len(self._partial)
        if remaining <= 0:
            return
        self._partial.extend(pcm[:remaining])
        while len(self._partial) >= FRAME_BYTES:
            self._levels.append(_level(self._partial[:FRAME_BYTES]))
            del self._partial[:FRAME_BYTES]

    def profile(self, device_id: str | None) -> SpeechProfile:
        """Estimate the floor from the quietest fifth and speech from active frames."""
        levels = sorted(self._levels)
        if len(levels) < 10:
            return SpeechProfile(device_id, 0, 0)
        noise = levels[len(levels) // 5]
        active = [level for level in levels if level >= max(0.1, 2 * noise)]
        speech = active[len(active) * 3 // 4] if len(active) >= ONSET_FRAMES else 0
        return SpeechProfile(device_id, speech, noise)


class SpeechGate:
    """Retain pre-roll until 60 ms of consecutive speech, then pass everything."""

    def __init__(self, threshold: float) -> None:
        self.threshold = threshold
        self._partial = bytearray()
        self._frames: deque[bytes] = deque(maxlen=PRE_ROLL_FRAMES + ONSET_FRAMES)
        self._consecutive = 0
        self.open = False

    def feed(self, pcm: bytes) -> bytes:
        if self.open:
            return pcm
        self._partial.extend(pcm)
        offset = 0
        while len(self._partial) - offset >= FRAME_BYTES:
            frame = bytes(self._partial[offset : offset + FRAME_BYTES])
            offset += FRAME_BYTES
            self._frames.append(frame)
            if _level(frame) < self.threshold:
                self._consecutive = 0
                continue
            self._consecutive += 1
            if self._consecutive == ONSET_FRAMES:
                self.open = True
                buffered = b"".join(self._frames) + self._partial[offset:]
                self._frames.clear()
                self._partial.clear()
                return buffered
        del self._partial[:offset]
        return b""

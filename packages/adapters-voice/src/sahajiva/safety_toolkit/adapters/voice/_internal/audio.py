# SPDX-License-Identifier: Apache-2.0

"""PCM16 mono audio: WAV in and out, and resampling. Standard library only."""

from __future__ import annotations

import io
import math
import operator
import sys
import wave
from array import array
from collections.abc import Sequence

from sahajiva.safety_toolkit.core.errors import AdapterError

# Zero crossings of the resampling filter on each side; enough for speech.
_ZERO_CROSSINGS = 8


def read_wav(data: bytes) -> tuple[bytes, int]:
    """The samples of a PCM WAV file as 16-bit mono, and their rate.

    Raises:
        AdapterError: ``data`` is not a WAV file of 8, 16, 24 or 32-bit integers.
    """
    try:
        with wave.open(io.BytesIO(data), "rb") as file:
            width, channels, rate = file.getsampwidth(), file.getnchannels(), file.getframerate()
            frames = file.readframes(file.getnframes())
    except (wave.Error, EOFError) as exc:
        raise AdapterError(f"Could not read a WAV file: {type(exc).__name__}") from None
    if width not in (1, 2, 3, 4):
        raise AdapterError(f"Could not read a WAV file of {width * 8}-bit samples.")
    return mix_to_mono(_to_16_bit(frames, width), channels), rate


def write_wav(pcm16: bytes, rate: int) -> bytes:
    """16-bit mono samples as a WAV file."""
    out = io.BytesIO()
    with wave.open(out, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes(pcm16)
    return out.getvalue()


def mix_to_mono(pcm16: bytes, channels: int) -> bytes:
    """Interleaved 16-bit samples of ``channels`` channels, averaged into one."""
    if channels == 1:
        return pcm16
    samples = _samples(pcm16)
    mixed = (sum(samples[i : i + channels]) // channels for i in range(0, len(samples), channels))
    return _pcm(array("h", mixed))


def resample(pcm16: bytes, from_rate: int, to_rate: int) -> bytes:
    """16-bit mono samples at ``to_rate``, through a Hann-windowed sinc filter."""
    if from_rate == to_rate or not pcm16:
        return pcm16
    common = math.gcd(from_rate, to_rate)
    up, down = to_rate // common, from_rate // common
    # Cutting off below the lower rate's limit keeps high tones from folding back.
    cutoff = min(1.0, up / down)
    half = math.ceil(_ZERO_CROSSINGS / cutoff)
    phases = [_taps(phase / up, cutoff, half) for phase in range(up)]
    source = _samples(pcm16)
    padded = [0] * half + source.tolist() + [0] * (half + 1)
    out = array("h")
    for position in range(0, len(source) * up, down):
        index, phase = divmod(position, up)
        window = padded[index + 1 : index + 2 * half + 1]
        value = round(sum(map(operator.mul, window, phases[phase])))
        out.append(max(-32768, min(32767, value)))
    return _pcm(out)


def _taps(offset: float, cutoff: float, half: int) -> Sequence[float]:
    """The weights of the samples around a point ``offset`` past a sample."""
    taps: list[float] = []
    for step in range(1 - half, half + 1):
        x = step - offset
        angle = math.pi * cutoff * x
        sinc = math.sin(angle) / angle if angle else 1.0
        taps.append(sinc * (0.5 + 0.5 * math.cos(math.pi * x / half)))
    total = sum(taps)
    return [t / total for t in taps]


def _to_16_bit(frames: bytes, width: int) -> bytes:
    if width == 2:
        return frames
    if width == 1:  # unsigned in WAV
        return _pcm(array("h", ((byte - 128) << 8 for byte in frames)))
    # Little-endian integers: the two highest bytes are the 16-bit sample.
    return b"".join(frames[i + width - 2 : i + width] for i in range(0, len(frames), width))


def _samples(pcm16: bytes) -> array[int]:
    samples = array("h", pcm16)
    if sys.byteorder == "big":
        samples.byteswap()
    return samples


def _pcm(samples: array[int]) -> bytes:
    if sys.byteorder == "big":
        samples.byteswap()
    return samples.tobytes()

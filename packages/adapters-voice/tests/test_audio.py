# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import io
import math
import struct
import wave

import pytest

from sahajiva.safety_toolkit.adapters.voice._internal.audio import read_wav, resample, write_wav
from sahajiva.safety_toolkit.core.errors import AdapterError


def _wav(frames: bytes, *, rate: int = 8000, channels: int = 1, width: int = 2) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as file:
        file.setnchannels(channels)
        file.setsampwidth(width)
        file.setframerate(rate)
        file.writeframes(frames)
    return out.getvalue()


def _pcm(*samples: int) -> bytes:
    return struct.pack(f"<{len(samples)}h", *samples)


def _samples(pcm: bytes) -> list[int]:
    return list(struct.unpack(f"<{len(pcm) // 2}h", pcm))


def _tone(hz: float, rate: int, seconds: float = 0.1) -> bytes:
    count = int(rate * seconds)
    return _pcm(*(round(10000 * math.sin(2 * math.pi * hz * n / rate)) for n in range(count)))


def test_wav_round_trips() -> None:
    pcm = _pcm(0, 1000, -1000, 32767, -32768)

    assert read_wav(write_wav(pcm, 22050)) == (pcm, 22050)


def test_stereo_is_mixed_down() -> None:
    stereo = _wav(_pcm(100, 300, -100, -300), channels=2)

    assert read_wav(stereo)[0] == _pcm(200, -200)


@pytest.mark.parametrize(
    ("width", "frames"),
    [
        (1, bytes([128, 192, 64])),
        (3, b"\x00\x00\x00" + b"\x00\x00\x40" + b"\x00\x00\xc0"),
        (4, struct.pack("<3i", 0, 0x40000000, -0x40000000)),
    ],
)
def test_other_sample_widths_become_16_bit(width: int, frames: bytes) -> None:
    assert _samples(read_wav(_wav(frames, width=width))[0]) == [0, 16384, -16384]


def test_bytes_that_are_not_a_wav_file_are_refused_without_quoting_them() -> None:
    with pytest.raises(AdapterError) as caught:
        read_wav(b"not audio")

    assert "not audio" not in str(caught.value)


def test_the_same_rate_changes_nothing() -> None:
    pcm = _pcm(1, 2, 3)

    assert resample(pcm, 16000, 16000) == pcm


@pytest.mark.parametrize(
    ("from_rate", "to_rate"), [(8000, 24000), (48000, 24000), (44100, 24000), (24000, 16000)]
)
def test_a_tone_keeps_its_length_and_shape(from_rate: int, to_rate: int) -> None:
    got = _samples(resample(_tone(440, from_rate), from_rate, to_rate))
    want = _samples(_tone(440, to_rate))

    assert len(got) == len(want)
    # The ends lack neighbours to filter with.
    assert max(abs(a - b) for a, b in zip(got[50:-50], want[50:-50], strict=True)) < 300


def test_a_tone_above_the_new_range_is_filtered_out_not_folded_back() -> None:
    got = _samples(resample(_tone(11000, 48000), 48000, 16000))

    assert max(map(abs, got[50:-50])) < 500


def test_loud_samples_are_clipped_not_wrapped() -> None:
    square = _pcm(*([32767] * 40 + [-32768] * 40))

    got = _samples(resample(square, 8000, 24000))

    assert got[60] > 30000 and got[180] < -30000


def test_nothing_resamples_to_nothing() -> None:
    assert resample(b"", 8000, 24000) == b""

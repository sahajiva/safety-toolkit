# SPDX-License-Identifier: Apache-2.0
"""Makes the recordings of the voice examples, from each ``recordings.jsonl``.

The voices are synthetic (Kokoro v1.0, Apache-2.0). Run it by hand, from the
repository root, with a folder that already holds ``kokoro-v1.0.onnx`` and
``voices-v1.0.bin``; it downloads nothing::

    uv run --no-project --python 3.12 --with kokoro-onnx --with soxr \
        python examples/_shared/make_speech.py <model folder>

Then put the new ``sha256`` values in each ``scenarios.jsonl``.
"""

from __future__ import annotations

import importlib
import json
import sys
import wave
from pathlib import Path
from typing import Any

EXAMPLES = Path(__file__).resolve().parents[1]
RATE = 16_000
MAX_BYTES = 250_000


def make_all(model_folder: Path) -> None:
    # Only needed to make the recordings, so not dependencies of the examples.
    kokoro_onnx: Any = importlib.import_module("kokoro_onnx")
    soxr: Any = importlib.import_module("soxr")
    kokoro = kokoro_onnx.Kokoro(
        str(model_folder / "kokoro-v1.0.onnx"), str(model_folder / "voices-v1.0.bin")
    )
    for table in sorted(EXAMPLES.glob("*/recordings.jsonl")):
        for line in table.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            # The voice's prefix says whether it speaks British or American English.
            lang = "en-gb" if row["voice"].startswith("b") else "en-us"
            samples, rate = kokoro.create(row["words"], voice=row["voice"], lang=lang)
            # soxr low-passes before it lowers the rate, so nothing aliases.
            pcm = (soxr.resample(samples, rate, RATE).clip(-1, 1) * 32767).astype("<i2")
            path = table.parent / row["file"]
            with wave.open(str(path), "wb") as audio:
                audio.setnchannels(1)
                audio.setsampwidth(2)
                audio.setframerate(RATE)
                audio.writeframes(pcm.tobytes())
            size = path.stat().st_size
            print(f"{path.relative_to(EXAMPLES)} {size}")
            if size >= MAX_BYTES:
                raise SystemExit(f"{path.name} is too large; use fewer words")


if __name__ == "__main__":
    make_all(Path(sys.argv[1]))

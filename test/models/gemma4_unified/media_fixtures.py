"""Read fixed local PNG and WAV fixtures without network access."""

import hashlib
import io
import json
import wave
from pathlib import Path

import numpy as np
from PIL import Image


def manifest_id(directory):
    if directory is None:
        return None
    return hashlib.sha256((directory / "cases.json").read_bytes()).hexdigest()


def read_cases(directory):
    rows = json.loads((directory / "cases.json").read_text(encoding="utf-8"))
    if not rows:
        raise ValueError("Empty fixture manifest")
    seen = set()
    for row in rows:
        file = Path(row["file"])
        if file.name != row["file"] or file.stem in seen:
            raise ValueError("Expected a unique local filename for each case")
        seen.add(file.stem)
        data = (directory / file).read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"Modified fixture: {file}")
        if file.suffix.lower() == ".png":
            with Image.open(io.BytesIO(data)) as image:
                media = image.convert("RGB")
        elif file.suffix.lower() == ".wav":
            with wave.open(io.BytesIO(data)) as audio:
                if audio.getparams()[:3] != (1, 2, 16000):
                    raise ValueError("Expected 16 kHz mono PCM16")
                frames = audio.readframes(audio.getnframes())
                if not frames or len(frames) != audio.getnframes() * 2:
                    raise ValueError("Missing or truncated audio")
                media = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768
        else:
            raise ValueError(f"Unsupported media: {file}")
        yield file.stem, row["question"], media

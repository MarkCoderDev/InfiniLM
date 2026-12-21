"""Audio input checks for development machines without the native extension."""

import base64
import io
import runpy
import wave
from pathlib import Path

import numpy as np
import pytest


SOURCE = (
    Path(__file__).resolve().parents[3] / "python/infinilm/multimodal/multimodal.py"
)
resolve = runpy.run_path(str(SOURCE))["resolve_multimodal_inputs"]


def audio_message(*values):
    return {
        "role": "user",
        "content": [
            {"type": "audio_url", "audio_url": {"url": value}} for value in values
        ],
    }


def wav_url(values, sample_rate=16000, channels=1):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as f:
        f.setparams((channels, 2, sample_rate, 0, "NONE", "not compressed"))
        f.writeframes(np.asarray(values, dtype="<i2").tobytes())
    return "data:audio/wav;base64," + base64.b64encode(stream.getvalue()).decode(
        "ascii"
    )


def test_waveform_and_wav_are_equivalent():
    pcm = np.array([-32768, -128, 0, 16384, 32767], dtype=np.int16)
    expected = pcm.astype(np.float32) / 32768
    result = resolve(audio_message(wav_url(pcm), expected.astype(np.float64)))
    assert len(result["audios"]) == 2
    assert result["audio_urls"][0] == result["audio_urls"][1]
    for array in result["audios"]:
        assert array.dtype == np.float32
        np.testing.assert_array_equal(array, expected)


def test_distinct_audio_cache_ids():
    result = resolve(audio_message(wav_url([1, 0]), wav_url([0, 1])))
    assert len(set(result["audio_urls"])) == 2


@pytest.mark.parametrize(
    "bad",
    [
        np.array([], dtype=np.float32),
        np.array([np.nan]),
        np.zeros((2, 640)),
        np.ones(640, dtype=np.int16),
        "data:audio/wav;base64,invalid!",
        "data:audio/wav;base64,AA==",
        wav_url([1, 2], sample_rate=8000),
        wav_url([1, 2], channels=2),
    ],
)
def test_invalid_audio(bad):
    with pytest.raises(ValueError):
        resolve(audio_message(bad))

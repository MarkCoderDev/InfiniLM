"""Audio input checks for development machines without the native extension."""

import base64
import hashlib
import io
import json
import os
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


def test_audio_path_is_opt_in_and_confined(tmp_path, monkeypatch):
    root = tmp_path / "audio"
    root.mkdir()
    outside = tmp_path / "outside.wav"
    outside.write_bytes(base64.b64decode(wav_url([1, 2]).split(",")[1]))
    monkeypatch.delenv("INFINILM_AUDIO_ROOT", raising=False)
    with pytest.raises(ValueError, match="INFINILM_AUDIO_ROOT"):
        resolve(audio_message(str(outside)))
    monkeypatch.setenv("INFINILM_AUDIO_ROOT", str(root))
    for path in (
        "relative.wav",
        "https://example.org/audio.mp3",
        str(root / "missing.wav"),
        str(outside),
        str(root / ".." / outside.name),
    ):
        with pytest.raises(ValueError):
            resolve(audio_message(path))


def test_audio_file_downmix_and_cache_key(tmp_path, monkeypatch):
    pytest.importorskip("soundfile")
    monkeypatch.setenv("INFINILM_AUDIO_ROOT", str(tmp_path))
    stereo = wav_url([0, 2, -6, 2, 12, 4], channels=2)
    path = tmp_path / "stereo.WAV"
    path.write_bytes(base64.b64decode(stereo.split(",")[1]))
    result = resolve(audio_message(str(path), wav_url([1, -2, 8])))
    np.testing.assert_array_equal(*result["audios"])
    assert len(set(result["audio_urls"])) == 1


def test_audio_file_resample(tmp_path, monkeypatch):
    pytest.importorskip("soundfile")
    pytest.importorskip("scipy.signal")
    monkeypatch.setenv("INFINILM_AUDIO_ROOT", str(tmp_path))
    data = wav_url([4096] * 241, sample_rate=24000)
    path = tmp_path / "input.wav"
    path.write_bytes(base64.b64decode(data.split(",")[1]))
    samples = resolve(audio_message(str(path)))["audios"][0]
    assert samples.shape == (161,)
    np.testing.assert_allclose(samples[16:-16], 0.125, atol=0.0002)


def test_invalid_audio_files(tmp_path, monkeypatch):
    pytest.importorskip("soundfile")
    monkeypatch.setenv("INFINILM_AUDIO_ROOT", str(tmp_path))
    wav = base64.b64decode(wav_url([1, 2]).split(",")[1])
    for name, data in (
        ("wrong.mp3", wav),
        ("unsupported.ogg", wav),
        ("broken.wav", b"invalid"),
        ("empty.wav", base64.b64decode(wav_url([]).split(",")[1])),
    ):
        path = tmp_path / name
        path.write_bytes(data)
        with pytest.raises(ValueError):
            resolve(audio_message(str(path)))


def test_eval_audio_files(monkeypatch):
    package = os.environ.get("GEMMA_EVAL_PACKAGE")
    if not package:
        pytest.skip("Set GEMMA_EVAL_PACKAGE to check the external WAV and MP3")
    import soundfile as sf

    root = Path(package).resolve()
    monkeypatch.setenv("INFINILM_AUDIO_ROOT", str(root / "assets/audio"))
    manifest = root / "assets/media_manifest.json"
    rows = json.loads(manifest.read_text(encoding="utf-8"))["audios"]
    assert {row["format"] for row in rows} == {"WAV", "MP3"}
    for row in rows:
        path = (root / row["path"]).resolve()
        assert path.is_relative_to(root / "assets/audio")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
        message = audio_message(str(path))
        message["content"].insert(0, {"type": "text", "text": row["prompt"]})
        samples = resolve(message)["audios"][0]
        info = sf.info(path)
        assert (info.samplerate, info.channels) == (row["sample_rate"], row["channels"])
        length = (info.frames * 16000 + info.samplerate - 1) // info.samplerate
        assert samples.shape == (length,)
        assert samples.dtype == np.float32 and samples.flags.c_contiguous
        assert np.isfinite(samples).all() and np.any(samples)

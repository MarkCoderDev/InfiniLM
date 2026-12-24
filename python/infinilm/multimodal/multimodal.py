import base64
import binascii
import hashlib
import os
from io import BytesIO
from pathlib import Path
from typing import List, Union

from PIL import Image


def _load_image(image_url):
    if isinstance(image_url, str) and image_url.startswith("data:image/"):
        try:
            _, encoded = image_url.split(",", 1)
        except ValueError as exc:
            raise ValueError("Invalid data image URL.") from exc

        try:
            image_data = base64.b64decode(encoded, validate=True)
        except binascii.Error as exc:
            raise ValueError("Invalid base64 image data.") from exc

        image_id = f"data:image:{hashlib.sha256(image_data).hexdigest()}"
        return Image.open(BytesIO(image_data)).convert("RGB"), image_id

    return Image.open(image_url).convert("RGB"), image_url


def _load_audio_file(source: str):
    """Read a local file from the configured trusted audio directory."""
    root = os.environ.get("INFINILM_AUDIO_ROOT")
    if not root:
        raise ValueError("Local audio files require INFINILM_AUDIO_ROOT")
    path = Path(source)
    if not path.is_absolute() or path.drive.startswith("\\\\") or ".." in path.parts:
        raise ValueError("Expected an absolute local audio path")
    path = path.resolve()
    if not path.is_relative_to(Path(root).resolve()) or not path.is_file():
        raise ValueError("Audio file unavailable under INFINILM_AUDIO_ROOT")
    formats = {".wav": "WAV", ".mp3": "MP3"}
    expected = formats.get(path.suffix.lower())
    if not expected:
        raise ValueError("Expected a WAV or MP3 file")

    import numpy as np

    try:
        import soundfile as sf
    except ImportError as exc:
        raise ImportError("Install InfiniLM[audio] to read audio files") from exc

    try:
        with sf.SoundFile(path) as audio:
            if audio.format != expected or audio.channels not in (1, 2):
                raise ValueError("Expected a mono or stereo WAV or MP3 file")
            rate = audio.samplerate
            samples = audio.read(dtype="float32")
    except (sf.SoundFileError, OSError) as exc:
        raise ValueError("Cannot decode audio file") from exc

    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    if rate != 16000 and samples.size:
        try:
            from scipy.signal import resample_poly
        except ImportError as exc:
            raise ImportError("Install InfiniLM[audio] to resample audio") from exc
        samples = resample_poly(samples, 16000, rate)
    return np.ascontiguousarray(samples, dtype=np.float32)


def _load_audio(source):
    """Normalize file, WAV data URL and waveform inputs for the 16 kHz processor."""
    import wave

    import numpy as np

    prefix = "data:audio/wav;base64,"
    if isinstance(source, np.ndarray):
        if source.dtype.kind != "f" or source.ndim != 1:
            raise ValueError(
                "Predecoded audio must be a one-dimensional float waveform"
            )
        samples = np.ascontiguousarray(source, dtype=np.float32)
    elif isinstance(source, str) and source.startswith(prefix):
        try:
            data = base64.b64decode(source[len(prefix) :], validate=True)
            with wave.open(BytesIO(data), "rb") as wav:
                if (wav.getnchannels(), wav.getframerate(), wav.getsampwidth()) != (
                    1,
                    16000,
                    2,
                ):
                    raise ValueError("Expected mono 16 kHz PCM16 WAV audio")
                frames = wav.readframes(wav.getnframes())
                if len(frames) != 2 * wav.getnframes():
                    raise ValueError("Truncated WAV audio")
            samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        except (binascii.Error, EOFError, wave.Error) as exc:
            raise ValueError("Invalid WAV data URL") from exc
    elif isinstance(source, str):
        samples = _load_audio_file(source)
    else:
        raise ValueError("Expected an audio path, WAV data URL or 16 kHz waveform")
    if not samples.size or not np.isfinite(samples).all():
        raise ValueError("Expected nonempty, finite audio samples")
    return samples, f"audio:16000:{hashlib.sha256(samples).hexdigest()}"


def has_multimodal_inputs(messages: Union[List[dict], dict]) -> bool:
    """Check if the input messages contain any multimodal inputs."""
    if isinstance(messages, dict):
        messages = [messages]

    for msg in messages:
        content = msg.get("content", [])
        if not isinstance(content, list):
            return False

        for item in content:
            if item.get("type") in ["image_url", "video_url", "audio_url"]:
                return True

    return False


def resolve_multimodal_inputs(messages: Union[List[dict], dict]):
    """Get images, videos, audios from the messages."""
    if isinstance(messages, dict):
        messages = [messages]

    images = []
    image_urls = []
    videos = []
    video_urls = []
    audios = []
    audio_urls = []

    for msg in messages:
        content = msg.get("content", [])
        if not isinstance(content, list):
            continue

        for item in content:
            if item.get("type") == "text":
                pass
            elif item.get("type") == "image_url":
                image, image_id = _load_image(item["image_url"]["url"])
                images.append(image)
                image_urls.append(image_id)
            elif item.get("type") == "video_url":
                video = item["video_url"]["url"]
                videos.append(video)
                if isinstance(video, str):
                    video_urls.append(video)
                else:
                    video_urls.append(
                        f"predecoded_video:{len(video_urls)}:{len(video)}"
                    )
            elif item.get("type") == "audio_url":
                audio, audio_id = _load_audio(item["audio_url"]["url"])
                audios.append(audio)
                audio_urls.append(audio_id)
            else:
                raise NotImplementedError("Unsupported multimodal content type")

    return {
        "images": images,
        "image_urls": image_urls,
        "videos": videos,
        "video_urls": video_urls,
        "audios": audios,
        "audio_urls": audio_urls,
    }

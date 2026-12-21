import base64
import binascii
import hashlib
from io import BytesIO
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


def _load_audio(source):
    """Decode a mono 16 kHz PCM16 WAV data URL or accept a predecoded waveform."""
    import wave

    import numpy as np

    if isinstance(source, np.ndarray):
        if source.dtype.kind != "f" or source.ndim != 1:
            raise ValueError(
                "Predecoded audio must be a one-dimensional float waveform"
            )
        samples = np.ascontiguousarray(source, dtype=np.float32)
    else:
        prefix = "data:audio/wav;base64,"
        if not isinstance(source, str) or not source.startswith(prefix):
            raise ValueError("Expected a WAV data URL or 16 kHz waveform")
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

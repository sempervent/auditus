"""WAV validation and conversion to the native Speech2Text array."""

from __future__ import annotations

import io
import wave
from dataclasses import dataclass

import numpy as np

from auditus.config import AudioConfig


class AudioError(ValueError):
    """Base class for audio validation failures."""

    status_code = 422
    error_type = "invalid_audio"


class MalformedAudioError(AudioError):
    status_code = 400
    error_type = "malformed_audio"


class UnsupportedAudioError(AudioError):
    status_code = 415
    error_type = "unsupported_audio"


class AudioTooLargeError(AudioError):
    status_code = 413
    error_type = "audio_too_large"


@dataclass(frozen=True)
class DecodedAudio:
    pcm: bytes
    sample_rate: int
    channels: int
    sample_width: int
    duration_seconds: float
    samples: np.ndarray


def _riff_wave(payload: bytes) -> None:
    if len(payload) < 12 or payload[0:4] != b"RIFF" or payload[8:12] != b"WAVE":
        raise MalformedAudioError("malformed WAV header")


def decode_wav_bytes(payload: bytes, config: AudioConfig) -> DecodedAudio:
    if not payload:
        raise MalformedAudioError("empty audio upload")
    if len(payload) > config.max_upload_bytes:
        raise AudioTooLargeError(f"upload exceeds maximum size of {config.max_upload_bytes} bytes")
    _riff_wave(payload)
    try:
        with wave.open(io.BytesIO(payload), "rb") as handle:
            channels = handle.getnchannels()
            sample_width = handle.getsampwidth()
            sample_rate = handle.getframerate()
            frame_count = handle.getnframes()
            compression = handle.getcomptype()
            pcm = handle.readframes(frame_count)
    except wave.Error as exc:
        raise MalformedAudioError(f"malformed WAV: {exc}") from exc

    if compression != "NONE":
        raise UnsupportedAudioError(f"unsupported WAV compression: {compression}")
    if channels < 1 or sample_rate <= 0 or sample_width <= 0:
        raise MalformedAudioError("invalid WAV format fields")
    if frame_count <= 0 or not pcm:
        raise AudioError("WAV contains no audio frames")
    expected = frame_count * channels * sample_width
    if len(pcm) < expected:
        raise MalformedAudioError("WAV data is truncated")

    converted = False
    if (
        sample_rate != config.sample_rate
        or channels != config.channels
        or sample_width != config.sample_width
    ):
        if not config.allow_conversion:
            raise UnsupportedAudioError(
                f"audio must be PCM signed 16-bit little-endian {config.sample_rate} Hz mono"
            )
        pcm, sample_rate, channels, sample_width = _convert_to_canonical(
            pcm,
            sample_rate=sample_rate,
            channels=channels,
            sample_width=sample_width,
            target_rate=config.sample_rate,
        )
        converted = True
        frame_count = len(pcm) // (channels * sample_width)

    duration = frame_count / float(sample_rate)
    if duration > config.max_duration_seconds:
        raise AudioError(
            f"recording duration {duration:.3f}s exceeds {config.max_duration_seconds:.3f}s"
        )

    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    samples = np.ascontiguousarray(samples, dtype="<f4")
    if samples.size == 0:
        raise AudioError("WAV contains no audio frames")
    _ = converted
    return DecodedAudio(
        pcm=pcm,
        sample_rate=sample_rate,
        channels=channels,
        sample_width=sample_width,
        duration_seconds=duration,
        samples=samples,
    )


def _convert_to_canonical(
    pcm: bytes,
    *,
    sample_rate: int,
    channels: int,
    sample_width: int,
    target_rate: int,
) -> tuple[bytes, int, int, int]:
    if sample_width == 1:
        data = np.frombuffer(pcm, dtype=np.uint8).astype(np.int16)
        data = (data - 128) << 8
    elif sample_width == 2:
        data = np.frombuffer(pcm, dtype="<i2").astype(np.int16)
    elif sample_width == 4:
        data = (np.frombuffer(pcm, dtype="<i4") >> 16).astype(np.int16)
    else:
        raise UnsupportedAudioError(f"unsupported sample width {sample_width}")
    if channels > 1:
        usable = (data.size // channels) * channels
        data = data[:usable].reshape(-1, channels).mean(axis=1).astype(np.int16)
    if sample_rate != target_rate:
        if data.size == 0:
            raise AudioError("WAV contains no audio frames")
        duration = data.size / float(sample_rate)
        target_count = max(1, round(duration * target_rate))
        source_x = np.linspace(0.0, 1.0, num=data.size, endpoint=False)
        target_x = np.linspace(0.0, 1.0, num=target_count, endpoint=False)
        resampled = np.interp(target_x, source_x, data.astype(np.float64))
        data = np.clip(resampled, -32768, 32767).astype(np.int16)
    return data.astype("<i2").tobytes(), target_rate, 1, 2


def write_wav_bytes(
    pcm: bytes,
    *,
    sample_rate: int = 16000,
    channels: int = 1,
    sample_width: int = 2,
) -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(sample_width)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm)
    return output.getvalue()

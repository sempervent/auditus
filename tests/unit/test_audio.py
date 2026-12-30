from __future__ import annotations

import io
import wave

import pytest

from auditus.audio import (
    AudioError,
    AudioTooLargeError,
    MalformedAudioError,
    UnsupportedAudioError,
    decode_wav_bytes,
    write_wav_bytes,
)
from auditus.config import AudioConfig
from tests.conftest import wav_bytes


def test_decode_canonical_wav() -> None:
    decoded = decode_wav_bytes(wav_bytes(0.2), AudioConfig())
    assert decoded.sample_rate == 16000
    assert decoded.channels == 1
    assert decoded.sample_width == 2
    assert decoded.duration_seconds == pytest.approx(0.2, abs=0.01)
    assert decoded.samples.dtype.name == "float32"
    assert decoded.samples.size > 0


def test_empty_payload() -> None:
    with pytest.raises(MalformedAudioError):
        decode_wav_bytes(b"", AudioConfig())


def test_malformed_header() -> None:
    with pytest.raises(MalformedAudioError):
        decode_wav_bytes(b"not a wav file", AudioConfig())


def test_truncated_header() -> None:
    with pytest.raises(MalformedAudioError):
        decode_wav_bytes(b"RIFF", AudioConfig())


def test_truncated_data() -> None:
    payload = bytearray(wav_bytes(0.2))
    with pytest.raises(MalformedAudioError):
        decode_wav_bytes(bytes(payload[:40]), AudioConfig())


def test_empty_frames() -> None:
    payload = write_wav_bytes(b"", sample_rate=16000)
    with pytest.raises(AudioError):
        decode_wav_bytes(payload, AudioConfig())


def test_oversized_upload() -> None:
    config = AudioConfig(max_upload_bytes=64)
    with pytest.raises(AudioTooLargeError):
        decode_wav_bytes(wav_bytes(0.2), config)


def test_unsupported_rate_without_conversion() -> None:
    with pytest.raises(UnsupportedAudioError):
        decode_wav_bytes(wav_bytes(0.2, sample_rate=8000), AudioConfig())


def test_unsupported_channels_without_conversion() -> None:
    with pytest.raises(UnsupportedAudioError):
        decode_wav_bytes(wav_bytes(0.2, channels=2), AudioConfig())


def test_conversion_resamples_and_downmixes() -> None:
    config = AudioConfig(allow_conversion=True)
    decoded = decode_wav_bytes(
        wav_bytes(0.2, sample_rate=8000, channels=2, sample_width=2),
        config,
    )
    assert decoded.sample_rate == 16000
    assert decoded.channels == 1
    assert decoded.duration_seconds == pytest.approx(0.2, abs=0.02)


def test_conversion_8bit_and_32bit() -> None:
    config = AudioConfig(allow_conversion=True)
    eight = decode_wav_bytes(wav_bytes(0.1, sample_width=1), config)
    thirty_two = decode_wav_bytes(wav_bytes(0.1, sample_width=4), config)
    assert eight.sample_width == 2
    assert thirty_two.channels == 1


def test_duration_limit() -> None:
    config = AudioConfig(max_duration_seconds=0.1, max_upload_bytes=2_097_152)
    with pytest.raises(AudioError, match="duration"):
        decode_wav_bytes(wav_bytes(0.3), config)


def test_compressed_wav_rejected() -> None:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\x00\x00" * 160)
    payload = bytearray(buffer.getvalue())
    # Mutate the fmt chunk audio format from PCM (1) to A-law (6).
    payload[20:22] = (6).to_bytes(2, "little")
    with pytest.raises((UnsupportedAudioError, MalformedAudioError)):
        decode_wav_bytes(bytes(payload), AudioConfig())

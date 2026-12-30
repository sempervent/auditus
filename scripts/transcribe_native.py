#!/usr/bin/env python3
"""Standalone Hailo-10H Whisper transcription.

Uses the installed HailoRT 5.1.1 Speech2Text API. Does not fall back to CPU
Whisper.
"""

from __future__ import annotations

import argparse
import sys
import time
import wave
from pathlib import Path

import numpy as np

DEFAULT_MODEL = "/usr/local/hailo/resources/models/hailo10h/Whisper-Base.hef"
NATIVE_SAMPLE_RATE = 16000
NATIVE_CHANNELS = 1
NATIVE_SAMPLE_WIDTH = 2


class AudioFormatError(ValueError):
    """Raised when the input WAV is not usable."""


def load_wav_as_native(path: Path) -> tuple[np.ndarray, float]:
    """Load a WAV file and convert it to the native Speech2Text array."""

    try:
        with wave.open(str(path), "rb") as wav_file:
            channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            sample_rate = wav_file.getframerate()
            frame_count = wav_file.getnframes()
            compression = wav_file.getcomptype()
            raw = wav_file.readframes(frame_count)
    except wave.Error as exc:
        raise AudioFormatError(f"invalid WAV container: {exc}") from exc

    if compression != "NONE":
        raise AudioFormatError(f"unsupported WAV compression: {compression}")
    if sample_width != NATIVE_SAMPLE_WIDTH:
        raise AudioFormatError(f"unsupported sample width {sample_width}; expected 16-bit PCM")
    if channels < 1:
        raise AudioFormatError("WAV has no channels")
    if frame_count <= 0 or not raw:
        raise AudioFormatError("WAV contains no audio frames")
    if len(raw) < frame_count * channels * sample_width:
        raise AudioFormatError("WAV data is truncated")

    samples = np.frombuffer(raw, dtype="<i2")
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    audio = samples.astype(np.float32) / 32768.0

    if sample_rate != NATIVE_SAMPLE_RATE:
        duration = audio.shape[0] / float(sample_rate)
        target_count = max(1, int(round(duration * NATIVE_SAMPLE_RATE)))
        source_x = np.linspace(0.0, 1.0, num=audio.shape[0], endpoint=False)
        target_x = np.linspace(0.0, 1.0, num=target_count, endpoint=False)
        audio = np.interp(target_x, source_x, audio).astype(np.float32)

    audio = np.ascontiguousarray(audio, dtype="<f4")
    duration_seconds = audio.shape[0] / float(NATIVE_SAMPLE_RATE)
    return audio, duration_seconds


def transcribe(
    wav_path: Path,
    model_path: Path,
    language: str,
    timeout_ms: int,
) -> int:
    from hailo_platform import VDevice
    from hailo_platform.genai import Speech2Text, Speech2TextTask

    audio, duration_seconds = load_wav_as_native(wav_path)
    print(f"audio_path={wav_path}")
    print(f"audio_duration_seconds={duration_seconds:.3f}")
    print(f"audio_samples={audio.shape[0]}")
    print(f"audio_dtype={audio.dtype}")
    print(f"model_path={model_path}")

    vdevice = None
    speech2text = None
    try:
        init_started = time.perf_counter()
        params = VDevice.create_params()
        vdevice = VDevice(params)
        speech2text = Speech2Text(vdevice, str(model_path))
        init_seconds = time.perf_counter() - init_started
        print(f"initialization_seconds={init_seconds:.3f}")
        print(f"physical_devices={vdevice.get_physical_devices_ids()}")

        infer_started = time.perf_counter()
        text = speech2text.generate_all_text(
            audio_data=audio,
            task=Speech2TextTask.TRANSCRIBE,
            language=language,
            timeout_ms=timeout_ms,
        )
        infer_seconds = time.perf_counter() - infer_started
        print(f"inference_seconds={infer_seconds:.3f}")
        if duration_seconds > 0:
            print(f"real_time_factor={infer_seconds / duration_seconds:.3f}")
        print("transcript:")
        print(text)
        if not str(text).strip():
            print("error=empty_transcript", file=sys.stderr)
            return 2
        return 0
    finally:
        if speech2text is not None:
            speech2text.release()
        if vdevice is not None:
            vdevice.release()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path, help="Path to a WAV recording")
    parser.add_argument("--model", type=Path, default=Path(DEFAULT_MODEL))
    parser.add_argument("--language", default="en")
    parser.add_argument("--timeout-ms", type=int, default=30000)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.wav.is_file():
        print(f"WAV file not found: {args.wav}", file=sys.stderr)
        return 1
    if not args.model.is_file():
        print(f"HEF model not found: {args.model}", file=sys.stderr)
        return 1
    try:
        return transcribe(args.wav, args.model, args.language, args.timeout_ms)
    except AudioFormatError as exc:
        print(f"audio format error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"hardware transcription failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

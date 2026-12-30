#!/usr/bin/env python3
"""Hardware benchmark for persistent Hailo Whisper inference."""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import time
import wave
from pathlib import Path

from auditus.audio import decode_wav_bytes
from auditus.config import AudioConfig, settings_for_tests
from auditus.engine import HailoEngine

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
MODEL = "/usr/local/hailo/resources/models/hailo10h/Whisper-Base.hef"


def rss_kb() -> int:
    status = Path("/proc/self/status").read_text(encoding="utf-8")
    for line in status.splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
    return 0


def cpu_times() -> tuple[float, float]:
    usage = os.times()
    return usage.user + usage.system, time.perf_counter()


def generate_wav(path: Path, text: str, speed: int = 140) -> None:
    raw = path.with_suffix(".raw.wav")
    subprocess.run(
        ["espeak-ng", "-v", "en-us", "-s", str(speed), "-w", str(raw), text],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(raw),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-sample_fmt",
            "s16",
            "-c:a",
            "pcm_s16le",
            str(path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    raw.unlink(missing_ok=True)


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as handle:
        return handle.getnframes() / float(handle.getframerate())


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[index]


def transcribe_file(engine: HailoEngine, path: Path) -> dict[str, float | str]:
    decoded = decode_wav_bytes(path.read_bytes(), AudioConfig(max_duration_seconds=60))
    started = time.perf_counter()
    result = engine.transcribe(decoded.samples, "en")
    elapsed = time.perf_counter() - started
    return {
        "path": str(path),
        "audio_seconds": decoded.duration_seconds,
        "inference_seconds": elapsed,
        "real_time_factor": elapsed / decoded.duration_seconds,
        "transcript": result.text,
    }


def main() -> int:
    FIXTURES.mkdir(parents=True, exist_ok=True)
    short = FIXTURES / "short.wav"
    near_ten = FIXTURES / "near_ten.wav"
    longer = FIXTURES / "longer.wav"
    reference = FIXTURES / "reference.wav"
    if not short.exists():
        generate_wav(short, "Gamehendge is operational.")
    if not near_ten.exists():
        generate_wav(
            near_ten,
            "The quick brown fox jumps over the lazy dog. "
            "Gamehendge is operational and the transcription service is ready.",
            speed=125,
        )
    if not longer.exists():
        generate_wav(
            longer,
            "The quick brown fox jumps over the lazy dog. Gamehendge is operational. "
            "Speech recognition on the Hailo accelerator must remain persistent across requests. "
            "The service listens on the Gamehendge network and returns real transcripts.",
            speed=120,
        )

    settings = settings_for_tests(
        server={"host": "127.0.0.1"},
        inference={"backend": "hailo", "native_timeout_ms": 60000},
        security={"require_token": False},
        audio={"max_duration_seconds": 60, "max_upload_bytes": 4_194_304},
    )
    engine = HailoEngine(settings)
    cpu_before, wall_before = cpu_times()
    rss_before = rss_kb()
    load_seconds = engine.load()
    rss_loaded = rss_kb()
    try:
        first = transcribe_file(engine, reference)
        warm: list[dict[str, float | str]] = []
        for _ in range(10):
            warm.append(transcribe_file(engine, reference))
        short_result = transcribe_file(engine, short)
        near_result = transcribe_file(engine, near_ten)
        longer_result = transcribe_file(engine, longer)
        cpu_after, wall_after = cpu_times()
        rss_after = rss_kb()
        warm_latencies = [float(item["inference_seconds"]) for item in warm]
        report = {
            "model": MODEL,
            "initialization_seconds": load_seconds,
            "first_inference": first,
            "warm_count": len(warm),
            "warm_median_seconds": statistics.median(warm_latencies),
            "warm_p95_seconds": percentile(warm_latencies, 95),
            "warm_median_rtf": statistics.median(
                [float(item["real_time_factor"]) for item in warm]
            ),
            "short": short_result,
            "near_ten": near_result,
            "longer": longer_result,
            "rss_kb_before": rss_before,
            "rss_kb_loaded": rss_loaded,
            "rss_kb_after": rss_after,
            "cpu_seconds": cpu_after - cpu_before,
            "wall_seconds": wall_after - wall_before,
            "cpu_utilization": (cpu_after - cpu_before) / max(wall_after - wall_before, 1e-9),
            "reference_duration_seconds": wav_duration(reference),
        }
        print(json.dumps(report, indent=2))
        output = ROOT / "docs" / "benchmark-results.json"
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return 0
    finally:
        engine.release()


if __name__ == "__main__":
    raise SystemExit(main())

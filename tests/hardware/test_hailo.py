from __future__ import annotations

import os
from pathlib import Path

import pytest

from auditus.audio import decode_wav_bytes
from auditus.config import AudioConfig, load_settings
from auditus.engine import HailoEngine

pytestmark = pytest.mark.hardware

REFERENCE = Path(__file__).resolve().parents[1] / "fixtures" / "reference.wav"


def _hardware_enabled() -> bool:
    return os.environ.get("AUDITUS_HARDWARE_TESTS") == "1"


@pytest.mark.skipif(
    not _hardware_enabled(),
    reason="hardware tests require AUDITUS_HARDWARE_TESTS=1",
)
def test_hailo_transcribes_reference() -> None:
    settings = load_settings(
        environ={
            "AUDITUS_SERVER__HOST": "127.0.0.1",
            "AUDITUS_SECURITY__REQUIRE_TOKEN": "false",
        }
    )
    engine = HailoEngine(settings)
    try:
        engine.load()
        decoded = decode_wav_bytes(REFERENCE.read_bytes(), AudioConfig())
        first = engine.transcribe(decoded.samples, "en")
        second = engine.transcribe(decoded.samples, "en")
        assert first.text.strip()
        assert second.text.strip()
        assert engine.ready is True
    finally:
        engine.release()

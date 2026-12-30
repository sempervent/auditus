from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from auditus.audio import write_wav_bytes
from auditus.config import Settings, settings_for_tests
from auditus.engine import MockEngine
from auditus.service import create_app

FIXTURES = Path(__file__).parent / "fixtures"


def pcm_silence(duration_seconds: float = 0.25, sample_rate: int = 16000) -> bytes:
    frames = max(1, int(duration_seconds * sample_rate))
    return b"\x00\x00" * frames


def wav_bytes(
    duration_seconds: float = 0.25,
    *,
    sample_rate: int = 16000,
    channels: int = 1,
    sample_width: int = 2,
) -> bytes:
    if sample_width == 2 and channels == 1:
        pcm = pcm_silence(duration_seconds, sample_rate)
    else:
        frames = max(1, int(duration_seconds * sample_rate))
        pcm = b"\x00" * (frames * channels * sample_width)
    return write_wav_bytes(
        pcm,
        sample_rate=sample_rate,
        channels=channels,
        sample_width=sample_width,
    )


@pytest.fixture
def reference_wav() -> bytes:
    path = FIXTURES / "reference.wav"
    return path.read_bytes()


@pytest.fixture
def mock_engine() -> MockEngine:
    return MockEngine()


@pytest.fixture
def settings() -> Settings:
    return settings_for_tests()


@pytest.fixture
def client(settings: Settings, mock_engine: MockEngine) -> Iterator[TestClient]:
    app = create_app(settings, engine=mock_engine)
    with TestClient(app) as test_client:
        yield test_client

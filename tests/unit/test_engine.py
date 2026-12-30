from __future__ import annotations

import numpy as np
import pytest

from auditus.config import settings_for_tests
from auditus.engine import EngineError, HailoEngine, MockEngine, build_engine


def test_mock_engine_lifecycle() -> None:
    engine = MockEngine()
    assert engine.ready is False
    engine.load()
    assert engine.ready is True
    samples = np.zeros(1600, dtype=np.float32)
    result = engine.transcribe(samples, "en")
    assert "fox" in result.text
    engine.release()
    assert engine.ready is False
    assert engine.release_calls == 1


def test_mock_engine_failures() -> None:
    loader = MockEngine(fail_load=True)
    with pytest.raises(EngineError):
        loader.load()
    engine = MockEngine(fail_infer=True)
    engine.load()
    with pytest.raises(EngineError):
        engine.transcribe(np.zeros(8, dtype=np.float32), "en")
    unloaded = MockEngine()
    with pytest.raises(EngineError):
        unloaded.transcribe(np.zeros(8, dtype=np.float32), "en")


def test_build_engine_selects_mock_explicitly() -> None:
    settings = settings_for_tests()
    engine = build_engine(settings)
    assert isinstance(engine, MockEngine)


def test_build_engine_default_is_hailo() -> None:
    settings = settings_for_tests(inference={"backend": "hailo"})
    engine = build_engine(settings)
    assert isinstance(engine, HailoEngine)


def test_hailo_engine_not_ready_without_load() -> None:
    engine = HailoEngine(settings_for_tests(inference={"backend": "hailo"}))
    with pytest.raises(EngineError):
        engine.transcribe(np.zeros(8, dtype=np.float32), "en")
    engine.release()

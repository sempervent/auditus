from __future__ import annotations

import time

import numpy as np
import pytest

from auditus.engine import EngineError, MockEngine
from auditus.metrics import Metrics
from auditus.worker import InferenceWorker, QueueFullError, WorkerNotReadyError


def _samples() -> np.ndarray:
    return np.zeros(160, dtype=np.float32)


def test_worker_loads_once_and_releases() -> None:
    engine = MockEngine()
    worker = InferenceWorker(engine, max_pending_requests=2, metrics=Metrics())
    worker.start()
    assert worker.wait_until_loaded(2)
    future = worker.submit(_samples(), "en")
    result = future.result(timeout=2)
    assert result.text
    worker.shutdown(2)
    assert engine.load_calls == 1
    assert engine.release_calls == 1
    assert worker.ready is False


def test_worker_startup_failure() -> None:
    engine = MockEngine(fail_load=True)
    worker = InferenceWorker(engine, max_pending_requests=2, metrics=Metrics())
    worker.start()
    worker.wait_until_loaded(2)
    assert worker.ready is False
    assert worker.load_error is not None
    with pytest.raises(WorkerNotReadyError):
        worker.submit(_samples(), "en")
    worker.shutdown(2)


def test_worker_queue_full() -> None:
    engine = MockEngine(infer_delay_seconds=0.3)
    worker = InferenceWorker(engine, max_pending_requests=1, metrics=Metrics())
    worker.start()
    assert worker.wait_until_loaded(2)
    first = worker.submit(_samples(), "en")
    time.sleep(0.05)
    second = worker.submit(_samples(), "en")
    with pytest.raises(QueueFullError):
        worker.submit(_samples(), "en")
    first.result(timeout=2)
    second.result(timeout=2)
    worker.shutdown(2)


def test_worker_inference_failure() -> None:
    engine = MockEngine(fail_infer=True)
    worker = InferenceWorker(engine, max_pending_requests=2, metrics=Metrics())
    worker.start()
    assert worker.wait_until_loaded(2)
    future = worker.submit(_samples(), "en")
    with pytest.raises(EngineError):
        future.result(timeout=2)
    worker.shutdown(2)

"""Dedicated inference worker.

The Hailo VDevice and Speech2Text objects are created, used, and released on
this thread. Native accelerator calls cannot be interrupted safely; cancelled
or timed-out HTTP requests leave the in-flight call running until it finishes.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass

import numpy as np

from auditus.engine import EngineError, SpeechEngine, Transcript
from auditus.metrics import Metrics

LOGGER = logging.getLogger("auditus.worker")


class QueueFullError(RuntimeError):
    """Raised when the bounded inference queue cannot accept another request."""


class WorkerNotReadyError(RuntimeError):
    """Raised when inference is requested before the model is loaded."""


@dataclass
class _Job:
    samples: np.ndarray
    language: str
    future: Future[Transcript]


class InferenceWorker:
    def __init__(
        self,
        engine: SpeechEngine,
        *,
        max_pending_requests: int,
        metrics: Metrics,
    ) -> None:
        self._engine = engine
        self._metrics = metrics
        self._queue: queue.Queue[_Job | None] = queue.Queue(maxsize=max_pending_requests)
        self._thread = threading.Thread(
            target=self._run,
            name="auditus-inference",
            daemon=True,
        )
        self._ready = threading.Event()
        self._stopped = threading.Event()
        self._load_error: str | None = None
        self._load_seconds = 0.0
        self._active = 0
        self._lock = threading.Lock()
        self._started = False

    @property
    def load_seconds(self) -> float:
        return self._load_seconds

    @property
    def load_error(self) -> str | None:
        return self._load_error

    @property
    def ready(self) -> bool:
        return self._ready.is_set() and self._engine.ready and self._load_error is None

    @property
    def queue_depth(self) -> int:
        with self._lock:
            return self._queue.qsize() + self._active

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        self._thread.start()

    def wait_until_loaded(self, timeout: float | None = None) -> bool:
        self._ready.wait(timeout=timeout)
        return self.ready

    def submit(self, samples: np.ndarray, language: str) -> Future[Transcript]:
        if not self.ready:
            raise WorkerNotReadyError(self._load_error or "model is not ready")
        future: Future[Transcript] = Future()
        job = _Job(samples=samples, language=language, future=future)
        try:
            self._queue.put_nowait(job)
        except queue.Full as exc:
            raise QueueFullError("inference queue is full") from exc
        self._publish_depth()
        return future

    def shutdown(self, timeout: float) -> None:
        if not self._started:
            return
        deadline = time.monotonic() + timeout
        while True:
            try:
                self._queue.put_nowait(None)
                break
            except queue.Full:
                if time.monotonic() >= deadline:
                    LOGGER.warning("shutdown timed out waiting to enqueue stop signal")
                    break
                time.sleep(0.05)
        remaining = max(0.1, deadline - time.monotonic())
        self._thread.join(timeout=remaining)
        if self._thread.is_alive():
            LOGGER.warning(
                "inference worker still running after shutdown timeout; "
                "native accelerator calls cannot be interrupted"
            )
        self._stopped.set()

    def _publish_depth(self) -> None:
        self._metrics.queue_depth.set(self.queue_depth)

    def _run(self) -> None:
        try:
            self._load_seconds = self._engine.load()
            self._metrics.model_load_duration.set(self._load_seconds)
            self._metrics.model_ready.set(1)
            LOGGER.info(
                "model loaded",
                extra={"load_seconds": self._load_seconds, "engine": self._engine.name},
            )
        except Exception as exc:
            self._load_error = f"{type(exc).__name__}: {exc}"
            self._metrics.model_ready.set(0)
            self._metrics.errors_total.labels(category="startup").inc()
            LOGGER.exception("model load failed")
        finally:
            self._ready.set()

        while True:
            job = self._queue.get()
            if job is None:
                break
            with self._lock:
                self._active = 1
            self._publish_depth()
            try:
                if job.future.set_running_or_notify_cancel():
                    transcript = self._engine.transcribe(job.samples, job.language)
                    job.future.set_result(transcript)
            except Exception as exc:
                category = exc.category if isinstance(exc, EngineError) else "inference"
                self._metrics.errors_total.labels(category=category).inc()
                if not job.future.done():
                    job.future.set_exception(exc)
            finally:
                with self._lock:
                    self._active = 0
                self._queue.task_done()
                self._publish_depth()

        try:
            self._engine.release()
        except Exception:
            LOGGER.exception("engine release failed")
        self._metrics.model_ready.set(0)
        self._metrics.queue_depth.set(0)

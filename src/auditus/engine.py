"""Speech engines. Production default is the physical Hailo accelerator."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from auditus.config import Settings


class EngineError(RuntimeError):
    """Raised when model load or inference fails."""

    def __init__(self, message: str, *, category: str = "engine") -> None:
        super().__init__(message)
        self.category = category


@dataclass(frozen=True)
class Transcript:
    text: str
    language: str
    model: str
    inference_seconds: float


class SpeechEngine(Protocol):
    name: str

    def load(self) -> float:
        """Load the model and return initialization seconds."""

    def transcribe(self, samples: np.ndarray, language: str) -> Transcript:
        """Transcribe native float32 audio."""

    def release(self) -> None:
        """Release accelerator or mock resources."""

    @property
    def ready(self) -> bool:
        """Return whether the engine can accept inference."""


class MockEngine:
    """Deterministic engine for automated tests. Never used as a silent fallback."""

    name = "mock"

    def __init__(
        self,
        *,
        model_id: str = "whisper-base",
        text: str = "The quick brown fox jumps over the lazy dog.",
        fail_load: bool = False,
        fail_infer: bool = False,
        infer_delay_seconds: float = 0.0,
        load_delay_seconds: float = 0.0,
    ) -> None:
        self.model_id = model_id
        self.text = text
        self.fail_load = fail_load
        self.fail_infer = fail_infer
        self.infer_delay_seconds = infer_delay_seconds
        self.load_delay_seconds = load_delay_seconds
        self._ready = False
        self.load_calls = 0
        self.transcribe_calls = 0
        self.release_calls = 0
        self.last_language: str | None = None
        self.last_sample_count = 0

    @property
    def ready(self) -> bool:
        return self._ready

    def load(self) -> float:
        self.load_calls += 1
        if self.load_delay_seconds:
            time.sleep(self.load_delay_seconds)
        if self.fail_load:
            raise EngineError("mock engine failed to load", category="startup")
        self._ready = True
        return self.load_delay_seconds

    def transcribe(self, samples: np.ndarray, language: str) -> Transcript:
        if not self._ready:
            raise EngineError("mock engine is not loaded", category="not_ready")
        self.transcribe_calls += 1
        self.last_language = language
        self.last_sample_count = int(samples.shape[0])
        started = time.perf_counter()
        if self.infer_delay_seconds:
            time.sleep(self.infer_delay_seconds)
        if self.fail_infer:
            raise EngineError("mock inference failed", category="inference")
        elapsed = time.perf_counter() - started
        return Transcript(
            text=self.text,
            language=language,
            model=self.model_id,
            inference_seconds=elapsed,
        )

    def release(self) -> None:
        self.release_calls += 1
        self._ready = False


class HailoEngine:
    """Persistent HailoRT Speech2Text engine. No CPU Whisper fallback."""

    name = "hailo"

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._vdevice: Any = None
        self._speech2text: Any = None
        self._ready = False

    @property
    def ready(self) -> bool:
        return self._ready

    def load(self) -> float:
        from hailo_platform import VDevice
        from hailo_platform.genai import Speech2Text

        started = time.perf_counter()
        params = VDevice.create_params()
        vdevice = VDevice(params)
        try:
            speech2text = Speech2Text(vdevice, self._settings.model.path)
        except Exception:
            vdevice.release()
            raise
        self._vdevice = vdevice
        self._speech2text = speech2text
        self._ready = True
        return time.perf_counter() - started

    def transcribe(self, samples: np.ndarray, language: str) -> Transcript:
        if not self._ready or self._speech2text is None:
            raise EngineError("Hailo engine is not loaded", category="not_ready")
        from hailo_platform.genai import Speech2TextTask

        audio = np.ascontiguousarray(samples, dtype="<f4")
        started = time.perf_counter()
        try:
            text = self._speech2text.generate_all_text(
                audio_data=audio,
                task=Speech2TextTask.TRANSCRIBE,
                language=language,
                timeout_ms=self._settings.inference.native_timeout_ms,
            )
        except Exception as exc:
            raise EngineError(
                f"Hailo transcription failed: {exc}",
                category="accelerator",
            ) from exc
        elapsed = time.perf_counter() - started
        return Transcript(
            text=str(text),
            language=language,
            model=self._settings.model.id,
            inference_seconds=elapsed,
        )

    def release(self) -> None:
        speech2text = self._speech2text
        vdevice = self._vdevice
        self._speech2text = None
        self._vdevice = None
        self._ready = False
        if speech2text is not None:
            speech2text.release()
        if vdevice is not None:
            vdevice.release()


def build_engine(settings: Settings, engine: SpeechEngine | None = None) -> SpeechEngine:
    if engine is not None:
        return engine
    if settings.inference.backend == "mock":
        return MockEngine(model_id=settings.model.id)
    if settings.inference.backend == "hailo":
        return HailoEngine(settings)
    raise EngineError(f"unknown engine backend: {settings.inference.backend}")

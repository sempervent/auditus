"""Prometheus metrics with bounded labels and no speech content."""

from __future__ import annotations

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)


class Metrics:
    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()
        self.model_ready = Gauge(
            "auditus_model_ready",
            "Whether the transcription model is loaded and ready.",
            registry=self.registry,
        )
        self.model_load_duration = Gauge(
            "auditus_model_load_duration_seconds",
            "Seconds spent loading the model at startup.",
            registry=self.registry,
        )
        self.requests_total = Counter(
            "auditus_requests_total",
            "HTTP requests handled by AUDITUS.",
            ["endpoint", "status"],
            registry=self.registry,
        )
        self.request_duration = Histogram(
            "auditus_request_duration_seconds",
            "HTTP request duration in seconds.",
            ["endpoint"],
            registry=self.registry,
        )
        self.inference_duration = Histogram(
            "auditus_inference_duration_seconds",
            "Accelerator inference duration in seconds.",
            registry=self.registry,
        )
        self.audio_duration = Histogram(
            "auditus_audio_duration_seconds",
            "Submitted audio duration in seconds.",
            registry=self.registry,
        )
        self.real_time_factor = Histogram(
            "auditus_real_time_factor",
            "Inference seconds divided by audio seconds.",
            registry=self.registry,
        )
        self.queue_depth = Gauge(
            "auditus_queue_depth",
            "Number of transcription requests waiting or running.",
            registry=self.registry,
        )
        self.errors_total = Counter(
            "auditus_errors_total",
            "AUDITUS errors by bounded category.",
            ["category"],
            registry=self.registry,
        )
        self.model_ready.set(0)
        self.queue_depth.set(0)

    def observe_request(self, endpoint: str, status: int, duration: float) -> None:
        self.requests_total.labels(endpoint=endpoint, status=str(status)).inc()
        self.request_duration.labels(endpoint=endpoint).observe(duration)

    def observe_inference(self, inference_seconds: float, audio_seconds: float) -> None:
        self.inference_duration.observe(inference_seconds)
        self.audio_duration.observe(audio_seconds)
        if audio_seconds > 0:
            self.real_time_factor.observe(inference_seconds / audio_seconds)

    def render(self) -> tuple[bytes, str]:
        return generate_latest(self.registry), CONTENT_TYPE_LATEST

"""FastAPI application for OpenAI-compatible transcription."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, Header, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse, Response

from auditus.audio import AudioError, decode_wav_bytes
from auditus.config import Settings, resolved_token
from auditus.engine import SpeechEngine, build_engine
from auditus.metrics import Metrics
from auditus.worker import InferenceWorker, QueueFullError, WorkerNotReadyError

LOGGER = logging.getLogger("auditus.service")


def _error(status: int, message: str, error_type: str) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"error": {"message": message, "type": error_type}},
    )


def create_app(
    settings: Settings,
    *,
    engine: SpeechEngine | None = None,
    metrics: Metrics | None = None,
) -> FastAPI:
    metrics = metrics or Metrics()
    engine = build_engine(settings, engine)
    worker = InferenceWorker(
        engine,
        max_pending_requests=settings.inference.max_pending_requests,
        metrics=metrics,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None]:
        worker.start()
        loaded = await asyncio.to_thread(
            worker.wait_until_loaded,
            settings.inference.request_timeout_seconds,
        )
        if not loaded:
            LOGGER.error("model failed to become ready: %s", worker.load_error)
        try:
            yield
        finally:
            await asyncio.to_thread(
                worker.shutdown,
                settings.inference.shutdown_timeout_seconds,
            )

    app = FastAPI(title="AUDITUS", version="0.1.0-alpha.1", lifespan=lifespan)
    app.state.settings = settings
    app.state.engine = engine
    app.state.worker = worker
    app.state.metrics = metrics

    @app.exception_handler(RequestValidationError)
    async def validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
        del exc
        metrics.errors_total.labels(category="malformed").inc()
        return _error(400, "malformed request", "malformed_request")

    def require_auth(authorization: str | None) -> JSONResponse | None:
        if not settings.security.require_token:
            return None
        expected = resolved_token(settings)
        if not expected:
            return _error(503, "authentication is required but no token is configured", "auth")
        if not authorization or not authorization.startswith("Bearer "):
            return _error(401, "missing bearer token", "auth")
        provided = authorization.removeprefix("Bearer ").strip()
        if provided != expected:
            return _error(401, "invalid bearer token", "auth")
        return None

    @app.middleware("http")
    async def observe(request: Request, call_next: Callable[..., Any]) -> Response:
        started = time.perf_counter()
        response = await call_next(request)
        duration = time.perf_counter() - started
        endpoint = _endpoint_label(request.url.path)
        metrics.observe_request(endpoint, response.status_code, duration)
        return response

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz() -> Response:
        if worker.ready:
            return JSONResponse({"status": "ready", "model": settings.model.id})
        return JSONResponse(
            status_code=503,
            content={
                "status": "not_ready",
                "detail": worker.load_error or "model is not loaded",
            },
        )

    @app.get("/metrics")
    async def metrics_endpoint() -> Response:
        payload, content_type = metrics.render()
        return Response(content=payload, media_type=content_type)

    @app.get("/v1/models")
    async def models(authorization: Annotated[str | None, Header()] = None) -> Response:
        denied = require_auth(authorization)
        if denied is not None:
            return denied
        return JSONResponse(
            {
                "object": "list",
                "data": [
                    {
                        "id": settings.model.id,
                        "object": "model",
                        "owned_by": "gamehendge",
                    }
                ],
            }
        )

    @app.post("/v1/audio/transcriptions")
    async def transcriptions(
        _request: Request,
        file: Annotated[UploadFile | None, File()] = None,
        model: Annotated[str | None, Form()] = None,
        language: Annotated[str | None, Form()] = None,
        response_format: Annotated[str | None, Form()] = None,
        authorization: Annotated[str | None, Header()] = None,
    ) -> Response:
        started = time.perf_counter()
        denied = require_auth(authorization)
        if denied is not None:
            metrics.errors_total.labels(category="auth").inc()
            return denied
        if file is None:
            metrics.errors_total.labels(category="malformed").inc()
            return _error(400, "missing audio file", "malformed_request")
        if model is not None and model != settings.model.id:
            metrics.errors_total.labels(category="invalid_model").inc()
            return _error(422, f"unsupported model: {model}", "invalid_model")
        selected_language = (language or settings.model.language).strip().lower()
        if len(selected_language) != 2 or not selected_language.isalpha():
            metrics.errors_total.labels(category="invalid_language").inc()
            return _error(422, "language must be an ISO-639-1 code", "invalid_language")
        fmt = (response_format or "json").strip().lower()
        if fmt not in {"json", "text"}:
            metrics.errors_total.labels(category="invalid_format").inc()
            return _error(422, "response_format must be json or text", "invalid_format")
        if not worker.ready:
            metrics.errors_total.labels(category="not_ready").inc()
            return _error(503, worker.load_error or "accelerator unavailable", "not_ready")

        payload = await file.read(settings.audio.max_upload_bytes + 1)
        try:
            decoded = decode_wav_bytes(payload, settings.audio)
        except AudioError as exc:
            metrics.errors_total.labels(category=exc.error_type).inc()
            LOGGER.info(
                "audio rejected",
                extra={
                    "outcome": "rejected",
                    "error_category": exc.error_type,
                    "model": settings.model.id,
                },
            )
            return _error(exc.status_code, str(exc), exc.error_type)

        try:
            future = worker.submit(decoded.samples, selected_language)
        except QueueFullError:
            metrics.errors_total.labels(category="queue_full").inc()
            return _error(429, "inference queue is full", "queue_full")
        except WorkerNotReadyError as exc:
            metrics.errors_total.labels(category="not_ready").inc()
            return _error(503, str(exc), "not_ready")

        try:
            transcript = await asyncio.wait_for(
                asyncio.shield(asyncio.wrap_future(future)),
                timeout=settings.inference.request_timeout_seconds,
            )
        except TimeoutError:
            metrics.errors_total.labels(category="timeout").inc()
            LOGGER.info(
                "transcription timed out",
                extra={
                    "outcome": "timeout",
                    "audio_seconds": decoded.duration_seconds,
                    "model": settings.model.id,
                    "error_category": "timeout",
                },
            )
            return _error(504, "inference deadline exceeded", "timeout")
        except asyncio.CancelledError:
            LOGGER.info(
                "request cancelled; accelerator call continues",
                extra={
                    "outcome": "cancelled",
                    "audio_seconds": decoded.duration_seconds,
                    "model": settings.model.id,
                },
            )
            raise
        except Exception as exc:
            metrics.errors_total.labels(category="inference").inc()
            LOGGER.info(
                "transcription failed",
                extra={
                    "outcome": "error",
                    "audio_seconds": decoded.duration_seconds,
                    "model": settings.model.id,
                    "error_category": "inference",
                },
            )
            return _error(503, f"accelerator inference failed: {exc}", "accelerator")

        metrics.observe_inference(transcript.inference_seconds, decoded.duration_seconds)
        duration = time.perf_counter() - started
        LOGGER.info(
            "transcription complete",
            extra={
                "outcome": "ok",
                "request_seconds": duration,
                "audio_seconds": decoded.duration_seconds,
                "model": settings.model.id,
            },
        )
        if settings.logging.include_transcripts:
            LOGGER.debug("transcript retained in debug log by explicit configuration")
        if fmt == "text":
            return PlainTextResponse(transcript.text)
        body: dict[str, Any] = {"text": transcript.text}
        return JSONResponse(body)

    return app


def _endpoint_label(path: str) -> str:
    known = {
        "/healthz",
        "/readyz",
        "/metrics",
        "/v1/models",
        "/v1/audio/transcriptions",
    }
    if path in known:
        return path
    return "other"

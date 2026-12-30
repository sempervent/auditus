from __future__ import annotations

import time

from fastapi.testclient import TestClient

from auditus.config import settings_for_tests
from auditus.engine import MockEngine
from auditus.service import create_app
from tests.conftest import wav_bytes


def test_health_ready_models_metrics(client: TestClient) -> None:
    health = client.get("/healthz")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    ready = client.get("/readyz")
    assert ready.status_code == 200
    models = client.get("/v1/models")
    assert models.status_code == 200
    body = models.json()
    assert body["object"] == "list"
    assert body["data"][0]["id"] == "whisper-base"
    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert "auditus_model_ready" in metrics.text
    assert "auditus_requests_total" in metrics.text


def test_transcribe_json_and_text(client: TestClient, mock_engine: MockEngine) -> None:
    wav = wav_bytes(0.3)
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("utterance.wav", wav, "audio/wav")},
        data={"model": "whisper-base", "language": "en"},
    )
    assert response.status_code == 200
    assert response.json()["text"] == mock_engine.text
    text = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("utterance.wav", wav, "application/octet-stream")},
        data={"model": "whisper-base", "response_format": "text"},
    )
    assert text.status_code == 200
    assert text.text == mock_engine.text
    assert mock_engine.load_calls == 1
    assert mock_engine.transcribe_calls == 2


def test_filename_and_mime_are_ignored(client: TestClient) -> None:
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("notes.txt", wav_bytes(0.2), "text/plain")},
        data={"model": "whisper-base"},
    )
    assert response.status_code == 200


def test_malformed_wav(client: TestClient) -> None:
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("utterance.wav", b"nope", "audio/wav")},
        data={"model": "whisper-base"},
    )
    assert response.status_code == 400


def test_empty_audio(client: TestClient) -> None:
    from auditus.audio import write_wav_bytes

    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("empty.wav", write_wav_bytes(b""), "audio/wav")},
        data={"model": "whisper-base"},
    )
    assert response.status_code == 422


def test_unsupported_format(client: TestClient) -> None:
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("utterance.wav", wav_bytes(0.2, sample_rate=8000), "audio/wav")},
        data={"model": "whisper-base"},
    )
    assert response.status_code == 415


def test_oversized_upload() -> None:
    settings = settings_for_tests(audio={"max_upload_bytes": 128})
    engine = MockEngine()
    with TestClient(create_app(settings, engine=engine)) as client:
        response = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("utterance.wav", wav_bytes(0.3), "audio/wav")},
            data={"model": "whisper-base"},
        )
    assert response.status_code == 413


def test_unknown_model(client: TestClient) -> None:
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("utterance.wav", wav_bytes(0.2), "audio/wav")},
        data={"model": "whisper-large"},
    )
    assert response.status_code == 422


def test_invalid_language_and_format(client: TestClient) -> None:
    wav = wav_bytes(0.2)
    language = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("utterance.wav", wav, "audio/wav")},
        data={"model": "whisper-base", "language": "english"},
    )
    fmt = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("utterance.wav", wav, "audio/wav")},
        data={"model": "whisper-base", "response_format": "srt"},
    )
    assert language.status_code == 422
    assert fmt.status_code == 422


def test_missing_file(client: TestClient) -> None:
    response = client.post("/v1/audio/transcriptions", data={"model": "whisper-base"})
    assert response.status_code == 400


def test_authentication_required() -> None:
    settings = settings_for_tests(
        security={"require_token": True, "token": "test-token"},
    )
    engine = MockEngine()
    with TestClient(create_app(settings, engine=engine)) as client:
        denied = client.get("/v1/models")
        assert denied.status_code == 401
        wrong = client.get("/v1/models", headers={"Authorization": "Bearer nope"})
        assert wrong.status_code == 401
        ok = client.get("/v1/models", headers={"Authorization": "Bearer test-token"})
        assert ok.status_code == 200
        health = client.get("/healthz")
        assert health.status_code == 200


def test_startup_failure_readiness() -> None:
    settings = settings_for_tests()
    engine = MockEngine(fail_load=True)
    with TestClient(create_app(settings, engine=engine)) as client:
        assert client.get("/healthz").status_code == 200
        ready = client.get("/readyz")
        assert ready.status_code == 503
        response = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("utterance.wav", wav_bytes(0.2), "audio/wav")},
            data={"model": "whisper-base"},
        )
        assert response.status_code == 503


def test_inference_failure() -> None:
    settings = settings_for_tests()
    engine = MockEngine(fail_infer=True)
    with TestClient(create_app(settings, engine=engine)) as client:
        response = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("utterance.wav", wav_bytes(0.2), "audio/wav")},
            data={"model": "whisper-base"},
        )
        assert response.status_code == 503


def test_timeout() -> None:
    settings = settings_for_tests(inference={"backend": "mock", "request_timeout_seconds": 0.1})
    engine = MockEngine(infer_delay_seconds=0.4)
    with TestClient(create_app(settings, engine=engine)) as client:
        response = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("utterance.wav", wav_bytes(0.2), "audio/wav")},
            data={"model": "whisper-base"},
        )
        assert response.status_code == 504
        time.sleep(0.5)
        assert engine.transcribe_calls == 1


def test_queue_limit() -> None:
    settings = settings_for_tests(
        inference={"backend": "mock", "max_pending_requests": 1, "request_timeout_seconds": 5}
    )
    engine = MockEngine(infer_delay_seconds=0.4)
    app = create_app(settings, engine=engine)
    with TestClient(app) as client:
        worker = app.state.worker
        wav = wav_bytes(0.2)
        first = worker.submit(
            __import__("numpy").zeros(1600, dtype="float32"),
            "en",
        )
        time.sleep(0.05)
        second = worker.submit(
            __import__("numpy").zeros(1600, dtype="float32"),
            "en",
        )
        response = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("utterance.wav", wav, "audio/wav")},
            data={"model": "whisper-base"},
        )
        assert response.status_code == 429
        first.result(timeout=2)
        second.result(timeout=2)


def test_metrics_do_not_include_transcript(client: TestClient, mock_engine: MockEngine) -> None:
    client.post(
        "/v1/audio/transcriptions",
        files={"file": ("secret-name.wav", wav_bytes(0.2), "audio/wav")},
        data={"model": "whisper-base"},
    )
    metrics = client.get("/metrics").text
    assert mock_engine.text not in metrics
    assert "secret-name.wav" not in metrics


def test_graceful_shutdown_releases_engine() -> None:
    settings = settings_for_tests()
    engine = MockEngine()
    with TestClient(create_app(settings, engine=engine)) as client:
        assert client.get("/readyz").status_code == 200
    assert engine.release_calls == 1
    assert engine.ready is False


def test_model_stays_loaded_between_requests(client: TestClient, mock_engine: MockEngine) -> None:
    wav = wav_bytes(0.2)
    for _ in range(3):
        response = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("utterance.wav", wav, "audio/wav")},
            data={"model": "whisper-base"},
        )
        assert response.status_code == 200
    assert mock_engine.load_calls == 1

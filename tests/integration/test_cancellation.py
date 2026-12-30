from __future__ import annotations

import asyncio

import httpx

from auditus.config import settings_for_tests
from auditus.engine import MockEngine
from auditus.service import create_app
from tests.conftest import wav_bytes


def test_cancelled_request_does_not_release_engine() -> None:
    async def _run() -> None:
        settings = settings_for_tests(inference={"backend": "mock", "request_timeout_seconds": 5})
        engine = MockEngine(infer_delay_seconds=0.4)
        app = create_app(settings, engine=engine)
        transport = httpx.ASGITransport(app=app)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                task = asyncio.create_task(
                    client.post(
                        "/v1/audio/transcriptions",
                        files={"file": ("utterance.wav", wav_bytes(0.2), "audio/wav")},
                        data={"model": "whisper-base"},
                    )
                )
                await asyncio.sleep(0.05)
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
                await asyncio.sleep(0.5)
                ready = await client.get("/readyz")
                assert ready.status_code == 200
                assert engine.release_calls == 0
                assert engine.ready is True
                assert engine.transcribe_calls == 1

    asyncio.run(_run())

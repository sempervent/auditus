from __future__ import annotations

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from auditus.audio import AudioError, UnsupportedAudioError, decode_wav_bytes, write_wav_bytes
from auditus.cli import main
from auditus.config import (
    AudioConfig,
    ConfigurationError,
    InferenceConfig,
    ModelConfig,
    ServerConfig,
    Settings,
    load_settings,
    redacted_dict,
    resolve_config_path,
    resolved_token,
    settings_for_tests,
)
from auditus.engine import EngineError, HailoEngine, MockEngine, build_engine
from auditus.metrics import Metrics
from auditus.service import create_app
from auditus.worker import InferenceWorker
from tests.conftest import wav_bytes


def test_config_validators() -> None:
    with pytest.raises(ValidationError):
        ServerConfig(port=0)
    with pytest.raises(ValidationError):
        ModelConfig(language="e")
    with pytest.raises(ValidationError):
        AudioConfig(sample_rate=0)
    with pytest.raises(ValidationError):
        AudioConfig(max_duration_seconds=0)
    with pytest.raises(ValidationError):
        InferenceConfig(max_pending_requests=0)
    with pytest.raises(ValidationError):
        InferenceConfig(request_timeout_seconds=0)
    with pytest.raises(ValidationError):
        InferenceConfig(native_timeout_ms=0)


def test_unauthenticated_lan_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings.model_validate(
            {
                "server": {"host": "192.0.2.10"},
                "security": {
                    "require_token": False,
                    "allow_unauthenticated_localhost": False,
                },
            }
        )


def test_env_coercion_and_token(tmp_path: Path) -> None:
    config = tmp_path / "auditus.toml"
    config.write_text(
        """
[server]
host = "127.0.0.1"

[inference]
backend = "mock"

[security]
require_token = false
""",
        encoding="utf-8",
    )
    settings = load_settings(
        config_path=config,
        environ={
            "AUDITUS_LOGGING__INCLUDE_TRANSCRIPTS": "true",
            "AUDITUS_PRIVACY__DIAGNOSTIC_DIR": "none",
            "AUDITUS_AUDIO__MAX_DURATION_SECONDS": "12.5",
            "AUDITUS_SERVER__PORT": "8010",
        },
    )
    assert settings.logging.include_transcripts is True
    assert settings.server.port == 8010
    settings_ok = load_settings(
        config_path=config,
        environ={"AUDITUS_TOKEN": "abc", "AUDITUS_SECURITY__REQUIRE_TOKEN": "true"},
        cli_overrides={"server": {"port": 8011}},
    )
    assert settings_ok.server.port == 8011
    assert resolved_token(settings_ok) == "abc"


def test_missing_token_file(tmp_path: Path) -> None:
    settings = settings_for_tests(
        security={"require_token": True, "token_file": str(tmp_path / "missing")}
    )
    with pytest.raises(ConfigurationError):
        resolved_token(settings)


def test_resolve_config_from_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = tmp_path / "from-env.toml"
    config.write_text("[server]\nhost='127.0.0.1'\n", encoding="utf-8")
    monkeypatch.setenv("AUDITUS_CONFIG", str(config))
    assert resolve_config_path() == config


def test_redacted_without_token() -> None:
    payload = redacted_dict(settings_for_tests())
    assert payload["security"]["token"] is None


def test_toml_root_must_be_table(tmp_path: Path) -> None:
    path = tmp_path / "list.toml"
    path.write_text("just a string", encoding="utf-8")
    # tomllib requires a table at root; a bare string is invalid TOML.
    with pytest.raises(ConfigurationError):
        load_settings(config_path=path, environ={})


def test_audio_conversion_rejects_width_3() -> None:
    payload = write_wav_bytes(b"\x00\x00\x00" * 16, sample_width=3)
    with pytest.raises(UnsupportedAudioError):
        decode_wav_bytes(payload, AudioConfig(allow_conversion=True))


def test_mock_load_delay() -> None:
    engine = MockEngine(load_delay_seconds=0.01)
    assert engine.load() == 0.01


def test_build_engine_unknown_backend() -> None:
    settings = settings_for_tests()
    object.__setattr__(settings.inference, "backend", "other")
    with pytest.raises(EngineError):
        build_engine(settings)


def test_hailo_engine_with_fakes(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeVDevice:
        @staticmethod
        def create_params() -> object:
            return object()

        def __init__(self, params: object) -> None:
            self.params = params
            self.released = False

        def release(self) -> None:
            self.released = True

    class FakeSpeech2Text:
        def __init__(self, vdevice: object, path: str) -> None:
            self.vdevice = vdevice
            self.path = path

        def generate_all_text(self, **kwargs: object) -> str:
            return " hailo fake "

        def release(self) -> None:
            return None

    fake_platform = SimpleNamespace(VDevice=FakeVDevice)
    fake_genai = SimpleNamespace(
        Speech2Text=FakeSpeech2Text,
        Speech2TextTask=SimpleNamespace(TRANSCRIBE="transcribe"),
    )
    monkeypatch.setitem(sys.modules, "hailo_platform", fake_platform)
    monkeypatch.setitem(sys.modules, "hailo_platform.genai", fake_genai)
    engine = HailoEngine(settings_for_tests(inference={"backend": "hailo"}))
    engine.load()
    result = engine.transcribe(np.zeros(16, dtype=np.float32), "en")
    assert "hailo fake" in result.text
    engine.release()
    assert engine.ready is False


def test_hailo_engine_load_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeVDevice:
        released = False

        @staticmethod
        def create_params() -> object:
            return object()

        def __init__(self, params: object) -> None:
            self.params = params

        def release(self) -> None:
            FakeVDevice.released = True

    class Boom:
        def __init__(self, vdevice: object, path: str) -> None:
            raise RuntimeError("no hef")

    monkeypatch.setitem(sys.modules, "hailo_platform", SimpleNamespace(VDevice=FakeVDevice))
    monkeypatch.setitem(
        sys.modules,
        "hailo_platform.genai",
        SimpleNamespace(Speech2Text=Boom, Speech2TextTask=SimpleNamespace(TRANSCRIBE=0)),
    )
    engine = HailoEngine(settings_for_tests(inference={"backend": "hailo"}))
    with pytest.raises(RuntimeError):
        engine.load()
    assert FakeVDevice.released is True


def test_hailo_transcribe_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeVDevice:
        @staticmethod
        def create_params() -> object:
            return object()

        def __init__(self, params: object) -> None:
            return None

        def release(self) -> None:
            return None

    class FakeSpeech2Text:
        def __init__(self, vdevice: object, path: str) -> None:
            return None

        def generate_all_text(self, **kwargs: object) -> str:
            raise RuntimeError("accel")

        def release(self) -> None:
            return None

    monkeypatch.setitem(sys.modules, "hailo_platform", SimpleNamespace(VDevice=FakeVDevice))
    monkeypatch.setitem(
        sys.modules,
        "hailo_platform.genai",
        SimpleNamespace(
            Speech2Text=FakeSpeech2Text,
            Speech2TextTask=SimpleNamespace(TRANSCRIBE=0),
        ),
    )
    engine = HailoEngine(settings_for_tests(inference={"backend": "hailo"}))
    engine.load()
    with pytest.raises(EngineError):
        engine.transcribe(np.zeros(8, dtype=np.float32), "en")
    engine.release()


def test_worker_start_twice_and_shutdown_unstarted() -> None:
    worker = InferenceWorker(MockEngine(), max_pending_requests=1, metrics=Metrics())
    worker.shutdown(0.1)
    worker.start()
    worker.start()
    assert worker.wait_until_loaded(2)
    worker.shutdown(2)


def test_cli_host_port_and_serve(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = tmp_path / "auditus.toml"
    config.write_text(
        """
[server]
host = "127.0.0.1"
port = 8001

[inference]
backend = "mock"

[security]
require_token = false
""",
        encoding="utf-8",
    )
    called: dict[str, object] = {}

    def fake_run(*args: object, **kwargs: object) -> None:
        called["port"] = kwargs["port"]

    monkeypatch.setattr("uvicorn.run", fake_run)
    assert main(["--config", str(config), "serve", "--host", "127.0.0.1", "--port", "8012"]) == 0
    assert called["port"] == 8012


def test_main_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = tmp_path / "auditus.toml"
    config.write_text(
        """
[server]
host = "127.0.0.1"

[inference]
backend = "mock"

[security]
require_token = false
""",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["auditus", "--config", str(config), "check-config"],
    )
    runpy.run_module("auditus.__main__", run_name="__main__")


def test_include_transcripts_and_unknown_route() -> None:
    settings = settings_for_tests(logging={"include_transcripts": True})
    engine = MockEngine()
    with TestClient(create_app(settings, engine=engine)) as client:
        response = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("utterance.wav", wav_bytes(0.2), "audio/wav")},
            data={"model": "whisper-base"},
        )
        assert response.status_code == 200
        missing = client.get("/no-such-route")
        assert missing.status_code == 404


def test_auth_without_configured_token() -> None:
    settings = settings_for_tests(security={"require_token": True})
    engine = MockEngine()
    with TestClient(create_app(settings, engine=engine)) as client:
        response = client.get("/v1/models")
        assert response.status_code == 503


def test_metrics_zero_audio_rtf() -> None:
    metrics = Metrics()
    metrics.observe_inference(0.1, 0.0)
    payload, _ = metrics.render()
    assert b"auditus_inference_duration_seconds" in payload


def test_empty_converted_audio() -> None:
    with pytest.raises((AudioError, UnsupportedAudioError)):
        decode_wav_bytes(write_wav_bytes(b""), AudioConfig(allow_conversion=True))

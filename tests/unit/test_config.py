from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from auditus.config import (
    ConfigurationError,
    Settings,
    load_settings,
    redacted_dict,
    resolved_token,
    settings_for_tests,
)


def test_defaults_bind_localhost() -> None:
    settings = Settings.model_validate({})
    assert settings.server.host == "127.0.0.1"
    assert settings.inference.backend == "hailo"
    assert settings.security.require_token is True


def test_lan_defaults_require_token() -> None:
    with pytest.raises(ValidationError):
        Settings.model_validate({"server": {"host": "192.0.2.10"}})


def test_localhost_unauthenticated_allowed() -> None:
    settings = settings_for_tests()
    assert settings.inference.backend == "mock"
    assert settings.security.require_token is False


def test_load_toml_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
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
    monkeypatch.setenv("AUDITUS_SERVER__PORT", "8010")
    settings = load_settings(config_path=config, environ={"AUDITUS_SERVER__PORT": "8010"})
    assert settings.server.port == 8010
    assert settings.inference.backend == "mock"


def test_token_from_file(tmp_path: Path) -> None:
    token_file = tmp_path / "token"
    token_file.write_text("secret-token\n", encoding="utf-8")
    config = tmp_path / "auditus.toml"
    config.write_text(
        f"""
[server]
host = "192.0.2.10"
port = 8001

[inference]
backend = "mock"

[security]
require_token = true
token_file = "{token_file}"
""",
        encoding="utf-8",
    )
    settings = load_settings(config_path=config, environ={})
    assert resolved_token(settings) == "secret-token"
    redacted = redacted_dict(settings)
    assert redacted["security"]["token"] == "***"


def test_missing_config_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError):
        load_settings(config_path=tmp_path / "missing.toml", environ={})


def test_invalid_toml(tmp_path: Path) -> None:
    path = tmp_path / "bad.toml"
    path.write_text("[[[", encoding="utf-8")
    with pytest.raises(ConfigurationError):
        load_settings(config_path=path, environ={})


def test_lan_requires_token(tmp_path: Path) -> None:
    config = tmp_path / "auditus.toml"
    config.write_text(
        """
[server]
host = "192.0.2.10"
port = 8001

[security]
require_token = true
""",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError):
        load_settings(config_path=config, environ={})


def test_invalid_language() -> None:
    with pytest.raises(ValidationError):
        Settings.model_validate(
            {
                "server": {"host": "127.0.0.1"},
                "model": {"language": "english"},
                "security": {"require_token": False},
            }
        )

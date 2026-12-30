"""Typed configuration with TOML files and environment overrides."""

from __future__ import annotations

import os
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

EngineName = Literal["hailo", "mock"]
ResponseFormat = Literal["json", "text"]


class ConfigurationError(ValueError):
    """Raised when configuration cannot be loaded or is unsafe."""


class ServerConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8001

    @field_validator("port")
    @classmethod
    def _port(cls, value: int) -> int:
        if not 1 <= value <= 65535:
            raise ValueError("server.port must be between 1 and 65535")
        return value


class ModelConfig(BaseModel):
    id: str = "whisper-base"
    path: str = "/usr/local/hailo/resources/models/hailo10h/Whisper-Base.hef"
    language: str = "en"

    @field_validator("language")
    @classmethod
    def _language(cls, value: str) -> str:
        language = value.strip().lower()
        if len(language) != 2 or not language.isalpha():
            raise ValueError("model.language must be an ISO-639-1 code")
        return language


class AudioConfig(BaseModel):
    sample_rate: int = 16000
    channels: int = 1
    sample_width: int = 2
    max_duration_seconds: float = 30.0
    max_upload_bytes: int = 2_097_152
    allow_conversion: bool = False

    @field_validator("sample_rate", "channels", "sample_width", "max_upload_bytes")
    @classmethod
    def _positive_int(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("audio numeric limits must be positive")
        return value

    @field_validator("max_duration_seconds")
    @classmethod
    def _duration(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("audio.max_duration_seconds must be positive")
        return value


class InferenceConfig(BaseModel):
    backend: EngineName = "hailo"
    max_pending_requests: int = 2
    request_timeout_seconds: float = 60.0
    native_timeout_ms: int = 60000
    shutdown_timeout_seconds: float = 70.0

    @field_validator("max_pending_requests")
    @classmethod
    def _pending(cls, value: int) -> int:
        if value < 1:
            raise ValueError("inference.max_pending_requests must be at least 1")
        return value

    @field_validator("request_timeout_seconds", "shutdown_timeout_seconds")
    @classmethod
    def _timeout(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("inference timeouts must be positive")
        return value

    @field_validator("native_timeout_ms")
    @classmethod
    def _native_timeout(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("inference.native_timeout_ms must be positive")
        return value


class PrivacyConfig(BaseModel):
    retain_audio: bool = False
    retain_transcripts: bool = False
    diagnostic_dir: str | None = None


class SecurityConfig(BaseModel):
    require_token: bool = True
    token: str | None = None
    token_file: str | None = None
    allow_unauthenticated_localhost: bool = True


class LoggingConfig(BaseModel):
    level: str = "INFO"
    include_transcripts: bool = False


class Settings(BaseSettings):
    """Root settings object."""

    model_config = SettingsConfigDict(
        env_prefix="AUDITUS_",
        env_nested_delimiter="__",
        extra="ignore",
        nested_model_default_partial_update=True,
    )

    server: ServerConfig = Field(default_factory=ServerConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    privacy: PrivacyConfig = Field(default_factory=PrivacyConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    config_path: str | None = None

    @model_validator(mode="after")
    def _security_policy(self) -> Settings:
        localhost = self.server.host in {"127.0.0.1", "::1", "localhost"}
        if (
            not self.security.require_token
            and not localhost
            and not self.security.allow_unauthenticated_localhost
        ):
            raise ValueError(
                "unauthenticated bind is limited to localhost unless "
                "security.allow_unauthenticated_localhost is true"
            )
        if self.security.require_token and not localhost:
            token = resolved_token(self)
            if not token:
                raise ValueError(
                    "LAN bind requires a token from AUDITUS_TOKEN, "
                    "security.token, or security.token_file"
                )
        return self


SECRET_KEYS = {"token"}


def resolved_token(settings: Settings) -> str | None:
    if settings.security.token:
        return settings.security.token
    env_token = os.environ.get("AUDITUS_TOKEN")
    if env_token:
        return env_token.strip() or None
    if settings.security.token_file:
        path = Path(settings.security.token_file)
        if not path.is_file():
            raise ConfigurationError(f"token file not found: {path}")
        text = path.read_text(encoding="utf-8").strip()
        return text or None
    return None


def redacted_dict(settings: Settings) -> dict[str, Any]:
    payload = settings.model_dump()
    security = payload.get("security")
    if isinstance(security, dict) and security.get("token"):
        security["token"] = "***"
    return payload


def _deep_merge(base: dict[str, Any], overlay: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in overlay.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_toml(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as handle:
            data = tomllib.load(handle)
    except FileNotFoundError as exc:
        raise ConfigurationError(f"configuration file not found: {path}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigurationError(f"invalid TOML in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigurationError(f"configuration root must be a table: {path}")
    return data


def _coerce_env_value(raw: str) -> Any:
    lowered = raw.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered in {"none", "null"}:
        return None
    try:
        if raw.isdigit() or (raw.startswith("-") and raw[1:].isdigit()):
            return int(raw)
        return float(raw)
    except ValueError:
        return raw


def _env_overrides(environ: Mapping[str, str]) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    prefix = "AUDITUS_"
    reserved = {"AUDITUS_CONFIG", "AUDITUS_TOKEN", "AUDITUS_HARDWARE_TESTS"}
    for key, raw in environ.items():
        if not key.startswith(prefix) or key in reserved:
            continue
        path = key[len(prefix) :].lower().split("__")
        cursor: dict[str, Any] = overrides
        for part in path[:-1]:
            next_cursor = cursor.setdefault(part, {})
            if not isinstance(next_cursor, dict):
                raise ConfigurationError(f"conflicting environment override for {key}")
            cursor = next_cursor
        cursor[path[-1]] = _coerce_env_value(raw)
    return overrides


def default_config_candidates() -> list[Path]:
    env_path = os.environ.get("AUDITUS_CONFIG")
    candidates: list[Path] = []
    if env_path:
        candidates.append(Path(env_path))
    candidates.extend(
        [
            Path("config/auditus.toml"),
            Path("/etc/auditus/auditus.toml"),
        ]
    )
    return candidates


def resolve_config_path(explicit: str | Path | None = None) -> Path | None:
    if explicit:
        return Path(explicit)
    for candidate in default_config_candidates():
        if candidate.is_file():
            return candidate
    return None


def load_settings(
    *,
    config_path: str | Path | None = None,
    cli_overrides: Mapping[str, Any] | None = None,
    environ: Mapping[str, str] | None = None,
) -> Settings:
    env = environ if environ is not None else os.environ
    data: dict[str, Any] = {}
    resolved = resolve_config_path(config_path)
    if config_path is not None and resolved is not None and not resolved.is_file():
        raise ConfigurationError(f"configuration file not found: {resolved}")
    if resolved is not None:
        data = _deep_merge(data, _load_toml(resolved))
        data["config_path"] = str(resolved)
    data = _deep_merge(data, _env_overrides(env))
    if cli_overrides:
        data = _deep_merge(data, dict(cli_overrides))
    security = dict(data.get("security") or {})
    if not security.get("token"):
        env_token = env.get("AUDITUS_TOKEN")
        if env_token:
            security["token"] = env_token.strip()
        elif security.get("token_file"):
            token_path = Path(str(security["token_file"]))
            if token_path.is_file():
                security["token"] = token_path.read_text(encoding="utf-8").strip()
        data["security"] = security
    try:
        settings = Settings.model_validate(data)
    except Exception as exc:
        raise ConfigurationError(str(exc)) from exc
    return settings


def settings_for_tests(**overrides: Any) -> Settings:
    """Return settings suitable for automated tests with the mock engine."""

    data: dict[str, Any] = {
        "server": {"host": "127.0.0.1", "port": 8001},
        "inference": {"backend": "mock"},
        "security": {"require_token": False, "allow_unauthenticated_localhost": True},
    }
    data = _deep_merge(data, overrides)
    return Settings.model_validate(data)

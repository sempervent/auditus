"""Command-line interface for AUDITUS."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from auditus.config import ConfigurationError, load_settings, redacted_dict


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="auditus",
        description="Hailo-accelerated Whisper transcription service.",
    )
    parser.add_argument("--config", help="Path to a TOML configuration file")
    parser.add_argument("--log-level", default=None)
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="Run the HTTP transcription service")
    serve.add_argument("--host", help="Override bind address")
    serve.add_argument("--port", type=int, help="Override bind port")

    transcribe = sub.add_parser("transcribe", help="Transcribe a WAV file locally")
    transcribe.add_argument("wav", type=Path)
    transcribe.add_argument("--language", default=None)

    sub.add_parser("check-config", help="Load configuration and print a redacted summary")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    overrides: dict[str, object] = {}
    if getattr(args, "host", None):
        overrides.setdefault("server", {})
        assert isinstance(overrides["server"], dict)
        overrides["server"]["host"] = args.host
    if getattr(args, "port", None):
        overrides.setdefault("server", {})
        assert isinstance(overrides["server"], dict)
        overrides["server"]["port"] = args.port
    try:
        settings = load_settings(config_path=args.config, cli_overrides=overrides or None)
    except ConfigurationError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2

    level = args.log_level or settings.logging.level
    logging.basicConfig(
        level=getattr(logging, str(level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    if args.command == "check-config":
        print(redacted_dict(settings))
        return 0
    if args.command == "serve":
        return cmd_serve(settings)
    if args.command == "transcribe":
        return cmd_transcribe(settings, args.wav, args.language)
    print(f"unknown command: {args.command}", file=sys.stderr)
    return 2


def cmd_serve(settings: object) -> int:
    import uvicorn

    from auditus.config import Settings
    from auditus.service import create_app

    assert isinstance(settings, Settings)
    app = create_app(settings)
    uvicorn.run(
        app,
        host=settings.server.host,
        port=settings.server.port,
        workers=1,
        log_level=settings.logging.level.lower(),
        timeout_graceful_shutdown=int(settings.inference.shutdown_timeout_seconds),
    )
    return 0


def cmd_transcribe(settings: object, wav_path: Path, language: str | None) -> int:
    from auditus.audio import decode_wav_bytes
    from auditus.config import Settings
    from auditus.engine import build_engine

    assert isinstance(settings, Settings)
    payload = wav_path.read_bytes()
    decoded = decode_wav_bytes(payload, settings.audio)
    engine = build_engine(settings)
    try:
        engine.load()
        result = engine.transcribe(decoded.samples, language or settings.model.language)
        print(result.text)
        return 0
    finally:
        engine.release()

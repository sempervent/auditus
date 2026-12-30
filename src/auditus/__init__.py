"""AUDITUS: Hailo-accelerated Whisper transcription service."""

from __future__ import annotations

__version__ = "0.1.0-alpha.1"


def main() -> None:
    from auditus.cli import main as cli_main

    cli_main()

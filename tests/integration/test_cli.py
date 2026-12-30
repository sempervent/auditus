from __future__ import annotations

from pathlib import Path

from auditus.cli import main


def test_cli_check_config(tmp_path: Path) -> None:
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
    assert main(["--config", str(config), "check-config"]) == 0


def test_cli_bad_config(tmp_path: Path) -> None:
    assert main(["--config", str(tmp_path / "missing.toml"), "check-config"]) == 2


def test_cli_transcribe_mock(tmp_path: Path) -> None:
    from tests.conftest import wav_bytes

    wav = tmp_path / "clip.wav"
    wav.write_bytes(wav_bytes(0.2))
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
    assert main(["--config", str(config), "transcribe", str(wav)]) == 0

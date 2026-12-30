# AGENTS.md

## Project

AUDITUS is the Gamehendge speech recognition service. It runs HailoRT 5.1.1
Whisper inference on the physical Hailo-10H and serves Mockingbird over HTTP.

## Rules

- Use `/usr/bin/python3` 3.13 and the existing uv environment with
  `--system-site-packages`.
- Import Hailo bindings from the Debian packages. Do not install HailoRT
  through pip.
- Production default engine is `hailo`. The mock engine is for tests only
  and must be selected explicitly.
- Do not silently fall back to CPU Whisper or mock transcription.
- Load the model once at startup on a dedicated worker thread.
- Keep one Uvicorn worker process.
- Do not retain uploaded audio or transcripts by default.
- Do not log speech content by default.
- Do not modify Netplan, DNS, the kernel, Hailo firmware, or HailoRT.
- Do not invoke sudo or install the systemd unit without operator approval.
- Hardware tests are marked `hardware` and excluded from default pytest.
- Do not run hardware tests while a deployed service owns the accelerator.

## Commands

```bash
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run ty check
uv run pytest --cov=auditus --cov-branch --cov-report=term-missing --cov-report=json
uv run python scripts/check_coverage.py coverage.json
uv run python scripts/check_docs.py
```

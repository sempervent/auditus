#!/usr/bin/env python3
"""Validate that required AUDITUS documentation is present."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

REQUIRED_FILES = (
    "README.md",
    "CHANGELOG.md",
    "docs/hailort-5.1.1.md",
    "docs/benchmarks/primus-auditus.md",
    "docs/mockingbird.md",
    "docs/operations.md",
    "config/auditus.example.toml",
    "deploy/systemd/auditus.service",
)

README_MARKERS = (
    "Hailo-10H",
    "HailoRT 5.1.1",
    "system-site-packages",
    "Whisper-Base.hef",
    "7fa469e68e31b5c4a3a02da54c5e3f05bdfab36a67bc959911a2e78d149000a1",
    "GET /healthz",
    "GET /readyz",
    "GET /metrics",
    "GET /v1/models",
    "POST /v1/audio/transcriptions",
    "PCM float32",
    "PCM signed 16-bit",
    "bearer",
    "TLS",
    "mock",
)


def main() -> int:
    missing = [path for path in REQUIRED_FILES if not (ROOT / path).is_file()]
    if missing:
        print("missing documentation files:", ", ".join(missing), file=sys.stderr)
        return 1
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    absent = [marker for marker in README_MARKERS if marker not in readme]
    if absent:
        print("README is missing required topics:", ", ".join(absent), file=sys.stderr)
        return 1
    print("documentation validation passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

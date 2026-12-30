# AUDITUS

Persistent Hailo-10H Whisper speech recognition service for Gamehendge.

AUDITUS loads `Whisper-Base.hef` once on the physical Hailo accelerator and
exposes an OpenAI-compatible transcription API for Mockingbird.

Production inference uses the installed HailoRT 5.1.1 `Speech2Text` bindings.
The mock engine is available only when it is selected explicitly. There is no
CPU Whisper fallback, and production inference never silently falls back to
mock transcription.

## Purpose

AUDITUS is the Gamehendge speech-to-text appliance service. It keeps the
compiled Whisper model resident on the Hailo-10H, accepts WAV uploads over
HTTP, and returns native transcripts without rewriting recognition errors.

## Supported hardware

- Raspberry Pi 5
- Hailo-10H
- HailoRT 5.1.1
- Firmware 5.1.1
- Debian 13 Trixie ARM64
- Python 3.13

The verified native API is documented in `docs/hailort-5.1.1.md`.

## Requirements

- HailoRT 5.1.1 system packages, including the Debian `hailo_platform`
  Python bindings
- Python 3.13
- `uv`
- Model artifact: `/usr/local/hailo/resources/models/hailo10h/Whisper-Base.hef`

The HEF is an externally installed model artifact. Do not copy it into this
repository.

Expected SHA256:

```
7fa469e68e31b5c4a3a02da54c5e3f05bdfab36a67bc959911a2e78d149000a1
```

The virtual environment must include system site packages so the Debian
bindings remain visible:

```bash
uv venv --python /usr/bin/python3 --system-site-packages
uv sync --locked
```

Do not install HailoRT through pip. GitHub-hosted CI does not install HailoRT
and runs against the mock engine only.

## Installation

```bash
git clone git@github.com:sempervent/auditus.git
cd auditus
uv venv --python /usr/bin/python3 --system-site-packages
uv sync --locked
```

Confirm the model checksum before serving:

```bash
sha256sum /usr/local/hailo/resources/models/hailo10h/Whisper-Base.hef
```

## Configuration

Copy `config/auditus.example.toml` and set the bind address, model path, and
token source for the target host. Defaults bind `127.0.0.1:8001`.

Configuration is loaded from, in order:

1. `--config`
2. `AUDITUS_CONFIG`
3. `config/auditus.toml`
4. `/etc/auditus/auditus.toml`

Environment overrides use the `AUDITUS_` prefix and `__` nested delimiter,
for example `AUDITUS_SERVER__PORT=8001`.

The production engine default is `hailo`. Tests select `backend = "mock"`
explicitly.

## Authentication

LAN and other non-localhost binds require a bearer token from `AUDITUS_TOKEN`,
`security.token`, or `security.token_file`. Localhost may allow
unauthenticated requests when `allow_unauthenticated_localhost` is true.

```bash
curl -fsS http://127.0.0.1:8001/v1/audio/transcriptions \
  -H "Authorization: Bearer $(cat /path/to/token)" \
  -F "file=@tests/fixtures/reference.wav" \
  -F "model=whisper-base" \
  -F "language=en"
```

HTTP bearer authentication does not provide transport encryption. Use TLS or
a protected network when confidentiality is required.

## API endpoints

The OpenAI-compatible surface is:

- GET /healthz
- GET /readyz
- GET /metrics
- GET /v1/models
- POST /v1/audio/transcriptions

| Method | Path | Auth | Purpose |
| --- | --- | --- | --- |
| GET | `/healthz` | no | Process liveness |
| GET | `/readyz` | no | Model readiness |
| GET | `/metrics` | no | Prometheus metrics |
| GET | `/v1/models` | bearer when required | OpenAI-compatible model list |
| POST | `/v1/audio/transcriptions` | bearer when required | Transcribe an uploaded WAV |

`POST /v1/audio/transcriptions` accepts multipart fields `file`, `model`,
`language`, and `response_format` (`json` or `text`).

## Audio formats

HTTP transport representation:

- WAV
- PCM signed 16-bit
- mono
- 16000 Hz

Native inference representation passed to HailoRT:

- PCM float32
- normalized to `[-1.0, 1.0)`
- mono
- little-endian
- 16000 Hz

AUDITUS converts accepted WAV uploads to the native array. Conversion of other
rates or channel counts is disabled by default.

## Model lifecycle

The Hailo `VDevice` and `Speech2Text` objects are created, used, and released
on one dedicated worker thread in one process. The model is loaded once at
startup and reused for later requests. HTTP handlers never call Hailo APIs
directly.

Native `generate_all_text` calls cannot be interrupted safely. A timed-out or
cancelled HTTP request returns while the in-flight accelerator call finishes.

## Concurrency limits

- One Uvicorn worker process
- One accelerator inference at a time
- Bounded pending queue, default `max_pending_requests = 2`
- Additional requests receive HTTP 429 when the queue is full

Hailo Ollama can compete for the same accelerator. Only one process should own
the device.

## Local service

Unauthenticated localhost testing:

```bash
uv run python -m auditus --config config/auditus.localhost.toml serve
```

```bash
curl -fsS http://127.0.0.1:8001/healthz
curl -fsS http://127.0.0.1:8001/readyz
curl -fsS http://127.0.0.1:8001/v1/models
curl -fsS http://127.0.0.1:8001/v1/audio/transcriptions \
  -F "file=@tests/fixtures/reference.wav" \
  -F "model=whisper-base" \
  -F "language=en"
```

## Native transcription

```bash
uv run python scripts/transcribe_native.py tests/fixtures/reference.wav
```

## Service deployment

See `deploy/systemd/auditus.service` and `docs/operations.md`. Installation
requires operator approval. Do not enable `PrivateDevices=yes`; `/dev/hailo0`
must remain visible.

The committed unit matches the currently installed Gamehendge host unit,
including host-specific user and path values. Adapt those values before
installing on another machine. Source changes in this repository are not
applied to a running service automatically.

## Health and readiness

- `GET /healthz` returns `{"status":"ok"}` while the process is alive.
- `GET /readyz` returns `{"status":"ready","model":"whisper-base"}` after the
  model is loaded, or HTTP 503 when the model is unavailable.

## Prometheus metrics

`GET /metrics` exposes bounded counters and histograms, including
`auditus_model_ready`, request duration, inference duration, audio duration,
real-time factor, queue depth, and error categories. Metrics do not include
transcripts or upload filenames. An example scrape file is
`deploy/prometheus/auditus.yml`.

## Mockingbird integration

Mockingbird posts OpenAI-compatible multipart requests to
`{base_url}/audio/transcriptions`. Configure a `base_url` that already
includes `/v1`:

```toml
[stt]
provider = "auditus"
base_url = "http://auditus.example:8001/v1"
model = "whisper-base"
language = "en"
api_key_file = "/etc/mockingbird/auditus.token"
```

See `docs/mockingbird.md`. Do not install Hailo dependencies on the
Mockingbird host.

## Benchmarking

```bash
uv run python scripts/benchmark.py
```

Hardware benchmark evidence is recorded in `docs/benchmark.md` and
`docs/benchmarks/primus-auditus.md`. Those measurements require an available
Hailo-10H and must not be run while another process owns the accelerator.

## Quality gates

```bash
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run ty check
uv run pytest --cov=auditus --cov-branch --cov-report=term-missing --cov-report=json
uv run python scripts/check_coverage.py coverage.json
```

Independent gates require statement coverage of at least 90% and branch
coverage of at least 80%.

Hardware tests are marked and excluded by default:

```bash
AUDITUS_HARDWARE_TESTS=1 uv run pytest -m hardware tests/hardware
```

Run hardware tests only when the accelerator is free.

## Troubleshooting

- `/readyz` returns 503: the model failed to load. Check the HEF path,
  HailoRT bindings, and whether another process owns `/dev/hailo0`.
- HTTP 401: the request is missing a valid bearer token.
- HTTP 415: the upload is not canonical 16 kHz mono 16-bit WAV and conversion
  is disabled.
- HTTP 429: the inference queue is full.
- HTTP 504: the request deadline expired while native inference continued.
- Import errors for `hailo_platform`: recreate the virtual environment with
  `--system-site-packages`.

## Privacy and security

Uploaded audio and transcripts are not retained unless diagnostic retention is
explicitly enabled. Logs omit speech content by default. Do not commit tokens,
private recordings, or the HEF model. Bearer tokens authenticate callers; they
do not encrypt HTTP traffic.

## Known limitations

- Whisper-Base recognition errors are returned unchanged. Example errors from
  the commissioning recording include `brown` → `round`, `jumps` → `jump`,
  and `Gamehendge` → `Game fenders`.
- The native API may emit trailing hallucinations such as
  `Thank you for watching.`
- Physical microphone acceptance and complete spoken conversation acceptance
  are separate Mockingbird milestones.
- CI cannot exercise the Hailo accelerator.

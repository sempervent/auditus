# Mockingbird integration

Mockingbird's AUDITUS adapter posts OpenAI-compatible multipart requests to
`{base_url}/audio/transcriptions` and reads `{"text": "..."}`.

Use a `base_url` that already includes `/v1`:

```toml
[stt]
provider = "auditus"
base_url = "http://auditus.example:8001/v1"
model = "whisper-base"
language = "en"
timeout_seconds = 30
api_key_file = "/etc/mockingbird/auditus.token"
```

Replace `auditus.example` with the reachable AUDITUS hostname or address.
The adapter sends `Authorization: Bearer <api_key>` when a key is configured.
A non-localhost AUDITUS bind requires that token.

Health probing in Mockingbird uses `GET {base_url}/models`.

```bash
uv run mockingbird --config PATH_TO_REAL_CONFIG listen --file PATH_TO_REFERENCE_WAV
```

HTTP bearer authentication does not encrypt the request. Use TLS or a
protected network when transcripts must remain confidential in transit.

Do not install Hailo dependencies on Mockingbird.

Remote Mockingbird acceptance for the commissioning recording is recorded in
`docs/benchmarks/primus-auditus.md`. Physical microphone and complete spoken
conversation acceptance remain separate milestones.

# Changelog

## 0.1.0-alpha.1

Initial engineering baseline for the Hailo-accelerated AUDITUS service.

### Acceptance

- Native hardware inference: accepted. HailoRT 5.1.1 `Speech2Text` transcribed
  synthetic WAV fixtures on the Hailo-10H.
- Persistent model: accepted. The model was loaded once and reused across
  warm inferences.
- HTTP service: accepted. The OpenAI-compatible transcription API served
  health, readiness, and transcription requests.
- Remote Mockingbird integration: accepted. Mockingbird received a real
  transcript from AUDITUS over the authenticated HTTP API.
- Persistent systemd deployment: verified on the commissioning host. The
  installed unit matches `deploy/systemd/auditus.service`, and
  `auditus.service` was active and ready during publication.
- Physical spoken appliance: not accepted. Microphone capture and complete
  spoken conversation remain a separate Mockingbird milestone.

### Notes

- Production inference uses HailoRT 5.1.1 and never silently falls back to
  mock transcription or CPU Whisper.
- Recognition errors from the commissioning recordings are documented in
  `docs/benchmarks/primus-auditus.md` and are not rewritten by the service.

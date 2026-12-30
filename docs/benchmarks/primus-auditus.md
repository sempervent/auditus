# PRIMUS AUDITUS benchmark record

This record preserves measured results from PRIMUS AUDITUS and the subsequent
operator commissioning of remote Mockingbird speech-to-text. The numbers are
from real accelerator and client runs. They are not estimates.

Native inference latency and client-observed HTTP latency are reported
separately. The native and remote measurements used related synthetic speech,
but they are not a statistically significant comparison.

## Hardware configuration

| Item | Value |
| --- | --- |
| Host class | Raspberry Pi 5 |
| Accelerator | Hailo-10H |
| HailoRT | 5.1.1 |
| Firmware | 5.1.1 |
| Operating system | Debian 13 Trixie ARM64 |
| Python | 3.13.5 |
| Model | `Whisper-Base.hef` |
| Model SHA256 | `7fa469e68e31b5c4a3a02da54c5e3f05bdfab36a67bc959911a2e78d149000a1` |

## Native model lifecycle

The model was initialized once and reused for later native inferences.

| Measurement | Value |
| --- | --- |
| Reference audio duration | 5.636 s |
| Cold initialization | 1.233 s |
| First inference | 0.604 s |
| Warm median latency | 0.599 s |
| Warm p95 latency | 0.601 s |
| Warm sample count | 10 |
| Warm real-time factor | 0.106 |
| RSS after model load | 63360 KiB |
| Longest tested recording | 19.754 s |

Warm native real-time factor is inference seconds divided by audio seconds
for the repeated reference clip.

## Native recordings

These native transcripts came from `scripts/benchmark.py` on the accelerator.
The service does not rewrite or fabricate that text.

| Clip | Audio duration | Inference | Real-time factor | Transcript |
| --- | --- | --- | --- | --- |
| short | 1.984 s | 0.315 s | 0.159 | `game and is operational.` |
| reference | 5.636 s | 0.604 s | 0.107 | `The quick round fox jump over the lazy dog. Game and disoperational.` |
| near ten seconds | 9.190 s | 0.765 s | 0.083 | `The quick round fox jump over the lazy dog. Game and operational and the transcription service is ready` |
| longer than ten seconds | 19.754 s | 1.894 s | 0.096 | See below |

Longer native transcript:

```
The quick brown fox jump over the lazy dog. Game and his operational. Speed recognition on the Alo accelerator, must remain persistent across request. The service listens on the game engine network and returns real transcripts Thank you for watching.
```

The spoken reference sentence was:

```
The quick brown fox jumps over the lazy dog.
Gamehendge is operational.
```

eSpeak NG produced the spoken audio. One synthetic recording is not a
representative word error rate.

## Segmentation

The installed `Speech2Text` API accepted audio longer than the compiled
10-second encoder window. A 19.754 s recording returned timestamped segments
that continued past the ten-second boundary. AUDITUS relies on native
segmentation and does not truncate recordings or transcripts.

The native API may emit trailing hallucinated text such as
`Thank you for watching.` after the spoken content.

## Remote Mockingbird acceptance

After the operator configured authentication between the AUDITUS host and
Mockingbird, Mockingbird reported this transcription result:

```json
{
  "text": "The quick round fox jump over the lazy dog. Game fenders operational.",
  "language": "en",
  "duration": 5.288625,
  "provider": "openai-compatible",
  "model": "whisper-base",
  "latency_ms": 588.0619189993013,
  "confidence": null
}
```

Derived client-observed measurements for that request:

| Measurement | Value |
| --- | --- |
| Audio duration | 5.288625 s |
| Client-observed HTTP latency | 588.0619189993013 ms |
| Remote real-time factor | approximately 0.111 |
| Processing speed | approximately 8.99x real time |

The 588 ms figure is Mockingbird-side HTTP latency. It is not the native
Hailo inference timer. The native warm median of 0.599 s was measured inside
the accelerator process on a 5.636 s reference clip.

## Recognition errors

Known errors on the commissioning sentence include:

- `brown` → `round`
- `jumps` → `jump`
- `Gamehendge` → `Game fenders`

Earlier native runs also produced forms such as `Game and disoperational`.
AUDITUS returns the native transcript unchanged. No ad hoc transcript
substitutions are applied.

## Out of scope

This record does not claim physical microphone acceptance or complete spoken
conversation acceptance. Those remain separate Mockingbird milestones.

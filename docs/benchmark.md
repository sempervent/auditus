# Hardware benchmark

Measured on a Raspberry Pi 5 with Hailo-10H, HailoRT 5.1.1, firmware 5.1.1,
architecture `HAILO10H`, and `Whisper-Base.hef`.

These numbers are from a real accelerator run of `scripts/benchmark.py`.
They are not estimates.

## Model lifecycle

The model was initialized once and reused for every subsequent transcription.

| Measurement | Value |
| --- | --- |
| Cold initialization | 1.233 s |
| First inference, 5.636 s reference | 0.604 s |
| Warm inference median, 10 samples | 0.599 s |
| Warm inference p95 | 0.601 s |
| Warm real-time factor median | 0.106 |
| Process RSS before load | 49920 KiB |
| Process RSS after load | 63360 KiB |
| Process RSS after inferences | 64160 KiB |
| Process CPU time during the benchmark | 0.120 s |
| Wall time during the benchmark | 10.831 s |
| Process CPU utilization | 0.011 |

The initial objective was a warm real-time factor below 0.3. The measured
warm median real-time factor was 0.106.

## Recordings

| Clip | Audio duration | Inference | Real-time factor | Transcript |
| --- | --- | --- | --- | --- |
| short | 1.984 s | 0.315 s | 0.159 | `game and is operational.` |
| reference | 5.636 s | 0.604 s | 0.107 | `The quick round fox jump over the lazy dog. Game and disoperational.` |
| near ten seconds | 9.190 s | 0.765 s | 0.083 | `The quick round fox jump over the lazy dog. Game and operational and the transcription service is ready` |
| longer than ten seconds | 19.754 s | 1.894 s | 0.096 | See below |

Longer transcript:

```
The quick brown fox jump over the lazy dog. Game and his operational. Speed recognition on the Alo accelerator, must remain persistent across request. The service listens on the game engine network and returns real transcripts Thank you for watching.
```

The reference sentence was:

```
The quick brown fox jumps over the lazy dog.
Gamehendge is operational.
```

eSpeak NG produced the spoken audio. Whisper-Base on this accelerator
returned a real transcript with recognition errors. The service does not
rewrite or fabricate that text.

## Segmentation

The installed `Speech2Text` API accepted audio longer than the compiled
10-second encoder window. A 19.754 s recording returned six timestamped
segments, including content after the ten-second boundary. AUDITUS
therefore relies on native segmentation and does not truncate recordings
or transcripts.

The native API may emit trailing hallucinated text such as
`Thank you for watching.` after the spoken content. AUDITUS returns the
native transcript unchanged.

A 30-second transport limit remains in configuration. The longest clip
measured in this commissioning run was 19.754 s.

## Persistence

Ten warm inferences used one loaded model. Hardware tests also transcribed
the reference twice on one `HailoEngine` instance. No accelerator error was
observed during the benchmark.

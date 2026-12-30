# HailoRT 5.1.1 Speech2Text findings

This document records the installed HailoRT 5.1.1 Python API on the
commissioning Raspberry Pi 5 host. Installed bindings take priority over
local examples when they differ. Signatures below were taken from
`inspect.signature`, `inspect.getdoc`, and `inspect.getsource` against
`/usr/lib/python3/dist-packages/hailo_platform/`.

Inspection date: 2026-12-29
HailoRT Python package: `python3-h10-hailort` 5.1.1-1
`hailo_platform.__version__`: `5.1.1`
Device architecture: `HAILO10H`, firmware `5.1.1`

## Model artifact

Path: `/usr/local/hailo/resources/models/hailo10h/Whisper-Base.hef`

SHA256:

```
7fa469e68e31b5c4a3a02da54c5e3f05bdfab36a67bc959911a2e78d149000a1
```

`hailortcli parse-hef` reports compatibility with `HAILO15H` and `HAILO10H`.

Network groups:

- `base-whisper-decoder-10s-out-seq-64`
- `base-whisper-encoder-10s`

HEF tensor shapes are internal network representations. The public
`Speech2Text` input contract is the NumPy audio array documented below, not
those tensor dimensions.

## Import path

```python
from hailo_platform import VDevice
from hailo_platform.genai import Speech2Text, Speech2TextTask
```

`hailo_platform.genai` re-exports `VDevice`, `LLM`, `VLM`, `Speech2Text`, and
`Speech2TextTask`.

## VDevice

Installed signature:

```python
VDevice(params=None, *, device_ids=None)
```

`inspect.getsource(VDevice.__init__)` is available. Construction calls
`VDevice.create_params()` when `params` is omitted.

```python
VDevice.create_params()  # staticmethod, no arguments
```

Default `VDeviceParams` observed on this host:

| Field | Default |
| --- | --- |
| `device_count` | `1` |
| `device_ids` | `[]` |
| `group_id` | `'UNIQUE'` |
| `multi_process_service` | `False` |
| `scheduling_algorithm` | `1` (`HailoSchedulingAlgorithm.ROUND_ROBIN`) |

Public methods: `configure`, `create_infer_model`, `create_params`,
`get_physical_devices`, `get_physical_devices_ids`, `loaded_network_groups`,
`release`.

Resource release:

```python
VDevice.release()  # signature: (self)
```

Context manager: `__enter__` returns `self`; `__exit__` calls `release()`.
`__del__` also calls `release()`.

Local hailo-apps examples set `params.group_id = "SHARED"` so multiple
processes can share the accelerator. AUDITUS is the exclusive speech
service on this host, so it uses the default `UNIQUE` group unless an
operator later needs shared access.

`VDevice.configure` raises if called from a different process than the one
that created the VDevice. AUDITUS therefore creates, uses, and releases the
VDevice on one dedicated worker thread in one process.

## Speech2Text

Installed constructor:

```python
Speech2Text(vdevice, model_path)
```

`model_path` is a string path to the compiled HEF. The VDevice must remain
active for the lifetime of the `Speech2Text` instance.

Installed methods:

```python
Speech2Text.generate_all_text(
    self,
    audio_data,
    task=Speech2TextTask.TRANSCRIBE,
    language="en",
    timeout_ms=10000,
) -> str

Speech2Text.generate_all_segments(
    self,
    audio_data,
    task=Speech2TextTask.TRANSCRIBE,
    language="en",
    timeout_ms=10000,
) -> list[SegmentInfo]

Speech2Text.tokenize(self, text) -> list[int]

Speech2Text.release(self) -> None
```

`inspect.getsource` succeeded for these Python wrappers. The underlying
`_pyhailort.Speech2Text` methods are builtins; their docstrings are:

```
create(arg0: VDevice, arg1: str) -> Speech2Text
generate_all_text(self, numpy.ndarray, Speech2TextTask, str, int) -> str
generate_all_segments(self, numpy.ndarray, Speech2TextTask, str, int) -> list[SegmentInfo]
tokenize(self, str) -> list[int]
release(self) -> None
```

Context manager: `__enter__` returns `self`; `__exit__` calls `release()`.
There is no `Speech2Text.__del__`. Callers that do not use a context manager
must call `release()`.

### Speech2TextTask

```python
Speech2TextTask.TRANSCRIBE  # 0
Speech2TextTask.TRANSLATE   # 1
```

### SegmentInfo

Properties: `start_sec: float`, `end_sec: float`, `text: str`.
Times are relative to the start of the audio.

## Audio input contract

The installed `Speech2Text` class docstring states:

> Audio input must be in PCM float32 format (normalized to [-1.0, 1.0),
> mono, little-endian, 16 kHz).

`generate_all_text` and `generate_all_segments` repeat:

> Audio data as numpy array in PCM float32 format (normalized to [-1.0, 1.0),
> mono, little-endian, 16 kHz).

Required representation:

| Property | Value |
| --- | --- |
| dtype | `numpy.float32` / little-endian `<f4` |
| sample rate | 16000 Hz |
| channels | mono |
| normalization | `int16 / 32768.0`, range `[-1.0, 1.0)` |
| container for transport | WAV PCM signed 16-bit little-endian |

The native API does not accept a WAV path. Callers must decode and convert.

Local example `simple_whisper_chat.py` converts 16-bit PCM with
`astype(np.float32) / 32768.0` and then `astype('<f4')`. That matches the
installed docstring. The example README claims arbitrary sample rates and
stereo are accepted; the installed bindings do not document that. AUDITUS
resamples to 16 kHz mono before calling `Speech2Text`.

The README claim is not used as the API contract.

## Language, task, timeout

- `language` is an ISO-639-1 two-letter code. Default `"en"`.
- `task` defaults to `Speech2TextTask.TRANSCRIBE`.
- `timeout_ms` defaults to `10000` in the installed bindings.
- Local examples pass `timeout_ms=15000`.
- AUDITUS uses a service-level request timeout and a native timeout at least
  as large as that request timeout.

Tokenization is not required before transcription. `tokenize(text)` is a
debug helper that returns token IDs.

## Duration, segmentation, decoder limits

The combined HEF network group names include `10s` and decoder output
sequence length `64`. Those are internal compiled limits.

The installed `Speech2Text` docstrings do **not** state a maximum audio
duration, whether audio longer than ten seconds is segmented automatically,
or a public maximum transcript length.

Empirical results from hardware runs are recorded in `docs/benchmark.md`.
On this host, `generate_all_segments` accepted a 19.754 s recording and
returned six timestamped segments spanning beyond ten seconds. The native
API therefore segments longer audio automatically. AUDITUS does not
silently truncate recordings or transcripts.

## Thread safety and concurrency

The installed Python bindings do not document thread safety for
`Speech2Text` or `VDevice`.

Observed constraints used by AUDITUS:

- One process owns the accelerator.
- One dedicated worker thread creates the VDevice, loads the model, runs
  inference, and releases resources.
- Only one accelerator inference runs at a time.
- HTTP handlers never call Hailo APIs directly.
- Hailo Ollama (`hailo-ollama.service`) can compete for the same device.
  On 2026-12-29 it was already inactive before AUDITUS work began.

## Local examples consulted

Hailo Apps examples were consulted from a local Hailo Apps checkout.

```
git grep -n 'Speech2Text'
git grep -n 'generate_all_text'
git grep -n 'generate_all_segments'
```

Relevant files:

- `hailo_apps/python/gen_ai_apps/simple_whisper_chat/simple_whisper_chat.py`
- `hailo_apps/python/gen_ai_apps/gen_ai_utils/voice_processing/speech_to_text.py`
- `hailo_apps/python/gen_ai_apps/v2a_demo/stt.py`

Where examples and installed bindings differ, AUDITUS follows the installed
bindings. In particular, the installed default timeout is 10000 ms, and the
installed audio contract is 16 kHz mono float32.

## Device access

```
crw-rw-rw- 1 root root 510, 0 /dev/hailo0
```

udev: `/lib/udev/rules.d/51-hailo-udev.rules` sets `MODE="0666"` for
`SUBSYSTEM=="hailo_chardev"`. A dedicated non-root service user can open
the device without extra group membership. `PrivateDevices=yes` would hide
the accelerator and must not be set.

## Release order

1. `Speech2Text.release()`
2. `VDevice.release()`

Release on the same worker thread that created the objects.

# audio_handler

## Overview

Backend-agnostic audio I/O. Every public symbol is re-exported from
[\_\_init\_\_.py](__init__.py).

## Components

| Component | Description |
|-----------|-------------|
| [backend.py](backend.py) | `AudioBackend` enum (`SOUNDFILE` / `TORCHCODEC`) |
| [types.py](types.py) | `NumpyAudioBlock`, `TensorAudioBlock` and `AudioBlock` aliases |
| [metadata.py](metadata.py) | `AudioMetadata`: sample count, sample rate and channel count |
| [reading/](reading/README.md) | `AudioReader` protocol, both readers and `AudioReaderFactory` |
| [writing/](writing/README.md) | `AudioWriter` protocol and `SoundFileAudioWriter` |

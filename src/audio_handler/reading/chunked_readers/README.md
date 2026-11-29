# chunked_readers

## Overview

Implementations of `ChunkedAudioReader`, one per backend.

## Components

| Component | Description |
|-----------|-------------|
| [soundfile.py](soundfile.py) | `SoundFileAudioReader`: NumPy blocks decoded by libsndfile |
| [torchcodec.py](torchcodec.py) | `TorchCodecAudioReader`: tensor blocks decoded by FFmpeg, with resampling and channel conversion |

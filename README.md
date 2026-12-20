# AudioHandler

## Overview

AudioHandler (`audio_handler`) reads and writes audio through one interface over two backends:

| Backend | Block type | Layout | Formats |
|---------|------------|--------|---------|
| `AudioBackend.SOUNDFILE` | `NumpyAudioBlock` (`NDArray[np.float32]`) | `(channels, samples)` | WAV, FLAC, OGG, MP3 and the rest of libsndfile |
| `AudioBackend.TORCHCODEC` | `TensorAudioBlock` (`torch.Tensor`) | `(channels, samples)` | Everything FFmpeg reads, including the audio stream of a video |

Readers yield fixed-size blocks with a configurable hop, read any sample range at random, and
address samples by index. Readers of both backends implement the `AudioReader` protocol, so
backend-agnostic code picks a backend at runtime with `AudioReaderFactory`. The torchcodec
backend can also resample and convert channels while decoding. `SoundFileAudioWriter` writes
WAV, FLAC, OGG and MP3.

## Installation

```bash
pip install .
```

The torchcodec backend is the optional `torchcodec` extra, and needs the system FFmpeg
(e.g. `brew install ffmpeg` on macOS). An application can make FFmpeg available at start, downloading it on
Windows, with [FFmpegInstaller](https://github.com/ry-yoshida-dev/FFmpegInstaller) before torchcodec is imported:

```bash
pip install '.[torchcodec]'
```

## Usage

### Reading

```python
from audio_handler import AudioReadParameters, LastBlockPolicy, SoundFileAudioReader

parameters = AudioReadParameters(
    block_size=2048,
    hop_size=512,
    last_block_policy=LastBlockPolicy.PAD,
)

with SoundFileAudioReader("input.wav", parameters) as reader:
    print(reader.metadata)
    for block in reader:
        print(reader.last_block_start, block.shape)

    first_second = reader.read_range(0, reader.metadata.sample_rate)
```

Selecting the backend at runtime, here resampling a video's audio track to 16 kHz mono:

```python
from audio_handler import (
    AudioBackend,
    AudioReaderFactory,
    AudioReadParameters,
    TorchCodecReadOptions,
)

factory = AudioReaderFactory(
    backend=AudioBackend.TORCHCODEC,
    torchcodec_options=TorchCodecReadOptions(sample_rate=16000, channel_count=1),
)

with factory.build("input.mp4", AudioReadParameters(block_size=400, hop_size=160)) as reader:
    for block in reader:
        ...
```

### Writing

```python
import numpy as np

from audio_handler import (
    AudioWriteParameters,
    SampleEncoding,
    SoundFileAudioWriter,
    SoundFileWriteOptions,
)

parameters = AudioWriteParameters(sample_rate=44100, channel_count=2)
options = SoundFileWriteOptions(sample_encoding=SampleEncoding.PCM_24)

with SoundFileAudioWriter("output.flac", parameters, options) as writer:
    for _ in range(10):
        writer.write(np.zeros((2, 44100), dtype=np.float32))
```

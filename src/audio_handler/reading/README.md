# reading

## Overview

Sequential block reading and random-access range reading. Both readers implement `AudioReader`
by deriving from `ChunkedAudioReader`, which cuts blocks from decoded chunks.

## Components

| Component | Description |
|-----------|-------------|
| [reader.py](reader.py) | `AudioReader`: the surface every reader implements |
| [chunked_reader.py](chunked_reader.py) | `ChunkedAudioReader`: iteration, range checks and chunk buffering shared by both readers |
| [parameters.py](parameters.py) | `AudioReadParameters`: block size, hop, range, last block and chunk size |
| [last_block_policy.py](last_block_policy.py) | `LastBlockPolicy`: drop, pad or keep a final short block |
| [factory.py](factory.py) | `AudioReaderFactory`: builds a reader for a runtime-selected `AudioBackend` |
| [torchcodec_dependency.py](torchcodec_dependency.py) | `TorchCodecDependency`: imports the torchcodec reader only when its extra is installed |
| [chunked_readers/](chunked_readers/README.md) | `SoundFileAudioReader` and `TorchCodecAudioReader` |
| [options/](options/README.md) | Backend-specific read options |

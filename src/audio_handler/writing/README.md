# writing

## Overview

Sequential block writing into audio files.

## Components

| Component | Description |
|-----------|-------------|
| [writer.py](writer.py) | `AudioWriter`: the surface every writer implements |
| [parameters.py](parameters.py) | `AudioWriteParameters`: sample rate and channel count |
| [file_format.py](file_format.py) | `AudioFileFormat`: WAV, FLAC, OGG or MP3, inferable from the extension |
| [sample_encoding.py](sample_encoding.py) | `SampleEncoding`: PCM or float storage of WAV and FLAC samples |
| [writers/](writers/README.md) | `SoundFileAudioWriter` |
| [options/](options/README.md) | Backend-specific write options |

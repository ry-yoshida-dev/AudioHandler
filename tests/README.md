# tests

## Overview

Pytest suite. A generated float WAV encodes each sample's index in its value, so tests verify
exactly which samples a reader returned. Reader tests run against both backends.

## Components

| Component | Description |
|-----------|-------------|
| [conftest.py](conftest.py) | Sample audio fixture, backend parametrization and helpers |
| [test_reader_contract.py](test_reader_contract.py) | `AudioReader` behavior for both backends |
| [test_metadata.py](test_metadata.py) | `AudioMetadata` duration and validation |
| [test_reader_factory.py](test_reader_factory.py) | `AudioReaderFactory` block types per backend |
| [test_read_parameters.py](test_read_parameters.py) | `AudioReadParameters` validation and block selection |
| [test_compressed_seeking.py](test_compressed_seeking.py) | Exact lengths and positioning on MP3, OGG, Opus and AAC under any access order |
| [test_stream_shorter_than_reported.py](test_stream_shorter_than_reported.py) | Iteration and range reads when a stream ends before its reported length |
| [overreported_length_reader.py](overreported_length_reader.py) | `OverreportedLengthAudioReader`: a reader whose metadata overstates the length |
| [test_torchcodec_reader.py](test_torchcodec_reader.py) | Resampling, channel conversion, stream selection and the optional extra; stream selection needs the `ffmpeg` command |
| [test_writer.py](test_writer.py) | `SoundFileAudioWriter` round trips and validation |

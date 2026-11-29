# tests

## Overview

Pytest suite. A generated float WAV encodes each sample's index in its value, so tests verify
exactly which samples a reader returned. Reader tests run against both backends.

## Components

| Component | Description |
|-----------|-------------|
| [conftest.py](conftest.py) | Sample audio fixture, backend parametrization and helpers |
| [test_reader_contract.py](test_reader_contract.py) | `AudioReader` behavior for both backends |
| [test_read_parameters.py](test_read_parameters.py) | `AudioReadParameters` validation and block selection |
| [test_compressed_seeking.py](test_compressed_seeking.py) | Exact positioning on MP3, OGG and AAC under any access order |
| [test_torchcodec_reader.py](test_torchcodec_reader.py) | Resampling, channel conversion and the optional extra |
| [test_writer.py](test_writer.py) | `SoundFileAudioWriter` round trips and validation |

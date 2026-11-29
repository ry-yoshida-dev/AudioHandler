from typing import assert_type

import numpy as np
import torch

from audio_handler import (
    AudioBackend,
    AudioBlock,
    AudioReader,
    AudioReaderFactory,
    AudioReadParameters,
    NumpyAudioBlock,
    TensorAudioBlock,
)


class TestReaderFactory:
    def test_soundfile_backend_types_numpy_blocks(self, sample_audio_path: str) -> None:
        factory = AudioReaderFactory()
        assert_type(factory, AudioReaderFactory[NumpyAudioBlock])
        with factory.build(sample_audio_path, AudioReadParameters(block_size=100)) as reader:
            assert_type(reader, AudioReader[NumpyAudioBlock])
            assert isinstance(next(reader), np.ndarray)

    def test_torchcodec_backend_types_tensor_blocks(self, sample_audio_path: str) -> None:
        factory = AudioReaderFactory(backend=AudioBackend.TORCHCODEC)
        assert_type(factory, AudioReaderFactory[TensorAudioBlock])
        with factory.build(sample_audio_path, AudioReadParameters(block_size=100)) as reader:
            assert_type(reader, AudioReader[TensorAudioBlock])
            assert isinstance(next(reader), torch.Tensor)

    def test_runtime_backend_types_any_block(self) -> None:
        backends = list(AudioBackend)
        factory = AudioReaderFactory(backend=backends[0])
        assert_type(factory, AudioReaderFactory[AudioBlock])
        assert factory.backend is AudioBackend.SOUNDFILE

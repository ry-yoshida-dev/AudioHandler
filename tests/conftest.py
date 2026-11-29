from pathlib import Path

import numpy as np
import pytest
import soundfile

from audio_handler import AudioBackend, AudioBlock, AudioReaderFactory

SAMPLE_COUNT: int = 1001
SAMPLE_RATE: int = 8000
CHANNEL_COUNT: int = 2


def encoded_samples(
    start_sample: int, stop_sample: int
) -> np.ndarray[tuple[int, int], np.dtype[np.float32]]:
    """
    Build the samples whose values encode their own indices.

    Channel 0 holds ``index / SAMPLE_COUNT`` and channel 1 its negation, both
    exactly representable in a float WAV.

    Parameters
    ----------
    start_sample : int
        First index.
    stop_sample : int
        Exclusive last index.

    Returns
    -------
    np.ndarray[tuple[int, int], np.dtype[np.float32]]
        Samples of shape ``(CHANNEL_COUNT, stop_sample - start_sample)``.
    """
    ramp = np.arange(start_sample, stop_sample, dtype=np.float32) / np.float32(SAMPLE_COUNT)
    return np.stack([ramp, -ramp]).astype(np.float32)


def to_numpy(block: AudioBlock) -> np.ndarray[tuple[int, int], np.dtype[np.float32]]:
    """
    Return a block from any backend as a NumPy array.

    Parameters
    ----------
    block : AudioBlock
        Block to convert.

    Returns
    -------
    np.ndarray[tuple[int, int], np.dtype[np.float32]]
        The same samples.
    """
    if isinstance(block, np.ndarray):
        return block
    converted: np.ndarray[tuple[int, int], np.dtype[np.float32]] = block.numpy()
    return converted


@pytest.fixture(scope="session")
def sample_audio_path(tmp_path_factory: pytest.TempPathFactory) -> str:
    """
    Write a float WAV whose sample values encode their indices.

    Returns
    -------
    str
        Path to the file.
    """
    audio_path = tmp_path_factory.mktemp("audio") / "sample.wav"
    soundfile.write(audio_path, encoded_samples(0, SAMPLE_COUNT).T, SAMPLE_RATE, subtype="FLOAT")
    return str(audio_path)


@pytest.fixture(params=[AudioBackend.SOUNDFILE, AudioBackend.TORCHCODEC], ids=lambda b: b.value)
def backend(request: pytest.FixtureRequest) -> AudioBackend:
    """
    Parametrize a test over every backend.

    Returns
    -------
    AudioBackend
        Backend under test.
    """
    selected_backend: AudioBackend = request.param
    return selected_backend


def build_factory(backend: AudioBackend) -> AudioReaderFactory[AudioBlock]:
    """
    Build a factory with default options.

    Parameters
    ----------
    backend : AudioBackend
        Backend to build readers for.

    Returns
    -------
    AudioReaderFactory[AudioBlock]
        Configured factory.
    """
    return AudioReaderFactory(backend=backend)


def output_path_in(directory: Path, name: str) -> str:
    """
    Return a path for a test output file.

    Parameters
    ----------
    directory : Path
        Temporary directory.
    name : str
        File name.

    Returns
    -------
    str
        Path as a string.
    """
    return str(directory / name)

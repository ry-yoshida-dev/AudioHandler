"""Backend-agnostic audio reading and writing over soundfile and torchcodec."""

from typing import TYPE_CHECKING

from .backend import AudioBackend
from .metadata import AudioMetadata
from .reading import (
    AudioReader,
    AudioReaderFactory,
    AudioReadParameters,
    ChunkedAudioReader,
    LastBlockPolicy,
    SoundFileAudioReader,
    TorchCodecReaderLoader,
    TorchCodecReadOptions,
)
from .types import AudioBlock, NumpyAudioBlock, TensorAudioBlock
from .writing import (
    AudioFileFormat,
    AudioWriteParameters,
    AudioWriter,
    SampleEncoding,
    SoundFileAudioWriter,
    SoundFileWriteOptions,
)

if TYPE_CHECKING:
    from .reading.chunked_readers.torchcodec import TorchCodecAudioReader


def __getattr__(name: str) -> object:
    """
    Import `TorchCodecAudioReader` on first access, as it needs the torchcodec extra.

    Parameters
    ----------
    name : str
        Attribute looked up on the package.

    Returns
    -------
    object
        The reader class.

    Raises
    ------
    AttributeError
        If the package has no such attribute.
    """
    if name == "TorchCodecAudioReader":
        return TorchCodecReaderLoader.load_reader()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AudioBackend",
    "AudioBlock",
    "AudioFileFormat",
    "AudioMetadata",
    "AudioReadParameters",
    "AudioReader",
    "AudioReaderFactory",
    "AudioWriteParameters",
    "AudioWriter",
    "ChunkedAudioReader",
    "LastBlockPolicy",
    "NumpyAudioBlock",
    "SampleEncoding",
    "SoundFileAudioReader",
    "SoundFileAudioWriter",
    "SoundFileWriteOptions",
    "TensorAudioBlock",
    "TorchCodecAudioReader",
    "TorchCodecReadOptions",
    "TorchCodecReaderLoader",
]

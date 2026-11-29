from __future__ import annotations

from typing import Literal, cast, overload

from ..backend import AudioBackend
from ..types import AudioBlock, NumpyAudioBlock, TensorAudioBlock
from .chunked_readers import SoundFileAudioReader
from .options.torchcodec import TorchCodecReadOptions
from .parameters import AudioReadParameters
from .reader import AudioReader
from .torchcodec_dependency import TorchCodecDependency


class AudioReaderFactory[BlockT]:
    """
    Build readers for a backend chosen at runtime.

    The block type follows the backend: a literal ``AudioBackend.SOUNDFILE``
    (the default) gives ``AudioReaderFactory[NumpyAudioBlock]``, a literal
    ``AudioBackend.TORCHCODEC`` gives ``AudioReaderFactory[TensorAudioBlock]``,
    and a backend known only at runtime gives ``AudioReaderFactory[AudioBlock]``.
    """

    @overload
    def __init__(
        self: AudioReaderFactory[NumpyAudioBlock],
        backend: Literal[AudioBackend.SOUNDFILE] = ...,
        torchcodec_options: TorchCodecReadOptions = ...,
    ) -> None: ...

    @overload
    def __init__(
        self: AudioReaderFactory[TensorAudioBlock],
        backend: Literal[AudioBackend.TORCHCODEC],
        torchcodec_options: TorchCodecReadOptions = ...,
    ) -> None: ...

    @overload
    def __init__(
        self: AudioReaderFactory[AudioBlock],
        backend: AudioBackend,
        torchcodec_options: TorchCodecReadOptions = ...,
    ) -> None: ...

    def __init__(
        self,
        backend: AudioBackend = AudioBackend.SOUNDFILE,
        torchcodec_options: TorchCodecReadOptions = TorchCodecReadOptions(),
    ) -> None:
        """
        Configure the factory.

        Parameters
        ----------
        backend : AudioBackend, optional
            Backend every built reader decodes with, by default soundfile.
        torchcodec_options : TorchCodecReadOptions, optional
            Options applied when `backend` is ``AudioBackend.TORCHCODEC``.
        """
        self._backend: AudioBackend = backend
        self._torchcodec_options: TorchCodecReadOptions = torchcodec_options

    @property
    def backend(self) -> AudioBackend:
        """
        Return the backend every built reader decodes with.

        Returns
        -------
        AudioBackend
            The configured backend.
        """
        return self._backend

    @property
    def torchcodec_options(self) -> TorchCodecReadOptions:
        """
        Return the options applied to torchcodec readers.

        Returns
        -------
        TorchCodecReadOptions
            The configured options.
        """
        return self._torchcodec_options

    def build(self, audio_path: str, parameters: AudioReadParameters) -> AudioReader[BlockT]:
        """
        Build a reader for one audio file.

        Parameters
        ----------
        audio_path : str
            Path to the audio file.
        parameters : AudioReadParameters
            Blocks yielded by iteration.

        Returns
        -------
        AudioReader[BlockT]
            A reader yielding `NumpyAudioBlock` for soundfile and
            `TensorAudioBlock` for torchcodec.

        Raises
        ------
        ModuleNotFoundError
            If the torchcodec backend is selected without its extra installed.
        """
        # The overloads of __init__ tie BlockT to the backend, which the checker cannot see here.
        match self._backend:
            case AudioBackend.SOUNDFILE:
                return cast(AudioReader[BlockT], SoundFileAudioReader(audio_path, parameters))
            case AudioBackend.TORCHCODEC:
                reader_class = TorchCodecDependency.load_reader()
                return cast(
                    AudioReader[BlockT],
                    reader_class(audio_path, parameters, self._torchcodec_options),
                )

    def __repr__(self) -> str:
        return (
            f"AudioReaderFactory(backend={self._backend}, "
            + f"torchcodec_options={self._torchcodec_options})"
        )

from dataclasses import dataclass, field

from ..backend import AudioBackend
from ..types import AudioBlock
from .chunked_readers import SoundFileAudioReader
from .options import TorchCodecReadOptions
from .parameters import AudioReadParameters
from .reader import AudioReader
from .torchcodec_dependency import TorchCodecDependency


@dataclass(frozen=True)
class AudioReaderFactory:
    """
    Build readers for a backend chosen at runtime.

    Attributes
    ----------
    backend : AudioBackend
        Backend every built reader decodes with.
    torchcodec_options : TorchCodecReadOptions
        Options applied when `backend` is ``AudioBackend.TORCHCODEC``.
    """

    backend: AudioBackend = AudioBackend.SOUNDFILE
    torchcodec_options: TorchCodecReadOptions = field(default_factory=TorchCodecReadOptions)

    def build(self, audio_path: str, parameters: AudioReadParameters) -> AudioReader[AudioBlock]:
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
        AudioReader[AudioBlock]
            A reader yielding `NumpyAudioBlock` for soundfile and
            `TensorAudioBlock` for torchcodec.

        Raises
        ------
        ModuleNotFoundError
            If the torchcodec backend is selected without its extra installed.
        """
        match self.backend:
            case AudioBackend.SOUNDFILE:
                return SoundFileAudioReader(audio_path, parameters)
            case AudioBackend.TORCHCODEC:
                reader_class = TorchCodecDependency.load_reader()
                return reader_class(audio_path, parameters, self.torchcodec_options)

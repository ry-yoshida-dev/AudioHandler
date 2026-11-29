from dataclasses import dataclass

from ..file_format import AudioFileFormat
from ..sample_encoding import SampleEncoding


@dataclass(frozen=True)
class SoundFileWriteOptions:
    """
    Settings specific to `SoundFileAudioWriter`.

    Attributes
    ----------
    file_format : AudioFileFormat | None
        Container format; ``None`` infers it from the output extension.
    sample_encoding : SampleEncoding | None
        Sample storage of WAV and FLAC; ``None`` uses the format's default
        (16-bit PCM for both). OGG and MP3 take no encoding.
    """

    file_format: AudioFileFormat | None = None
    sample_encoding: SampleEncoding | None = None

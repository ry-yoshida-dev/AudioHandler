from __future__ import annotations

from enum import Enum
from pathlib import Path


class AudioFileFormat(Enum):
    """
    Container format of a written audio file.

    Attributes
    ----------
    WAV
        Uncompressed RIFF WAVE.
    FLAC
        Lossless FLAC.
    OGG
        Ogg Vorbis.
    MP3
        MPEG-1/2 Audio Layer III.
    """

    WAV = "wav"
    FLAC = "flac"
    OGG = "ogg"
    MP3 = "mp3"

    @classmethod
    def from_path(cls, path: str) -> AudioFileFormat:
        """
        Infer the format from a file extension.

        Parameters
        ----------
        path : str
            Path whose extension names the format, in any case.

        Returns
        -------
        AudioFileFormat
            The format the extension names.

        Raises
        ------
        ValueError
            If the extension names no supported format.
        """
        extension = Path(path).suffix.removeprefix(".").lower()
        formats_by_extension = {file_format.value: file_format for file_format in cls}
        if extension not in formats_by_extension:
            raise ValueError(
                f"Cannot infer the audio format from the extension of {path}; "
                + f"supported extensions are {', '.join(formats_by_extension)}"
            )
        return formats_by_extension[extension]

from types import TracebackType
from typing import Self

import numpy as np
import soundfile

from ...types import NumpyAudioBlock
from ..file_format import AudioFileFormat
from ..options.soundfile import SoundFileWriteOptions
from ..parameters import AudioWriteParameters
from ..sample_encoding import SampleEncoding


class SoundFileAudioWriter:
    """
    Write `NumpyAudioBlock` blocks into an audio file with `soundfile`.

    Implements `AudioWriter[NumpyAudioBlock]`. The file is created when the
    writer is, and finalized by `release`.

    Attributes
    ----------
    options : SoundFileWriteOptions
        Container format and sample encoding.
    file_format : AudioFileFormat
        Format actually written, after inferring it from the extension.
    """

    def __init__(
        self,
        output_path: str,
        parameters: AudioWriteParameters,
        options: SoundFileWriteOptions = SoundFileWriteOptions(),
    ) -> None:
        """
        Create the output file.

        Parameters
        ----------
        output_path : str
            Destination path; an existing file is overwritten.
        parameters : AudioWriteParameters
            Sample rate and channel count of the file.
        options : SoundFileWriteOptions, optional
            Container format and sample encoding, by default inferred from the
            extension with the format's default encoding.

        Raises
        ------
        ValueError
            If the format cannot be inferred, or does not take the encoding.
        soundfile.LibsndfileError
            If libsndfile cannot create the file.
        """
        file_format = (
            AudioFileFormat.from_path(output_path)
            if options.file_format is None
            else options.file_format
        )
        format_name = self._format_name(file_format)
        subtype = (
            None if options.sample_encoding is None else self._subtype(options.sample_encoding)
        )
        if subtype is not None and not soundfile.check_format(format_name, subtype):
            raise ValueError(
                f"The {file_format.value} format does not take the "
                + f"{options.sample_encoding} encoding"
            )
        self.options: SoundFileWriteOptions = options
        self.file_format: AudioFileFormat = file_format
        self._output_path: str = output_path
        self._parameters: AudioWriteParameters = parameters
        self._written_sample_count: int = 0
        self._sound_file: soundfile.SoundFile | None = soundfile.SoundFile(
            output_path,
            mode="w",
            samplerate=parameters.sample_rate,
            channels=parameters.channel_count,
            format=format_name,
            subtype=subtype,
        )

    @property
    def output_path(self) -> str:
        """
        Return the destination path.

        Returns
        -------
        str
            Path the audio is written to.
        """
        return self._output_path

    @property
    def parameters(self) -> AudioWriteParameters:
        """
        Return the output settings.

        Returns
        -------
        AudioWriteParameters
            Sample rate and channel count of the file.
        """
        return self._parameters

    @property
    def written_sample_count(self) -> int:
        """
        Return how many samples per channel have been written.

        Returns
        -------
        int
            Total length of the blocks accepted by `write`.
        """
        return self._written_sample_count

    def write(self, block: NumpyAudioBlock) -> None:
        """
        Append one block to the file.

        Parameters
        ----------
        block : NumpyAudioBlock
            Float samples of shape ``(channel_count, samples)``, nominally in
            ``[-1, 1]``; integer encodings clip values outside that range.

        Raises
        ------
        ValueError
            If the block is not a two-dimensional float array with the
            writer's channel count.
        RuntimeError
            If the writer has been released.
        """
        if block.ndim != 2 or block.shape[0] != self._parameters.channel_count:
            raise ValueError(
                f"block must have shape ({self._parameters.channel_count}, samples), "
                + f"got {block.shape}"
            )
        if not np.issubdtype(block.dtype, np.floating):
            raise ValueError(f"block must have a floating dtype, got {block.dtype}")
        if self._sound_file is None:
            raise RuntimeError("The writer has already been released")
        self._sound_file.write(block.T)
        self._written_sample_count += block.shape[1]

    def release(self) -> None:
        """
        Flush pending samples and finalize the file.
        """
        if self._sound_file is not None:
            self._sound_file.close()
            self._sound_file = None

    def __enter__(self) -> Self:
        """
        Enter a context that releases the writer on exit.

        Returns
        -------
        Self
            This writer.
        """
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """
        Release the writer.
        """
        self.release()

    @staticmethod
    def _format_name(file_format: AudioFileFormat) -> str:
        """
        Return the libsndfile name of a container format.

        Parameters
        ----------
        file_format : AudioFileFormat
            Format to name.

        Returns
        -------
        str
            Major format name `soundfile` accepts.
        """
        match file_format:
            case AudioFileFormat.WAV:
                return "WAV"
            case AudioFileFormat.FLAC:
                return "FLAC"
            case AudioFileFormat.OGG:
                return "OGG"
            case AudioFileFormat.MP3:
                return "MP3"

    @staticmethod
    def _subtype(sample_encoding: SampleEncoding) -> str:
        """
        Return the libsndfile name of a sample encoding.

        Parameters
        ----------
        sample_encoding : SampleEncoding
            Encoding to name.

        Returns
        -------
        str
            Subtype name `soundfile` accepts.
        """
        match sample_encoding:
            case SampleEncoding.PCM_16:
                return "PCM_16"
            case SampleEncoding.PCM_24:
                return "PCM_24"
            case SampleEncoding.PCM_32:
                return "PCM_32"
            case SampleEncoding.FLOAT:
                return "FLOAT"
            case SampleEncoding.DOUBLE:
                return "DOUBLE"

    def __str__(self) -> str:
        return (
            f"SoundFileAudioWriter(output_path={self._output_path}, "
            + f"parameters={self._parameters}, file_format={self.file_format})"
        )

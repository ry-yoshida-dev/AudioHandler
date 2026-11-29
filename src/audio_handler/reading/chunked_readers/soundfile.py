from typing import override

import numpy as np
import soundfile

from ...metadata import AudioMetadata
from ...types import NumpyAudioBlock
from ..chunked_reader import ChunkedAudioReader
from ..parameters import AudioReadParameters


class SoundFileAudioReader(ChunkedAudioReader[NumpyAudioBlock]):
    """
    Read `NumpyAudioBlock` blocks from an audio file with `soundfile`.

    Blocks are C-contiguous float32 arrays of shape ``(channel_count, samples)``
    at the file's own sample rate.

    Attributes
    ----------
    audio_path : str
        Path to the audio file.
    parameters : AudioReadParameters
        Blocks yielded by iteration.
    """

    def __init__(self, audio_path: str, parameters: AudioReadParameters) -> None:
        """
        Open the audio file.

        Parameters
        ----------
        audio_path : str
            Path to the audio file, in a format libsndfile reads (e.g. WAV,
            FLAC, OGG, MP3).
        parameters : AudioReadParameters
            Blocks yielded by iteration.

        Raises
        ------
        FileNotFoundError
            If the file does not exist.
        soundfile.LibsndfileError
            If libsndfile cannot open the file.
        """
        self._sound_file: soundfile.SoundFile | None = None
        super().__init__(audio_path, parameters)

    @override
    def _open(self) -> AudioMetadata:
        sound_file = soundfile.SoundFile(self.audio_path)
        self._sound_file = sound_file
        return AudioMetadata(
            sample_count=sound_file.frames,
            sample_rate=sound_file.samplerate,
            channel_count=sound_file.channels,
        )

    @override
    def _decode(self, start_sample: int, stop_sample: int) -> NumpyAudioBlock:
        sound_file = self._require_sound_file()
        if sound_file.tell() != start_sample:
            # libsndfile's Vorbis decoder returns wrong samples when seeking forward after a read,
            # while a freshly opened file seeks exactly; reopening costs well under a millisecond.
            sound_file.close()
            sound_file = soundfile.SoundFile(self.audio_path)
            self._sound_file = sound_file
            sound_file.seek(start_sample)
        samples = sound_file.read(stop_sample - start_sample, dtype="float32", always_2d=True)
        block: NumpyAudioBlock = np.ascontiguousarray(samples.T, dtype=np.float32)
        return block

    @override
    def _close(self) -> None:
        if self._sound_file is not None:
            self._sound_file.close()
            self._sound_file = None

    @override
    @staticmethod
    def _length(block: NumpyAudioBlock) -> int:
        return int(block.shape[1])

    @override
    @staticmethod
    def _slice(block: NumpyAudioBlock, start: int, stop: int) -> NumpyAudioBlock:
        return block[:, start:stop].copy()

    @override
    @staticmethod
    def _concatenate(head: NumpyAudioBlock, tail: NumpyAudioBlock) -> NumpyAudioBlock:
        return np.concatenate([head, tail], axis=1)

    @override
    @staticmethod
    def _pad(block: NumpyAudioBlock, block_length: int) -> NumpyAudioBlock:
        missing_count = block_length - block.shape[1]
        if missing_count <= 0:
            return block
        return np.pad(block, ((0, 0), (0, missing_count)))

    def _require_sound_file(self) -> soundfile.SoundFile:
        """
        Return the open file.

        Returns
        -------
        soundfile.SoundFile
            The file opened by `_open`.

        Raises
        ------
        RuntimeError
            If the file has been closed.
        """
        if self._sound_file is None:
            raise RuntimeError("The reader has already been released")
        return self._sound_file

    def __str__(self) -> str:
        return f"SoundFileAudioReader(audio_path={self.audio_path}, metadata={self._metadata})"

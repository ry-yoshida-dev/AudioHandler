from dataclasses import replace
from typing import override

from audio_handler import AudioMetadata, SoundFileAudioReader


class OverreportedLengthAudioReader(SoundFileAudioReader):
    """
    Reader whose metadata reports more samples than the stream holds.

    Stands in for a compressed stream whose container duration overstates its length.
    """

    EXTRA_SAMPLE_COUNT: int = 150

    @override
    def _open(self) -> AudioMetadata:
        metadata = super()._open()
        return replace(metadata, sample_count=metadata.sample_count + self.EXTRA_SAMPLE_COUNT)

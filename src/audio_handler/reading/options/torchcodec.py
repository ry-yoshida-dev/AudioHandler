from dataclasses import dataclass


@dataclass(frozen=True)
class TorchCodecReadOptions:
    """
    Settings specific to `TorchCodecAudioReader`.

    Attributes
    ----------
    stream_index : int | None
        Index of the audio stream to decode; ``None`` picks the best audio
        stream, which also selects the audio track of a video file.
    sample_rate : int | None
        Rate to resample to while decoding; ``None`` keeps the stream's rate.
    channel_count : int | None
        Channel count to convert to while decoding (e.g. ``1`` downmixes to
        mono); ``None`` keeps the stream's channels.
    """

    stream_index: int | None = None
    sample_rate: int | None = None
    channel_count: int | None = None

    def __post_init__(self) -> None:
        """
        Validate the options.

        Raises
        ------
        ValueError
            If any option is out of range.
        """
        if self.stream_index is not None and self.stream_index < 0:
            raise ValueError(f"stream_index must be non-negative, got {self.stream_index}")
        if self.sample_rate is not None and self.sample_rate < 1:
            raise ValueError(f"sample_rate must be at least 1, got {self.sample_rate}")
        if self.channel_count is not None and self.channel_count < 1:
            raise ValueError(f"channel_count must be at least 1, got {self.channel_count}")

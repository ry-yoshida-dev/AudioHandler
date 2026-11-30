from dataclasses import dataclass


@dataclass(frozen=True)
class AudioMetadata:
    """
    Stream properties of one audio file, as a reader delivers its samples.

    Attributes
    ----------
    sample_count : int
        Number of samples per channel. Exact for `soundfile`; for `torchcodec`,
        the stream duration bounded by where decoding its last second ends, so
        samples a container counts but the decoder drops, such as the Ogg Opus
        pre-skip, are left out; a reader shortens it further once decoding finds
        the stream ending earlier still.
    sample_rate : int
        Samples per second per channel.
    channel_count : int
        Number of channels.
    """

    sample_count: int
    sample_rate: int
    channel_count: int

    def __post_init__(self) -> None:
        """
        Validate the metadata.

        Raises
        ------
        ValueError
            If any value is out of range.
        """
        if self.sample_count < 0:
            raise ValueError(f"sample_count must be non-negative, got {self.sample_count}")
        if self.sample_rate < 1:
            raise ValueError(f"sample_rate must be at least 1, got {self.sample_rate}")
        if self.channel_count < 1:
            raise ValueError(f"channel_count must be at least 1, got {self.channel_count}")

    @property
    def duration_seconds(self) -> float:
        """
        Return the duration of the audio.

        Returns
        -------
        float
            `sample_count` divided by `sample_rate`.
        """
        return self.sample_count / self.sample_rate

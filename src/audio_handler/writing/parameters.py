from dataclasses import dataclass


@dataclass(frozen=True)
class AudioWriteParameters:
    """
    Output settings shared by every writer backend.

    Attributes
    ----------
    sample_rate : int
        Samples per second per channel.
    channel_count : int
        Number of channels every written block has.
    """

    sample_rate: int
    channel_count: int

    def __post_init__(self) -> None:
        """
        Validate the parameters.

        Raises
        ------
        ValueError
            If any parameter is out of range.
        """
        if self.sample_rate < 1:
            raise ValueError(f"sample_rate must be at least 1, got {self.sample_rate}")
        if self.channel_count < 1:
            raise ValueError(f"channel_count must be at least 1, got {self.channel_count}")

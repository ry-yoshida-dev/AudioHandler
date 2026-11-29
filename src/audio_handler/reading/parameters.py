from dataclasses import dataclass

from .last_block_policy import LastBlockPolicy


@dataclass(frozen=True)
class AudioReadParameters:
    """
    Which blocks a reader yields while iterating, independent of the backend.

    Attributes
    ----------
    block_size : int
        Samples per channel in each yielded block.
    hop_size : int | None
        Distance in samples between the starts of consecutive blocks; ``None``
        means `block_size`, so blocks neither overlap nor leave gaps.
    start_sample : int
        Index of the first sample of the first block.
    stop_sample : int | None
        Exclusive upper bound on the samples blocks contain; ``None`` reads to
        the end of the audio.
    last_block_policy : LastBlockPolicy
        Treatment of a final block that runs past the end.
    decode_chunk_sample_count : int
        Samples per channel decoded per call while iterating. Blocks are cut
        from the decoded chunk, so larger chunks amortize the per-call cost of
        small blocks at the price of memory.
    """

    block_size: int
    hop_size: int | None = None
    start_sample: int = 0
    stop_sample: int | None = None
    last_block_policy: LastBlockPolicy = LastBlockPolicy.DROP
    decode_chunk_sample_count: int = 65536

    def __post_init__(self) -> None:
        """
        Validate the parameters.

        Raises
        ------
        ValueError
            If any parameter is out of range.
        """
        if self.block_size < 1:
            raise ValueError(f"block_size must be at least 1, got {self.block_size}")
        if self.hop_size is not None and self.hop_size < 1:
            raise ValueError(f"hop_size must be at least 1, got {self.hop_size}")
        if self.start_sample < 0:
            raise ValueError(f"start_sample must be non-negative, got {self.start_sample}")
        if self.stop_sample is not None and self.stop_sample < self.start_sample:
            raise ValueError(
                f"stop_sample ({self.stop_sample}) must not be less than "
                + f"start_sample ({self.start_sample})"
            )
        if self.decode_chunk_sample_count < 1:
            raise ValueError(
                "decode_chunk_sample_count must be at least 1, "
                + f"got {self.decode_chunk_sample_count}"
            )

    @property
    def step(self) -> int:
        """
        Return the distance between consecutive block starts.

        Returns
        -------
        int
            `hop_size`, or `block_size` when `hop_size` is ``None``.
        """
        return self.block_size if self.hop_size is None else self.hop_size

    def end_sample(self, sample_count: int) -> int:
        """
        Return the exclusive end of the samples iteration reads.

        Parameters
        ----------
        sample_count : int
            Sample count of the audio.

        Returns
        -------
        int
            The smaller of `sample_count` and `stop_sample`.
        """
        return sample_count if self.stop_sample is None else min(sample_count, self.stop_sample)

    def block_starts(self, sample_count: int) -> range:
        """
        Return the first sample index of every block a full iteration yields.

        Parameters
        ----------
        sample_count : int
            Sample count of the audio.

        Returns
        -------
        range
            Block starts in ascending order. Under ``DROP`` every block fits
            before the end; otherwise the last block is the first one reaching it.
        """
        available_count = self.end_sample(sample_count) - self.start_sample
        if available_count <= 0:
            return range(0)
        match self.last_block_policy:
            case LastBlockPolicy.DROP:
                if available_count < self.block_size:
                    return range(0)
                block_count = (available_count - self.block_size) // self.step + 1
            case LastBlockPolicy.PAD | LastBlockPolicy.KEEP:
                overhang_count = max(available_count - self.block_size, 0)
                block_count = -(-overhang_count // self.step) + 1
        return range(self.start_sample, self.start_sample + block_count * self.step, self.step)

from enum import Enum


class LastBlockPolicy(Enum):
    """
    How iteration treats the final block when fewer than `block_size` samples remain.

    Attributes
    ----------
    DROP
        Skip it, so every yielded block has exactly `block_size` samples.
    PAD
        Yield it padded with trailing zeros to `block_size` samples.
    KEEP
        Yield it shortened to the remaining samples.
    """

    DROP = "drop"
    PAD = "pad"
    KEEP = "keep"

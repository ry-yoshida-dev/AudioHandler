from enum import Enum


class SampleEncoding(Enum):
    """
    How an uncompressed or lossless format stores each sample.

    Attributes
    ----------
    PCM_16
        Signed 16-bit integer.
    PCM_24
        Signed 24-bit integer.
    PCM_32
        Signed 32-bit integer.
    FLOAT
        32-bit floating point.
    DOUBLE
        64-bit floating point.
    """

    PCM_16 = "pcm_16"
    PCM_24 = "pcm_24"
    PCM_32 = "pcm_32"
    FLOAT = "float"
    DOUBLE = "double"

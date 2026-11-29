from enum import Enum


class AudioBackend(Enum):
    """
    Library an audio file is decoded with.

    Attributes
    ----------
    SOUNDFILE
        `soundfile` (libsndfile). Sample-accurate seeking over WAV, FLAC, OGG
        and MP3 without FFmpeg; blocks are `NumpyAudioBlock` arrays.
    TORCHCODEC
        `torchcodec` (FFmpeg). Every format FFmpeg reads, including the audio
        stream of a video file, with optional resampling and channel
        conversion while decoding; blocks are `TensorAudioBlock` tensors.
    """

    SOUNDFILE = "soundfile"
    TORCHCODEC = "torchcodec"

from typing import Final, override

import torch
from torchcodec.decoders import AudioDecoder

from ...metadata import AudioMetadata
from ...types import TensorAudioBlock
from ..chunked_reader import ChunkedAudioReader
from ..options.torchcodec import TorchCodecReadOptions
from ..parameters import AudioReadParameters

# Longer than any codec frame, so the tail decoded at opening reaches the last decoded sample.
TAIL_SECONDS: Final[float] = 1.0


class TorchCodecAudioReader(ChunkedAudioReader[TensorAudioBlock]):
    """
    Read `TensorAudioBlock` blocks from an audio stream with `torchcodec`.

    Blocks are float32 CPU tensors of shape ``(channel_count, samples)``,
    resampled and channel-converted as `TorchCodecReadOptions` asks. Sample
    indices count from the first sample of the stream, so container offsets
    such as the MP3 encoder delay never shift them.

    Attributes
    ----------
    audio_path : str
        Path to the audio or video file.
    parameters : AudioReadParameters
        Blocks yielded by iteration.
    options : TorchCodecReadOptions
        Stream selection and conversion settings.
    """

    def __init__(
        self,
        audio_path: str,
        parameters: AudioReadParameters,
        options: TorchCodecReadOptions = TorchCodecReadOptions(),
    ) -> None:
        """
        Open the audio stream.

        Parameters
        ----------
        audio_path : str
            Path to a file FFmpeg reads, including a video with an audio stream.
        parameters : AudioReadParameters
            Blocks yielded by iteration.
        options : TorchCodecReadOptions, optional
            Stream selection and conversion settings, by default the best audio
            stream at its own rate and channels.

        Raises
        ------
        FileNotFoundError
            If the file does not exist.
        RuntimeError
            If `torchcodec` cannot open the stream or determine its sample
            rate, channel count or duration.
        """
        self.options: TorchCodecReadOptions = options
        self._decoder: AudioDecoder | None = None
        self._stream_begin_seconds: float = 0.0
        self._decoded_stop: int = 0
        super().__init__(audio_path, parameters)

    @override
    def _open(self) -> AudioMetadata:
        decoder = self._create_decoder()
        # The decoder's metadata describes the stream before conversion.
        stream = decoder.metadata
        if stream.sample_rate is None or stream.num_channels is None:
            raise RuntimeError(
                f"torchcodec cannot determine the sample rate or channel count: {self.audio_path}"
            )
        if stream.duration_seconds is None:
            raise RuntimeError(f"torchcodec cannot determine the duration: {self.audio_path}")
        sample_rate = (
            stream.sample_rate if self.options.sample_rate is None else self.options.sample_rate
        )
        channel_count = (
            stream.num_channels
            if self.options.channel_count is None
            else self.options.channel_count
        )
        self._decoder = decoder
        self._stream_begin_seconds = (
            0.0 if stream.begin_stream_seconds is None else stream.begin_stream_seconds
        )
        reported_count = round(stream.duration_seconds * sample_rate)
        return AudioMetadata(
            sample_count=self._decoded_sample_count(reported_count, sample_rate),
            sample_rate=sample_rate,
            channel_count=channel_count,
        )

    def _decoded_sample_count(self, reported_count: int, sample_rate: int) -> int:
        """
        Bound the length the container reports by where decoding ends.

        Containers may count samples the decoder drops, such as the pre-skip Ogg Opus
        headers include, or omit padding the decoder still delivers, such as the tail of
        the last AAC frame; the samples within both are the stream.

        Parameters
        ----------
        reported_count : int
            The length the container reports, at the output sample rate.
        sample_rate : int
            The output sample rate.

        Returns
        -------
        int
            The smaller of the reported length and the end of the decoded tail, or the
            reported length when no sample plays in the tail, which leaves the stream end
            to be found while reading.
        """
        if self._decoder is None:
            raise RuntimeError("The reader has already been released")
        tail_start = max(reported_count - round(TAIL_SECONDS * sample_rate), 0)
        # The decoder then stands at the end, so the next range read opens a fresh one.
        self._decoded_stop = reported_count
        try:
            tail = self._decoder.get_samples_played_in_range(
                start_seconds=self._stream_begin_seconds + tail_start / sample_rate
            )
        except RuntimeError:
            # No frame plays in the tail: the stream ends earlier still, which reading finds.
            return reported_count
        if tail.data.shape[1] == 0:
            return reported_count
        first_sample = round((tail.pts_seconds - self._stream_begin_seconds) * sample_rate)
        return min(reported_count, first_sample + tail.data.shape[1])

    @override
    def _decode(self, start_sample: int, stop_sample: int) -> TensorAudioBlock:
        if self._decoder is None:
            raise RuntimeError("The reader has already been released")
        if start_sample < self._decoded_stop:
            # FFmpeg's AAC decoder returns wrong samples after seeking back near the stream start
            # on a used decoder, while a fresh one is exact; creating one costs under a millisecond.
            self._decoder = self._create_decoder()
        sample_rate = self._metadata.sample_rate
        samples = self._decoder.get_samples_played_in_range(
            start_seconds=self._stream_begin_seconds + start_sample / sample_rate,
            stop_seconds=self._stream_begin_seconds + stop_sample / sample_rate,
        )
        self._decoded_stop = stop_sample
        # Seconds round-trip through floats, so align on the reported first sample.
        first_sample = round((samples.pts_seconds - self._stream_begin_seconds) * sample_rate)
        leading_count = max(start_sample - first_sample, 0)
        return samples.data[:, leading_count : leading_count + stop_sample - start_sample]

    @override
    def _close(self) -> None:
        self._decoder = None

    @override
    @staticmethod
    def _length(block: TensorAudioBlock) -> int:
        return block.shape[1]

    @override
    @staticmethod
    def _slice(block: TensorAudioBlock, start: int, stop: int) -> TensorAudioBlock:
        return block[:, start:stop].clone()

    @override
    @staticmethod
    def _concatenate(head: TensorAudioBlock, tail: TensorAudioBlock) -> TensorAudioBlock:
        return torch.cat([head, tail], dim=1)

    @override
    @staticmethod
    def _pad(block: TensorAudioBlock, block_length: int) -> TensorAudioBlock:
        missing_count = block_length - block.shape[1]
        if missing_count <= 0:
            return block
        return torch.nn.functional.pad(block, (0, missing_count))

    def _create_decoder(self) -> AudioDecoder:
        """
        Open a decoder on the configured stream.

        Returns
        -------
        AudioDecoder
            A decoder applying the configured resampling and channel conversion.
        """
        return AudioDecoder(
            self.audio_path,
            stream_index=self.options.stream_index,
            sample_rate=self.options.sample_rate,
            num_channels=self.options.channel_count,
        )

    def __str__(self) -> str:
        return (
            f"TorchCodecAudioReader(audio_path={self.audio_path}, options={self.options}, "
            + f"metadata={self._metadata})"
        )

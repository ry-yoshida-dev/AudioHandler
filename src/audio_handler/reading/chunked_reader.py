from abc import ABC, abstractmethod
from dataclasses import replace
from pathlib import Path
from types import TracebackType
from typing import Self

from ..metadata import AudioMetadata
from .last_block_policy import LastBlockPolicy
from .parameters import AudioReadParameters


class ChunkedAudioReader[BlockT](ABC):
    """
    Base of the readers that cut blocks from decoded chunks.

    Implements `AudioReader[BlockT]`. A reader is a single-pass iterator over the blocks its
    `AudioReadParameters` select; call `reset` to iterate again. Blocks have
    shape ``(channel_count, samples)`` and never share memory with the reader
    or with each other. Random access through `read_range` never disturbs the
    iteration position.

    Iteration decodes `decode_chunk_sample_count` samples per call into a
    chunk and cuts blocks from it. Refilling the chunk decodes only the
    samples after its end, so the decoder reads strictly forward while
    iterating, even when blocks overlap. Subclasses decode sample ranges and
    restore exact positioning when a range does not continue the previous one.

    When decoding reaches the end of a stream earlier than its reported
    length, the reader shortens `metadata.sample_count` to the real end, so
    iteration, `__len__` and `read_range` follow the samples that exist.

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
            Path to the audio file.
        parameters : AudioReadParameters
            Blocks yielded by iteration.

        Raises
        ------
        FileNotFoundError
            If the file does not exist.
        """
        if not Path(audio_path).is_file():
            raise FileNotFoundError(f"The audio file does not exist: {audio_path}")
        self.audio_path: str = audio_path
        self.parameters: AudioReadParameters = parameters
        self._metadata: AudioMetadata = self._open()
        self._block_starts: range = parameters.block_starts(self._metadata.sample_count)
        self._end_sample: int = parameters.end_sample(self._metadata.sample_count)
        self._next_block_position: int = 0
        self._last_block_start: int | None = None
        self._chunk: BlockT | None = None
        self._chunk_start: int = 0
        self._is_released: bool = False

    @property
    def metadata(self) -> AudioMetadata:
        """
        Return the stream properties of the audio as this reader delivers it.

        Returns
        -------
        AudioMetadata
            Sample count, sample rate and channel count.
        """
        return self._metadata

    @property
    def is_exhausted(self) -> bool:
        """
        Return whether iteration has no block left to yield.

        Returns
        -------
        bool
            True once the next `__next__` would raise `StopIteration`.
        """
        return self._next_block_position >= len(self._block_starts)

    @property
    def last_block_start(self) -> int | None:
        """
        Return the first sample index of the block most recently yielded or skipped.

        Returns
        -------
        int | None
            Sample index, or None before the first step.
        """
        return self._last_block_start

    def __iter__(self) -> Self:
        """
        Return the reader itself.

        Returns
        -------
        Self
            This reader.
        """
        return self

    def __next__(self) -> BlockT:
        """
        Return the next block and advance by the hop size.

        Returns
        -------
        BlockT
            The next block, shape ``(channel_count, samples)``.

        Raises
        ------
        StopIteration
            If no block is left.
        RuntimeError
            If the reader has been released.
        """
        self._require_open()
        if self.is_exhausted:
            raise StopIteration
        block_start = self._block_starts[self._next_block_position]
        chunk = self._require_chunk(
            block_start, min(block_start + self.parameters.block_size, self._end_sample)
        )
        if self.is_exhausted:
            # Decoding found the stream ending before this block's reported position.
            raise StopIteration
        self._advance()
        decoded_stop = min(block_start + self.parameters.block_size, self._end_sample)
        block = self._slice(
            chunk, block_start - self._chunk_start, decoded_stop - self._chunk_start
        )
        match self.parameters.last_block_policy:
            case LastBlockPolicy.PAD:
                return self._pad(block, self.parameters.block_size)
            case LastBlockPolicy.DROP | LastBlockPolicy.KEEP:
                return block

    def __len__(self) -> int:
        """
        Return the number of blocks a full iteration yields.

        Returns
        -------
        int
            Block count under the current parameters.
        """
        return len(self._block_starts)

    def skip(self) -> None:
        """
        Advance past the next block without decoding it.

        Raises
        ------
        StopIteration
            If no block is left.
        RuntimeError
            If the reader has been released.
        """
        self._require_open()
        self._advance()

    def reset(self) -> None:
        """
        Rewind iteration to `start_sample`.
        """
        self._next_block_position = 0
        self._last_block_start = None

    def read_range(self, start_sample: int, stop_sample: int) -> BlockT:
        """
        Return the samples in ``[start_sample, stop_sample)`` without advancing iteration.

        Parameters
        ----------
        start_sample : int
            Zero-based index of the first sample.
        stop_sample : int
            Exclusive index of the last sample.

        Returns
        -------
        BlockT
            The samples, shape ``(channel_count, stop_sample - start_sample)``.

        Raises
        ------
        ValueError
            If `stop_sample` is not greater than `start_sample`.
        IndexError
            If the range lies outside the audio, including past a stream end
            that decoding finds earlier than reported.
        RuntimeError
            If the reader has been released.
        """
        if stop_sample <= start_sample:
            raise ValueError(
                f"stop_sample ({stop_sample}) must be greater than start_sample ({start_sample})"
            )
        self._require_range_within_audio(start_sample, stop_sample)
        self._require_open()
        samples = self._decode_within_stream(start_sample, stop_sample)
        self._require_range_within_audio(start_sample, stop_sample)
        return samples

    def release(self) -> None:
        """
        Release every resource the reader holds.
        """
        if not self._is_released:
            self._close()
            self._chunk = None
            self._is_released = True

    def __enter__(self) -> Self:
        """
        Enter a context that releases the reader on exit.

        Returns
        -------
        Self
            This reader.
        """
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """
        Release the reader.
        """
        self.release()

    def _advance(self) -> int:
        """
        Move iteration to the next block.

        Returns
        -------
        int
            First sample index of the block moved past.

        Raises
        ------
        StopIteration
            If no block is left.
        """
        if self.is_exhausted:
            raise StopIteration
        block_start = self._block_starts[self._next_block_position]
        self._next_block_position += 1
        self._last_block_start = block_start
        return block_start

    def _require_chunk(self, start_sample: int, stop_sample: int) -> BlockT:
        """
        Return a decoded chunk covering ``[start_sample, stop_sample)``, refilling it if needed.

        Parameters
        ----------
        start_sample : int
            Index of the first sample the chunk must hold.
        stop_sample : int
            Exclusive index of the last sample the chunk must hold.

        Returns
        -------
        BlockT
            The chunk, starting at `_chunk_start`.
        """
        chunk = self._chunk
        chunk_stop = self._chunk_start if chunk is None else self._chunk_start + self._length(chunk)
        if chunk is not None and self._chunk_start <= start_sample and stop_sample <= chunk_stop:
            return chunk
        refill_stop = min(
            max(stop_sample, start_sample + self.parameters.decode_chunk_sample_count),
            self._end_sample,
        )
        if chunk is not None and self._chunk_start <= start_sample <= chunk_stop:
            # Keep the decoded tail and decode only what follows it, so overlapping blocks never
            # make the decoder step back.
            tail = self._slice(
                chunk, start_sample - self._chunk_start, chunk_stop - self._chunk_start
            )
            chunk = self._concatenate(tail, self._decode_within_stream(chunk_stop, refill_stop))
        else:
            chunk = self._decode_within_stream(start_sample, refill_stop)
        self._chunk = chunk
        self._chunk_start = start_sample
        return chunk

    def _decode_within_stream(self, start_sample: int, stop_sample: int) -> BlockT:
        """
        Decode ``[start_sample, stop_sample)``, shortening the audio where the stream ends early.

        Parameters
        ----------
        start_sample : int
            Index of the first sample, within the audio.
        stop_sample : int
            Exclusive index of the last sample, at most `sample_count`.

        Returns
        -------
        BlockT
            The decoded samples, shorter than requested only where the stream ends.
        """
        samples = self._decode(start_sample, stop_sample)
        stream_stop = start_sample + self._length(samples)
        if stream_stop < stop_sample:
            self._metadata = replace(self._metadata, sample_count=stream_stop)
            self._block_starts = self.parameters.block_starts(stream_stop)
            self._end_sample = self.parameters.end_sample(stream_stop)
        return samples

    def _require_range_within_audio(self, start_sample: int, stop_sample: int) -> None:
        """
        Raise when a sample range does not lie within the audio.

        Parameters
        ----------
        start_sample : int
            Index of the first sample.
        stop_sample : int
            Exclusive index of the last sample.

        Raises
        ------
        IndexError
            If the range lies outside ``[0, sample_count)``.
        """
        if start_sample < 0 or stop_sample > self._metadata.sample_count:
            raise IndexError(
                f"The range [{start_sample}, {stop_sample}) must lie within "
                + f"[0, {self._metadata.sample_count})"
            )

    def _require_open(self) -> None:
        """
        Raise when the reader has been released.

        Raises
        ------
        RuntimeError
            If the reader has been released.
        """
        if self._is_released:
            raise RuntimeError("The reader has already been released")

    @abstractmethod
    def _open(self) -> AudioMetadata:
        """
        Open `audio_path` for decoding.

        Returns
        -------
        AudioMetadata
            Stream properties of the samples `_decode` delivers.
        """

    @abstractmethod
    def _decode(self, start_sample: int, stop_sample: int) -> BlockT:
        """
        Decode the samples in ``[start_sample, stop_sample)`` into memory of their own.

        Parameters
        ----------
        start_sample : int
            Index of the first sample, within the audio.
        stop_sample : int
            Exclusive index of the last sample, at most `sample_count`.

        Returns
        -------
        BlockT
            The samples, shape ``(channel_count, stop_sample - start_sample)``,
            shorter only where the stream ends before its reported length.
        """

    @abstractmethod
    def _close(self) -> None:
        """
        Release the decoding resources opened by `_open`.
        """

    @staticmethod
    @abstractmethod
    def _length(block: BlockT) -> int:
        """
        Return the samples per channel of a block.

        Parameters
        ----------
        block : BlockT
            Block of shape ``(channel_count, samples)``.

        Returns
        -------
        int
            Its sample count.
        """

    @staticmethod
    @abstractmethod
    def _slice(block: BlockT, start: int, stop: int) -> BlockT:
        """
        Copy the samples ``[start, stop)`` of a block.

        Parameters
        ----------
        block : BlockT
            Block of shape ``(channel_count, samples)``.
        start : int
            First sample position within the block.
        stop : int
            Exclusive last sample position within the block.

        Returns
        -------
        BlockT
            The samples, sharing no memory with `block`.
        """

    @staticmethod
    @abstractmethod
    def _concatenate(head: BlockT, tail: BlockT) -> BlockT:
        """
        Join two blocks along the sample axis.

        Parameters
        ----------
        head : BlockT
            Earlier samples.
        tail : BlockT
            Later samples.

        Returns
        -------
        BlockT
            `head` followed by `tail`.
        """

    @staticmethod
    @abstractmethod
    def _pad(block: BlockT, block_length: int) -> BlockT:
        """
        Pad a block with trailing zeros.

        Parameters
        ----------
        block : BlockT
            Block of shape ``(channel_count, samples)``.
        block_length : int
            Samples per channel to pad to.

        Returns
        -------
        BlockT
            `block` itself when already long enough, otherwise a padded copy.
        """

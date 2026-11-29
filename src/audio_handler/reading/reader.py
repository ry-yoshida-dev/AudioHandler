from collections.abc import Iterator
from types import TracebackType
from typing import Protocol, Self, runtime_checkable

from ..metadata import AudioMetadata


@runtime_checkable
class AudioReader[BlockT](Protocol):
    """
    Sequential block reading and random-access range reading from one audio file.

    Every backend implements this surface, so backend-agnostic code never
    depends on which one is behind it. A reader is a single-pass iterator over
    the blocks selected by its `AudioReadParameters`; call `reset` to iterate
    again. Blocks have shape ``(channel_count, samples)``. Random access
    through `read_range` never disturbs the iteration position.
    """

    @property
    def metadata(self) -> AudioMetadata:
        """
        Return the stream properties of the audio as this reader delivers it.

        Returns
        -------
        AudioMetadata
            Sample count, sample rate and channel count.
        """
        ...

    @property
    def is_exhausted(self) -> bool:
        """
        Return whether iteration has no block left to yield.

        Returns
        -------
        bool
            True once the next `__next__` would raise `StopIteration`.
        """
        ...

    @property
    def last_block_start(self) -> int | None:
        """
        Return the first sample index of the block most recently yielded or skipped.

        Returns
        -------
        int | None
            Sample index, or None before the first step.
        """
        ...

    def __iter__(self) -> Iterator[BlockT]:
        """
        Return the reader itself.

        Returns
        -------
        Iterator[BlockT]
            This reader.
        """
        ...

    def __next__(self) -> BlockT:
        """
        Return the next block and advance by the hop size.

        Returns
        -------
        BlockT
            The next block.

        Raises
        ------
        StopIteration
            If no block is left.
        """
        ...

    def __len__(self) -> int:
        """
        Return the number of blocks a full iteration yields.

        Returns
        -------
        int
            Block count under the reader's parameters.
        """
        ...

    def skip(self) -> None:
        """
        Advance past the next block without decoding it.

        Raises
        ------
        StopIteration
            If no block is left.
        """
        ...

    def reset(self) -> None:
        """
        Rewind iteration to `start_sample`.
        """
        ...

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
            If the range lies outside the audio.
        """
        ...

    def release(self) -> None:
        """
        Release every resource the reader holds.
        """
        ...

    def __enter__(self) -> Self:
        """
        Enter a context that releases the reader on exit.

        Returns
        -------
        Self
            This reader.
        """
        ...

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """
        Release the reader.
        """
        ...

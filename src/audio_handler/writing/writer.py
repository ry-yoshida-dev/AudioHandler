from types import TracebackType
from typing import Protocol, Self, runtime_checkable

from .parameters import AudioWriteParameters


@runtime_checkable
class AudioWriter[BlockT](Protocol):
    """
    Sequential block encoding into one audio file.

    Every block has shape ``(channel_count, samples)`` with the channel count
    of the writer's `AudioWriteParameters`; blocks of any length are appended
    back to back.
    """

    @property
    def output_path(self) -> str:
        """
        Return the destination path.

        Returns
        -------
        str
            Path the audio is written to.
        """
        ...

    @property
    def parameters(self) -> AudioWriteParameters:
        """
        Return the output settings.

        Returns
        -------
        AudioWriteParameters
            Sample rate and channel count of the file.
        """
        ...

    @property
    def written_sample_count(self) -> int:
        """
        Return how many samples per channel have been written.

        Returns
        -------
        int
            Total length of the blocks accepted by `write`.
        """
        ...

    def write(self, block: BlockT) -> None:
        """
        Append one block to the file.

        Parameters
        ----------
        block : BlockT
            Samples of shape ``(channel_count, samples)``.
        """
        ...

    def release(self) -> None:
        """
        Flush pending samples and finalize the file.
        """
        ...

    def __enter__(self) -> Self:
        """
        Enter a context that releases the writer on exit.

        Returns
        -------
        Self
            This writer.
        """
        ...

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """
        Release the writer.
        """
        ...

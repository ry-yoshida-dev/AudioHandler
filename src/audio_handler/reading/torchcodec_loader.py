from __future__ import annotations

from importlib.util import find_spec
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .chunked_readers.torchcodec import TorchCodecAudioReader


class TorchCodecReaderLoader:
    """
    Import point of `TorchCodecAudioReader`, which needs the optional ``torchcodec`` extra.

    Importing the reader only on demand keeps `audio_handler` importable when
    the extra is not installed.
    """

    @staticmethod
    def load_reader() -> type[TorchCodecAudioReader]:
        """
        Import `TorchCodecAudioReader`.

        Returns
        -------
        type[TorchCodecAudioReader]
            The reader class.

        Raises
        ------
        ModuleNotFoundError
            If torch or torchcodec is not installed.
        """
        missing_modules = [name for name in ("torch", "torchcodec") if find_spec(name) is None]
        if missing_modules:
            raise ModuleNotFoundError(
                f"The torchcodec backend needs {', '.join(missing_modules)}; "
                + "install it with `pip install 'audio-handler[torchcodec]'`"
            )
        from .chunked_readers.torchcodec import TorchCodecAudioReader

        return TorchCodecAudioReader

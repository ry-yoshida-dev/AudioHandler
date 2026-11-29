import pytest

import audio_handler
from audio_handler import (
    AudioBackend,
    AudioReaderFactory,
    AudioReadParameters,
    TorchCodecDependency,
    TorchCodecReadOptions,
)
from audio_handler.reading import torchcodec_dependency

from .conftest import SAMPLE_COUNT, SAMPLE_RATE, to_numpy


class TestTorchCodecReader:
    def test_resampling_and_downmix_update_metadata(self, sample_audio_path: str) -> None:
        factory = AudioReaderFactory(
            backend=AudioBackend.TORCHCODEC,
            torchcodec_options=TorchCodecReadOptions(sample_rate=2 * SAMPLE_RATE, channel_count=1),
        )
        with factory.build(sample_audio_path, AudioReadParameters(block_size=256)) as reader:
            assert reader.metadata.sample_rate == 2 * SAMPLE_RATE
            assert reader.metadata.channel_count == 1
            assert reader.metadata.sample_count == 2 * SAMPLE_COUNT
            assert tuple(to_numpy(next(reader)).shape) == (1, 256)

    def test_package_exports_reader_lazily(self) -> None:
        assert audio_handler.TorchCodecAudioReader is TorchCodecDependency.load_reader()

    def test_missing_extra_is_reported(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def find_nothing(name: str) -> None:
            return None

        monkeypatch.setattr(torchcodec_dependency, "find_spec", find_nothing)
        with pytest.raises(ModuleNotFoundError, match=r"audio-handler\[torchcodec\]"):
            TorchCodecDependency.load_reader()

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"stream_index": -1},
            {"sample_rate": 0},
            {"channel_count": 0},
        ],
    )
    def test_options_reject_out_of_range(self, kwargs: dict[str, int]) -> None:
        with pytest.raises(ValueError):
            TorchCodecReadOptions(**kwargs)

import shutil
import subprocess

import numpy as np
import pytest
import soundfile

import audio_handler
from audio_handler import (
    AudioBackend,
    AudioReaderFactory,
    AudioReadParameters,
    TorchCodecReaderLoader,
    TorchCodecReadOptions,
)
from audio_handler.reading import torchcodec_loader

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

    def test_downmix_averages_the_channels(self, sample_audio_path: str) -> None:
        # The channels of the sample are negations of each other.
        factory = AudioReaderFactory(
            backend=AudioBackend.TORCHCODEC,
            torchcodec_options=TorchCodecReadOptions(channel_count=1),
        )
        with factory.build(sample_audio_path, AudioReadParameters(block_size=10)) as reader:
            downmixed = to_numpy(reader.read_range(0, SAMPLE_COUNT))
        assert downmixed.shape == (1, SAMPLE_COUNT)
        np.testing.assert_allclose(downmixed, 0.0, atol=1e-6)

    def test_resampling_keeps_the_time_of_every_sample(self, sample_audio_path: str) -> None:
        options = TorchCodecReadOptions(sample_rate=2 * SAMPLE_RATE)
        factory = AudioReaderFactory(AudioBackend.TORCHCODEC, options)
        assert factory.torchcodec_options is options
        with factory.build(sample_audio_path, AudioReadParameters(block_size=10)) as reader:
            resampled = to_numpy(reader.read_range(400, 1600))
        # The sample values are a ramp of their indices, so half steps give half indices.
        expected = np.arange(400, 1600) / 2 / SAMPLE_COUNT
        np.testing.assert_allclose(resampled[0], expected, atol=2e-3)
        np.testing.assert_allclose(resampled[1], -expected, atol=2e-3)

    def test_package_exports_reader_lazily(self) -> None:
        assert audio_handler.TorchCodecAudioReader is TorchCodecReaderLoader.load_reader()

    def test_missing_extra_is_reported(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def find_nothing(name: str) -> None:
            return None

        monkeypatch.setattr(torchcodec_loader, "find_spec", find_nothing)
        with pytest.raises(ModuleNotFoundError, match=r"audio-handler\[torchcodec\]"):
            TorchCodecReaderLoader.load_reader()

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


@pytest.fixture(scope="module")
def two_stream_path(tmp_path_factory: pytest.TempPathFactory) -> str:
    """
    Write a Matroska file of a stream holding 0.25 and a mono stream holding 0.5.

    Returns
    -------
    str
        Path to the file.
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("needs the ffmpeg command")
    directory = tmp_path_factory.mktemp("streams")
    inputs: list[str] = []
    for level, channel_count in ((0.25, 2), (0.5, 1)):
        path = directory / f"{level}.wav"
        samples = np.full((SAMPLE_RATE, channel_count), level, dtype=np.float32)
        soundfile.write(path, samples, SAMPLE_RATE, subtype="FLOAT")
        inputs += ["-i", str(path)]
    output_path = str(directory / "streams.mkv")
    mapping = ["-map", "0:a", "-map", "1:a", "-c", "copy"]
    subprocess.run([ffmpeg, "-loglevel", "error", *inputs, *mapping, output_path], check=True)
    return output_path


class TestStreamSelection:
    @pytest.mark.parametrize(
        ("stream_index", "level", "channel_count"), [(0, 0.25, 2), (1, 0.5, 1)]
    )
    def test_reads_the_chosen_stream(
        self, two_stream_path: str, stream_index: int, level: float, channel_count: int
    ) -> None:
        factory = AudioReaderFactory(
            backend=AudioBackend.TORCHCODEC,
            torchcodec_options=TorchCodecReadOptions(stream_index=stream_index),
        )
        with factory.build(two_stream_path, AudioReadParameters(block_size=100)) as reader:
            assert reader.metadata.channel_count == channel_count
            assert reader.metadata.sample_count == SAMPLE_RATE
            block = to_numpy(next(reader))
        np.testing.assert_array_equal(block, np.full((channel_count, 100), level))

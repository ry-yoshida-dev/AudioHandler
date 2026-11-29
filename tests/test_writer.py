from pathlib import Path

import numpy as np
import pytest

from audio_handler import (
    AudioFileFormat,
    AudioReadParameters,
    AudioWriteParameters,
    AudioWriter,
    SampleEncoding,
    SoundFileAudioReader,
    SoundFileAudioWriter,
    SoundFileWriteOptions,
)

from .conftest import CHANNEL_COUNT, SAMPLE_COUNT, SAMPLE_RATE, encoded_samples, output_path_in

PARAMETERS: AudioWriteParameters = AudioWriteParameters(
    sample_rate=SAMPLE_RATE, channel_count=CHANNEL_COUNT
)


def read_back(path: str) -> np.ndarray[tuple[int, int], np.dtype[np.float32]]:
    with SoundFileAudioReader(path, AudioReadParameters(block_size=1)) as reader:
        assert reader.metadata.sample_rate == SAMPLE_RATE
        return reader.read_range(0, reader.metadata.sample_count)


class TestSoundFileAudioWriter:
    def test_implements_protocol(self, tmp_path: Path) -> None:
        with SoundFileAudioWriter(output_path_in(tmp_path, "a.wav"), PARAMETERS) as writer:
            assert isinstance(writer, AudioWriter)

    def test_float_wav_round_trip_is_exact(self, tmp_path: Path) -> None:
        path = output_path_in(tmp_path, "round_trip.wav")
        options = SoundFileWriteOptions(sample_encoding=SampleEncoding.FLOAT)
        with SoundFileAudioWriter(path, PARAMETERS, options) as writer:
            writer.write(encoded_samples(0, 600))
            writer.write(encoded_samples(600, SAMPLE_COUNT))
            assert writer.written_sample_count == SAMPLE_COUNT
            assert writer.file_format is AudioFileFormat.WAV
        np.testing.assert_array_equal(read_back(path), encoded_samples(0, SAMPLE_COUNT))

    @pytest.mark.parametrize("name", ["a.flac", "a.ogg", "a.mp3", "A.WAV"])
    def test_lossy_and_lossless_formats_round_trip(self, tmp_path: Path, name: str) -> None:
        path = output_path_in(tmp_path, name)
        samples = encoded_samples(0, SAMPLE_COUNT) * 0.5
        with SoundFileAudioWriter(path, PARAMETERS) as writer:
            writer.write(samples)
        assert read_back(path).shape[0] == CHANNEL_COUNT

    def test_explicit_format_overrides_extension(self, tmp_path: Path) -> None:
        path = output_path_in(tmp_path, "audio.bin")
        options = SoundFileWriteOptions(file_format=AudioFileFormat.FLAC)
        with SoundFileAudioWriter(path, PARAMETERS, options) as writer:
            writer.write(encoded_samples(0, 10) * 0.5)
        assert read_back(path).shape == (CHANNEL_COUNT, 10)

    def test_unknown_extension(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="extension"):
            SoundFileAudioWriter(output_path_in(tmp_path, "audio.bin"), PARAMETERS)

    def test_format_rejects_incompatible_encoding(self, tmp_path: Path) -> None:
        options = SoundFileWriteOptions(sample_encoding=SampleEncoding.PCM_16)
        with pytest.raises(ValueError, match="encoding"):
            SoundFileAudioWriter(output_path_in(tmp_path, "a.ogg"), PARAMETERS, options)

    @pytest.mark.parametrize(
        "block",
        [
            np.zeros((3, 10), dtype=np.float32),
            np.zeros(10, dtype=np.float32),
            np.zeros((CHANNEL_COUNT, 10), dtype=np.int16),
        ],
        ids=["channels", "ndim", "dtype"],
    )
    def test_rejects_invalid_block(self, tmp_path: Path, block: np.ndarray) -> None:
        with (
            SoundFileAudioWriter(output_path_in(tmp_path, "a.wav"), PARAMETERS) as writer,
            pytest.raises(ValueError),
        ):
            writer.write(block)

    def test_released_writer_refuses_blocks(self, tmp_path: Path) -> None:
        writer = SoundFileAudioWriter(output_path_in(tmp_path, "a.wav"), PARAMETERS)
        writer.release()
        writer.release()
        with pytest.raises(RuntimeError):
            writer.write(encoded_samples(0, 10))

    @pytest.mark.parametrize(
        "kwargs", [{"sample_rate": 0, "channel_count": 1}, {"sample_rate": 1, "channel_count": 0}]
    )
    def test_parameters_reject_out_of_range(self, kwargs: dict[str, int]) -> None:
        with pytest.raises(ValueError):
            AudioWriteParameters(**kwargs)

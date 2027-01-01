from pathlib import Path

import numpy as np
import pytest
import soundfile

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

    @pytest.mark.parametrize(
        ("name", "encoding", "subtype", "tolerance"),
        [
            ("a.wav", None, "PCM_16", 2**-15),
            ("a.wav", SampleEncoding.PCM_16, "PCM_16", 2**-15),
            ("a.wav", SampleEncoding.PCM_24, "PCM_24", 2**-23),
            ("a.wav", SampleEncoding.PCM_32, "PCM_32", 2**-24),
            ("a.wav", SampleEncoding.FLOAT, "FLOAT", 0.0),
            ("a.wav", SampleEncoding.DOUBLE, "DOUBLE", 0.0),
            ("a.flac", None, "PCM_16", 2**-15),
            ("a.flac", SampleEncoding.PCM_24, "PCM_24", 2**-23),
        ],
    )
    def test_samples_are_stored_in_the_chosen_encoding(
        self,
        tmp_path: Path,
        name: str,
        encoding: SampleEncoding | None,
        subtype: str,
        tolerance: float,
    ) -> None:
        path = output_path_in(tmp_path, name)
        samples = encoded_samples(0, SAMPLE_COUNT)
        options = SoundFileWriteOptions(sample_encoding=encoding)
        with SoundFileAudioWriter(path, PARAMETERS, options) as writer:
            writer.write(samples)
        assert soundfile.info(path).subtype == subtype
        np.testing.assert_allclose(read_back(path), samples, rtol=0, atol=tolerance)

    @pytest.mark.parametrize(
        ("name", "encoding"),
        [
            ("a.flac", SampleEncoding.FLOAT),
            ("a.flac", SampleEncoding.PCM_32),
            ("a.mp3", SampleEncoding.PCM_16),
        ],
    )
    def test_refused_encoding_creates_no_file(
        self, tmp_path: Path, name: str, encoding: SampleEncoding
    ) -> None:
        options = SoundFileWriteOptions(sample_encoding=encoding)
        with pytest.raises(ValueError, match="encoding"):
            SoundFileAudioWriter(output_path_in(tmp_path, name), PARAMETERS, options)
        assert list(tmp_path.iterdir()) == []

    def test_integer_encoding_clips_loud_samples(self, tmp_path: Path) -> None:
        path = output_path_in(tmp_path, "loud.wav")
        with SoundFileAudioWriter(path, PARAMETERS) as writer:
            writer.write(np.array([[1.5, 0.5], [-1.5, -0.5]], dtype=np.float32))
        np.testing.assert_allclose(read_back(path), [[1.0, 0.5], [-1.0, -0.5]], atol=2**-15)

    def test_an_empty_block_adds_nothing(self, tmp_path: Path) -> None:
        path = output_path_in(tmp_path, "a.wav")
        with SoundFileAudioWriter(path, PARAMETERS) as writer:
            writer.write(encoded_samples(0, 5))
            writer.write(encoded_samples(0, 0))
            assert writer.written_sample_count == 5
            assert writer.output_path == path
            assert writer.parameters is PARAMETERS
        assert read_back(path).shape == (CHANNEL_COUNT, 5)


class TestAudioFileFormat:
    @pytest.mark.parametrize(
        ("path", "expected"),
        [
            ("a.wav", AudioFileFormat.WAV),
            ("folder.mp3/a.b.FLAC", AudioFileFormat.FLAC),
            ("a.ogg", AudioFileFormat.OGG),
            ("a.mp3", AudioFileFormat.MP3),
        ],
    )
    def test_last_extension_names_the_format(self, path: str, expected: AudioFileFormat) -> None:
        assert AudioFileFormat.from_path(path) is expected

    @pytest.mark.parametrize("path", ["wav", "folder.wav/audio", "a.wav.txt"])
    def test_rejects_paths_without_a_known_extension(self, path: str) -> None:
        with pytest.raises(ValueError, match="extension"):
            AudioFileFormat.from_path(path)

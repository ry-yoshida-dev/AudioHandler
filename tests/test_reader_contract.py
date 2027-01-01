from pathlib import Path

import numpy as np
import pytest

from audio_handler import AudioBackend, AudioReadParameters, LastBlockPolicy

from .conftest import (
    CHANNEL_COUNT,
    SAMPLE_COUNT,
    SAMPLE_RATE,
    build_factory,
    encoded_samples,
    to_numpy,
)


class TestReaderContract:
    def test_metadata(self, sample_audio_path: str, backend: AudioBackend) -> None:
        parameters = AudioReadParameters(block_size=100)
        with build_factory(backend).build(sample_audio_path, parameters) as reader:
            assert reader.metadata.sample_count == SAMPLE_COUNT
            assert reader.metadata.sample_rate == SAMPLE_RATE
            assert reader.metadata.channel_count == CHANNEL_COUNT
            assert reader.metadata.duration_seconds == pytest.approx(SAMPLE_COUNT / SAMPLE_RATE)
            assert len(reader) == 10

    @pytest.mark.parametrize(
        "parameters",
        [
            AudioReadParameters(block_size=100),
            AudioReadParameters(block_size=100, last_block_policy=LastBlockPolicy.PAD),
            AudioReadParameters(block_size=100, last_block_policy=LastBlockPolicy.KEEP),
            AudioReadParameters(block_size=64, hop_size=48),
            AudioReadParameters(block_size=64, hop_size=48, decode_chunk_sample_count=37),
            AudioReadParameters(block_size=10, hop_size=90, start_sample=5, stop_sample=700),
            AudioReadParameters(block_size=30, hop_size=7, decode_chunk_sample_count=50),
            AudioReadParameters(
                block_size=100, last_block_policy=LastBlockPolicy.PAD, decode_chunk_sample_count=1
            ),
            AudioReadParameters(block_size=SAMPLE_COUNT),
        ],
        ids=[
            "drop",
            "pad",
            "keep",
            "overlap",
            "small-chunk",
            "range",
            "chunk-refill",
            "tiny-chunk",
            "whole",
        ],
    )
    def test_iteration_yields_selected_blocks(
        self, sample_audio_path: str, backend: AudioBackend, parameters: AudioReadParameters
    ) -> None:
        with build_factory(backend).build(sample_audio_path, parameters) as reader:
            blocks = [to_numpy(block) for block in reader]
            assert reader.is_exhausted
        starts = list(parameters.block_starts(SAMPLE_COUNT))
        assert len(blocks) == len(starts)
        end_sample = parameters.end_sample(SAMPLE_COUNT)
        for start, block in zip(starts, blocks, strict=True):
            stop = min(start + parameters.block_size, end_sample)
            expected = encoded_samples(start, stop)
            if parameters.last_block_policy is LastBlockPolicy.PAD:
                expected = np.pad(
                    expected, ((0, 0), (0, parameters.block_size - expected.shape[1]))
                )
            assert block.dtype == np.float32
            np.testing.assert_array_equal(block, expected)

    def test_skip_and_last_block_start(self, sample_audio_path: str, backend: AudioBackend) -> None:
        parameters = AudioReadParameters(block_size=50, hop_size=30)
        with build_factory(backend).build(sample_audio_path, parameters) as reader:
            assert reader.last_block_start is None
            reader.skip()
            assert reader.last_block_start == 0
            np.testing.assert_array_equal(to_numpy(next(reader)), encoded_samples(30, 80))
            assert reader.last_block_start == 30

    def test_blocks_share_no_memory(self, sample_audio_path: str, backend: AudioBackend) -> None:
        parameters = AudioReadParameters(block_size=64, hop_size=32)
        with build_factory(backend).build(sample_audio_path, parameters) as reader:
            first = to_numpy(next(reader))
            first[:] = 9.0
            np.testing.assert_array_equal(to_numpy(next(reader)), encoded_samples(32, 96))

    def test_skip_raises_at_end(self, sample_audio_path: str, backend: AudioBackend) -> None:
        parameters = AudioReadParameters(block_size=500)
        with build_factory(backend).build(sample_audio_path, parameters) as reader:
            reader.skip()
            reader.skip()
            with pytest.raises(StopIteration):
                reader.skip()

    def test_reset_restarts_iteration(self, sample_audio_path: str, backend: AudioBackend) -> None:
        parameters = AudioReadParameters(block_size=128)
        with build_factory(backend).build(sample_audio_path, parameters) as reader:
            first_pass = [to_numpy(block) for block in reader]
            assert list(reader) == []
            reader.reset()
            assert reader.last_block_start is None
            second_pass = [to_numpy(block) for block in reader]
        for first, second in zip(first_pass, second_pass, strict=True):
            np.testing.assert_array_equal(first, second)

    def test_random_access_keeps_iteration_position(
        self, sample_audio_path: str, backend: AudioBackend
    ) -> None:
        parameters = AudioReadParameters(block_size=20)
        with build_factory(backend).build(sample_audio_path, parameters) as reader:
            np.testing.assert_array_equal(to_numpy(next(reader)), encoded_samples(0, 20))
            np.testing.assert_array_equal(
                to_numpy(reader.read_range(900, SAMPLE_COUNT)), encoded_samples(900, SAMPLE_COUNT)
            )
            np.testing.assert_array_equal(
                to_numpy(reader.read_range(3, 333)), encoded_samples(3, 333)
            )
            np.testing.assert_array_equal(to_numpy(next(reader)), encoded_samples(20, 40))

    @pytest.mark.parametrize(
        ("start_sample", "stop_sample", "error"),
        [
            (-1, 10, IndexError),
            (0, SAMPLE_COUNT + 1, IndexError),
            (10, 10, ValueError),
        ],
        ids=["before", "after", "empty"],
    )
    def test_random_access_rejects_invalid_range(
        self,
        sample_audio_path: str,
        backend: AudioBackend,
        start_sample: int,
        stop_sample: int,
        error: type[Exception],
    ) -> None:
        parameters = AudioReadParameters(block_size=10)
        with (
            build_factory(backend).build(sample_audio_path, parameters) as reader,
            pytest.raises(error),
        ):
            reader.read_range(start_sample, stop_sample)

    def test_released_reader_refuses_decoding(
        self, sample_audio_path: str, backend: AudioBackend
    ) -> None:
        reader = build_factory(backend).build(sample_audio_path, AudioReadParameters(block_size=10))
        reader.release()
        reader.release()
        with pytest.raises(RuntimeError):
            next(reader)
        with pytest.raises(RuntimeError):
            reader.skip()
        with pytest.raises(RuntimeError):
            reader.read_range(0, 10)

    def test_missing_file(self, backend: AudioBackend) -> None:
        with pytest.raises(FileNotFoundError):
            build_factory(backend).build("missing.wav", AudioReadParameters(block_size=10))

    def test_reset_in_the_middle_reads_from_the_start_again(
        self, sample_audio_path: str, backend: AudioBackend
    ) -> None:
        parameters = AudioReadParameters(
            block_size=30, start_sample=7, decode_chunk_sample_count=40
        )
        with build_factory(backend).build(sample_audio_path, parameters) as reader:
            for _ in range(5):
                next(reader)
            assert not reader.is_exhausted
            reader.reset()
            np.testing.assert_array_equal(to_numpy(next(reader)), encoded_samples(7, 37))

    def test_a_file_without_audio_is_refused(self, tmp_path: Path, backend: AudioBackend) -> None:
        path = tmp_path / "text.wav"
        path.write_text("not audio")
        # Both backends report the error of their library, which is a RuntimeError or ValueError.
        with pytest.raises((RuntimeError, ValueError)):
            build_factory(backend).build(str(path), AudioReadParameters(block_size=10))

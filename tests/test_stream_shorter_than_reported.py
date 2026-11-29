import numpy as np
import pytest

from audio_handler import AudioReadParameters, LastBlockPolicy

from .conftest import SAMPLE_COUNT, encoded_samples
from .overreported_length_reader import OverreportedLengthAudioReader


class TestStreamShorterThanReported:
    @pytest.mark.parametrize(
        "parameters",
        [
            AudioReadParameters(block_size=100),
            AudioReadParameters(block_size=100, last_block_policy=LastBlockPolicy.PAD),
            AudioReadParameters(block_size=100, last_block_policy=LastBlockPolicy.KEEP),
            AudioReadParameters(block_size=64, hop_size=48, decode_chunk_sample_count=37),
        ],
        ids=["drop", "pad", "keep", "overlap"],
    )
    def test_iteration_stops_at_real_end(
        self, sample_audio_path: str, parameters: AudioReadParameters
    ) -> None:
        with OverreportedLengthAudioReader(sample_audio_path, parameters) as reader:
            assert reader.metadata.sample_count > SAMPLE_COUNT
            blocks = list(reader)
            assert reader.is_exhausted
            assert reader.metadata.sample_count == SAMPLE_COUNT
            assert len(reader) == len(blocks)
        starts = list(parameters.block_starts(SAMPLE_COUNT))
        assert len(blocks) == len(starts)
        for start, block in zip(starts, blocks, strict=True):
            stop = min(start + parameters.block_size, SAMPLE_COUNT)
            expected = encoded_samples(start, stop)
            match parameters.last_block_policy:
                case LastBlockPolicy.PAD | LastBlockPolicy.DROP:
                    assert block.shape[1] == parameters.block_size
                case LastBlockPolicy.KEEP:
                    assert block.shape[1] == stop - start
            np.testing.assert_array_equal(block[:, : stop - start], expected)

    def test_read_range_past_real_end_raises(self, sample_audio_path: str) -> None:
        parameters = AudioReadParameters(block_size=100)
        with OverreportedLengthAudioReader(sample_audio_path, parameters) as reader:
            with pytest.raises(IndexError):
                reader.read_range(SAMPLE_COUNT - 10, SAMPLE_COUNT + 10)
            assert reader.metadata.sample_count == SAMPLE_COUNT
            np.testing.assert_array_equal(
                reader.read_range(SAMPLE_COUNT - 10, SAMPLE_COUNT),
                encoded_samples(SAMPLE_COUNT - 10, SAMPLE_COUNT),
            )

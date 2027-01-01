from collections.abc import Callable

import pytest

from audio_handler import AudioReadParameters, LastBlockPolicy


class TestAudioReadParameters:
    @pytest.mark.parametrize(
        "build",
        [
            lambda: AudioReadParameters(block_size=0),
            lambda: AudioReadParameters(block_size=4, hop_size=0),
            lambda: AudioReadParameters(block_size=4, start_sample=-1),
            lambda: AudioReadParameters(block_size=4, start_sample=10, stop_sample=5),
            lambda: AudioReadParameters(block_size=4, decode_chunk_sample_count=0),
        ],
        ids=["block", "hop", "start", "stop", "chunk"],
    )
    def test_rejects_out_of_range(self, build: Callable[[], AudioReadParameters]) -> None:
        with pytest.raises(ValueError):
            build()

    def test_blocks_can_advance_by_one_sample(self) -> None:
        parameters = AudioReadParameters(block_size=3, hop_size=1)
        assert list(parameters.block_starts(5)) == [0, 1, 2]

    def test_step_defaults_to_block_size(self) -> None:
        assert AudioReadParameters(block_size=4).step == 4
        assert AudioReadParameters(block_size=4, hop_size=3).step == 3

    @pytest.mark.parametrize(
        ("policy", "expected_starts"),
        [
            (LastBlockPolicy.DROP, [0, 4]),
            (LastBlockPolicy.PAD, [0, 4, 8]),
            (LastBlockPolicy.KEEP, [0, 4, 8]),
        ],
    )
    def test_block_starts_by_policy(
        self, policy: LastBlockPolicy, expected_starts: list[int]
    ) -> None:
        parameters = AudioReadParameters(block_size=4, last_block_policy=policy)
        assert list(parameters.block_starts(10)) == expected_starts

    @pytest.mark.parametrize(
        ("policy", "expected_starts"),
        [(LastBlockPolicy.DROP, [0, 2, 4, 6]), (LastBlockPolicy.PAD, [0, 2, 4, 6])],
    )
    def test_overlapping_blocks_stop_at_first_block_reaching_end(
        self, policy: LastBlockPolicy, expected_starts: list[int]
    ) -> None:
        parameters = AudioReadParameters(block_size=4, hop_size=2, last_block_policy=policy)
        assert list(parameters.block_starts(10)) == expected_starts

    def test_block_starts_respect_range(self) -> None:
        parameters = AudioReadParameters(block_size=3, start_sample=2, stop_sample=9)
        assert list(parameters.block_starts(100)) == [2, 5]
        assert parameters.end_sample(7) == 7

    @pytest.mark.parametrize("policy", list(LastBlockPolicy))
    def test_no_blocks_past_end(self, policy: LastBlockPolicy) -> None:
        parameters = AudioReadParameters(block_size=4, start_sample=10, last_block_policy=policy)
        assert list(parameters.block_starts(10)) == []

    def test_drop_yields_nothing_shorter_than_one_block(self) -> None:
        assert list(AudioReadParameters(block_size=20).block_starts(10)) == []
        pad = AudioReadParameters(block_size=20, last_block_policy=LastBlockPolicy.PAD)
        assert list(pad.block_starts(10)) == [0]

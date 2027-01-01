import pytest

from audio_handler import AudioMetadata


class TestAudioMetadata:
    def test_duration_is_the_length_in_seconds(self) -> None:
        assert AudioMetadata(12000, 8000, 2).duration_seconds == 1.5
        assert AudioMetadata(0, 1, 1).duration_seconds == 0.0

    @pytest.mark.parametrize(
        ("sample_count", "sample_rate", "channel_count", "name"),
        [(-1, 1, 1, "sample_count"), (0, 0, 1, "sample_rate"), (0, 1, 0, "channel_count")],
    )
    def test_rejects_out_of_range(
        self, sample_count: int, sample_rate: int, channel_count: int, name: str
    ) -> None:
        with pytest.raises(ValueError, match=name):
            AudioMetadata(sample_count, sample_rate, channel_count)

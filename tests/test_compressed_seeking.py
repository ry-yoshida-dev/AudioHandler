import numpy as np
import pytest
import soundfile
import torch
from torchcodec.encoders import AudioEncoder

from audio_handler import AudioBackend, AudioReadParameters

from .conftest import build_factory, to_numpy

NOISE_SAMPLE_RATE: int = 16000
OPUS_SAMPLE_RATE: int = 48000
NOISE: np.ndarray[tuple[int], np.dtype[np.float32]] = (
    np.random.default_rng(0).standard_normal(48000).astype(np.float32) * 0.2
)


@pytest.fixture(scope="module", params=["mp3", "ogg", "opus", "m4a"])
def compressed_audio_path(
    tmp_path_factory: pytest.TempPathFactory, request: pytest.FixtureRequest
) -> str:
    """
    Write noise in a compressed format.

    Returns
    -------
    str
        Path to the file.
    """
    extension: str = request.param
    audio_path = str(tmp_path_factory.mktemp("compressed") / f"noise.{extension}")
    if extension == "m4a":
        samples = torch.tensor(NOISE[np.newaxis].tolist(), dtype=torch.float32)
        AudioEncoder(samples, sample_rate=NOISE_SAMPLE_RATE).to_file(audio_path)
    elif extension == "opus":
        # Ogg Opus headers count the encoder pre-skip into the stream duration. FFmpeg decodes
        # Opus at 48 kHz whatever the input rate, so both backends agree only at that rate.
        soundfile.write(audio_path, NOISE, OPUS_SAMPLE_RATE, format="OGG", subtype="OPUS")
    else:
        soundfile.write(audio_path, NOISE, NOISE_SAMPLE_RATE)
    return audio_path


def supported_backends(audio_path: str) -> list[AudioBackend]:
    # libsndfile does not read AAC.
    if audio_path.endswith(".m4a"):
        return [AudioBackend.TORCHCODEC]
    return [AudioBackend.SOUNDFILE, AudioBackend.TORCHCODEC]


class TestCompressedSeeking:
    def test_random_access_matches_full_decode_in_any_order(
        self, compressed_audio_path: str
    ) -> None:
        # Forward jumps after a read break libsndfile's Vorbis seeking, and backward jumps near the
        # start break FFmpeg's AAC seeking; readers must hide both.
        ranges = [(5003, 5403), (20000, 20400), (100, 500), (30000, 30400), (0, 400)]
        for backend in supported_backends(compressed_audio_path):
            parameters = AudioReadParameters(block_size=1)
            with build_factory(backend).build(compressed_audio_path, parameters) as reader:
                full = to_numpy(reader.read_range(0, reader.metadata.sample_count))
                for start_sample, stop_sample in ranges:
                    np.testing.assert_allclose(
                        to_numpy(reader.read_range(start_sample, stop_sample)),
                        full[:, start_sample:stop_sample],
                        atol=1e-6,
                    )

    def test_iteration_matches_full_decode(self, compressed_audio_path: str) -> None:
        parameters = AudioReadParameters(
            block_size=400, hop_size=300, start_sample=5003, decode_chunk_sample_count=1000
        )
        for backend in supported_backends(compressed_audio_path):
            with build_factory(backend).build(compressed_audio_path, parameters) as reader:
                full = to_numpy(reader.read_range(0, reader.metadata.sample_count))
                for block in reader:
                    start_sample = reader.last_block_start
                    assert start_sample is not None
                    np.testing.assert_allclose(
                        to_numpy(block), full[:, start_sample : start_sample + 400], atol=1e-6
                    )

    def test_backends_agree(self, compressed_audio_path: str) -> None:
        # MP3 streams start after an encoder delay; sample indices must not shift with it.
        backends = supported_backends(compressed_audio_path)
        if len(backends) < 2:
            pytest.skip("only one backend reads this format")
        parameters = AudioReadParameters(block_size=1)
        with (
            build_factory(AudioBackend.SOUNDFILE).build(
                compressed_audio_path, parameters
            ) as soundfile_reader,
            build_factory(AudioBackend.TORCHCODEC).build(
                compressed_audio_path, parameters
            ) as torchcodec_reader,
        ):
            assert soundfile_reader.metadata == torchcodec_reader.metadata
            for start_sample, stop_sample in [(5003, 5403), (20000, 20400), (100, 500)]:
                np.testing.assert_allclose(
                    to_numpy(torchcodec_reader.read_range(start_sample, stop_sample)),
                    to_numpy(soundfile_reader.read_range(start_sample, stop_sample)),
                    atol=1e-5,
                )

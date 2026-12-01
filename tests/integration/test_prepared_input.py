from fractions import Fraction
from io import BytesIO
from types import SimpleNamespace

import av
import numpy as np
import pytest

from recavsr import frame_reader
from recavsr.blocks import iter_decoded_blocks
from recavsr.frame_reader import FileFrames, ResolvedVideoInput, read_file_audio
from recavsr.input_source import prepare_file_input
from recavsr.replay import RGB8Digest, ReplayVerifier


def make_av_fixture(path, channels, count=40):
    """Lossless RGB and PCM fixture, with a distinguishable second audio stream."""
    layout = "mono" if channels == 1 else "stereo"
    n = count * 1920  # 48000 Hz / 25 fps
    index = np.arange(n, dtype=np.int64)
    samples = np.stack([((index * (i + 3) + i * 7000) % 30000 - 15000)
                        for i in range(channels)]).astype(np.int16)
    pixels = np.empty((count, 16, 16, 3), dtype=np.uint8)
    for i in range(count):
        pixels[i, ..., 0] = i
        pixels[i, ..., 1] = np.arange(16, dtype=np.uint8)
        pixels[i, ..., 2] = np.arange(16, dtype=np.uint8)[:, None]
    with av.open(str(path), "w", format="matroska") as container:
        video = container.add_stream("ffv1", rate=25)
        video.width = video.height = 16
        video.pix_fmt = "bgr0"
        video.codec_context.gop_size = 1
        first = container.add_stream("pcm_s16le", rate=48000)
        first.layout = layout
        second = container.add_stream("pcm_s16le", rate=48000)
        second.layout = "mono"
        for i, array in enumerate(pixels):
            frame = av.VideoFrame.from_ndarray(array, format="rgb24")
            frame.pts, frame.time_base = i, Fraction(1, 25)
            container.mux(video.encode(frame))
            for stream, data, audio_layout in (
                    (first, samples[:, i * 1920:(i + 1) * 1920], layout),
                    (second, np.full((1, 1920), 12345, dtype=np.int16), "mono")):
                audio = av.AudioFrame.from_ndarray(np.ascontiguousarray(data),
                                                    format="s16p", layout=audio_layout)
                audio.sample_rate = 48000
                audio.pts, audio.time_base = i * 1920, Fraction(1, 48000)
                container.mux(stream.encode(audio))
        for stream in (video, first, second):
            container.mux(stream.encode())
    return pixels, samples


class Video:
    def __init__(self, source, start, duration):
        self.source, self.start, self.duration = source, start, duration
        self.trim_calls = self.rate_calls = self.source_calls = 0

    def get_active_trim_window(self):
        self.trim_calls += 1
        return self.start, self.duration

    def get_frame_rate(self):
        self.rate_calls += 1
        return Fraction(25)

    def get_frame_count(self):
        pytest.fail("metadata frame count must not be consulted")

    def get_stream_source(self):
        self.source_calls += 1
        if isinstance(self.source, BytesIO):
            self.source.seek(0)
        return self.source


@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("start,duration", [
    (Fraction(0), Fraction(0)),
    (Fraction(3, 25), Fraction(29, 25)),
    (Fraction(1, 7), Fraction(2, 7)),
    (Fraction(3, 25), Fraction(0)),
])
def test_resolved_audio_matches_legacy_and_expected_samples(tmp_path, channels, start, duration):
    path = tmp_path / "audio.mkv"
    _, pcm = make_av_fixture(path, channels)
    legacy = FileFrames(Video(str(path), start, duration))
    try:
        expected, expected_rate = legacy.audio
    finally:
        legacy.close()
    video = Video(str(path), start, duration)
    resolved = ResolvedVideoInput.resolve(video)
    actual, rate = read_file_audio(resolved)
    assert rate == expected_rate == 48000
    first = int(start * rate)
    stop = first + int(duration * rate) if duration else pcm.shape[1]
    reference = pcm[:, first:stop].astype(np.float32) / 32768
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual, reference)
    assert video.trim_calls == video.rate_calls == video.source_calls == 1
    path.unlink()


@pytest.mark.parametrize("borrowed", [False, True])
def test_prepared_file_serializes_audio_inference_and_replay(tmp_path, monkeypatch, borrowed):
    path = tmp_path / "audio.mkv"
    pixels, pcm = make_av_fixture(path, 2)
    source = BytesIO(path.read_bytes()) if borrowed else str(path)
    video = Video(source, Fraction(3, 25), Fraction(30, 25))
    real_open = av.open
    active = []
    events = []

    class TrackingContainer:
        def __init__(self, container):
            self.container = container

        def __getattr__(self, name):
            return getattr(self.container, name)

        def decode(self, stream):
            assert active == [self]
            events.append(stream.type)
            return self.container.decode(stream)

        def close(self):
            assert active == [self]
            self.container.close()
            active.pop()
            events.append("close")

    def open_container(*args, **kwargs):
        assert not active, "overlapping containers on prepared input"
        wrapper = TrackingContainer(real_open(*args, **kwargs))
        active.append(wrapper)
        events.append("open")
        return wrapper

    monkeypatch.setattr(frame_reader.av, "open", open_container)
    try:
        prepared = prepare_file_input(video)
        assert events == ["open", "audio", "close"]
        assert prepared.known_frames is None and prepared.requires_replay_digest
        assert prepared.fps == Fraction(25)
        audio, rate = prepared.audio
        assert rate == 48000
        np.testing.assert_array_equal(audio, pcm[:, 5760:63360].astype(np.float32) / 32768)
        digest = RGB8Digest()
        with prepared.open_reader() as reader:
            blocks = iter_decoded_blocks(reader.read)
            try:
                for block in blocks:
                    assert block.frames.shape[1:] == (16, 16, 3)
                    np.testing.assert_array_equal(block.frames, pixels[3 + block.start:3 + block.stop])
                    digest.update(block.frames)
                    del block
            finally:
                blocks.close()
            assert reader.eof and reader.decoded_count == 30
            with pytest.raises(RuntimeError, match="not successfully closed"):
                prepared.open_reference_reader()
        assert reader.close_succeeded
        expected = digest.snapshot()
        with prepared.open_reference_reader() as cursor:
            replay = ReplayVerifier(cursor, 30, expected.shape, expected)
            for start in range(0, 30, 4):
                actual = replay.read_exact(min(4, 30 - start))
                np.testing.assert_array_equal(actual, pixels[3 + start:3 + min(start + 4, 30)])
                del actual
            replay.finish()
            assert replay.verified and cursor.eof
        assert events == ["open", "audio", "close", "open", "video", "close",
                          "open", "video", "close"]
        assert video.trim_calls == video.rate_calls == 1
        assert video.source_calls == 3
        assert not active
        if borrowed:
            assert not source.closed
            source.seek(0)
            assert source.read(4)
    finally:
        if borrowed:
            source.close()
    path.unlink()


def test_silent_input_and_first_block_geometry(make_video):
    original, pixels = make_video(22, metadata_count=1)
    video = Video(str(original.path), Fraction(0), Fraction(0))
    prepared = prepare_file_input(video)
    assert prepared.audio is None and prepared.known_frames is None
    with prepared.open_reader() as reader:
        blocks = iter_decoded_blocks(reader.read)
        try:
            first = next(blocks)
            assert first.frames.shape == (21, 16, 16, 3)
            np.testing.assert_array_equal(first.frames, pixels[:21])
            del first
            final = next(blocks)
            assert final.start == 21 and final.valid == 1 and final.model_length == 8
            np.testing.assert_array_equal(final.frames, pixels[21:])
            del final
            assert next(blocks, None) is None
        finally:
            blocks.close()
    assert video.trim_calls == video.rate_calls == 1
    assert video.source_calls == 2


def test_empty_trim_first_block_rejected(make_video):
    original, _ = make_video(4)
    video = Video(str(original.path), Fraction(50, 1000), Fraction(20, 1000))
    prepared = prepare_file_input(video)
    with prepared.open_reader() as reader:
        with pytest.raises(ValueError, match="No decodable video frames"):
            next(iter_decoded_blocks(reader.read))
        assert reader.eof and reader.decoded_count == 0
    assert reader.close_succeeded


@pytest.mark.parametrize("mutation", ["pixel", "swap"])
def test_real_replay_detects_same_count_changed_source(make_video, mutation):
    original, pixels = make_video(30, unique_ids=True)
    replacement = original.path.with_name("replacement.mkv")
    changed = pixels.copy()
    if mutation == "pixel":
        changed[23, 1, 1, 2] ^= 1
    else:
        changed[[0, 29]] = changed[[29, 0]]
    with av.open(str(replacement), "w", format="matroska") as container:
        stream = container.add_stream("ffv1", rate=25)
        stream.width = stream.height = 16
        stream.pix_fmt = "bgr0"
        stream.codec_context.gop_size = 1
        for i, array in enumerate(changed):
            frame = av.VideoFrame.from_ndarray(array, format="rgb24")
            frame.pts, frame.time_base = i, Fraction(1, 25)
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    with BytesIO(original.path.read_bytes()) as source:
        video = Video(source, Fraction(0), Fraction(0))
        prepared = prepare_file_input(video)
        digest = RGB8Digest()
        with prepared.open_reader() as reader:
            for block in iter_decoded_blocks(reader.read):
                digest.update(block.frames)
                del block
        expected = digest.snapshot()
        source.seek(0)
        source.truncate()
        source.write(replacement.read_bytes())
        with prepared.open_reference_reader() as cursor:
            replay = ReplayVerifier(cursor, 30, expected.shape, expected)
            for start in range(0, 30, 4):
                batch = replay.read_exact(min(4, 30 - start))
                np.testing.assert_array_equal(batch, changed[start:start + 4])
                del batch
            with pytest.raises(ValueError, match="digest mismatch"):
                replay.finish()
            assert replay.failed and not replay.verified
        assert not source.closed



@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("start,duration,first,stop", [
    (Fraction(4, 7), Fraction(4, 7), 27428, 54856),
    (Fraction(3, 96000), Fraction(1, 96000), 1, 1),
], ids=["rounding-carry", "positive-half-sample"])
def test_audio_separate_truncation_literal_indices(tmp_path, channels, start, duration, first, stop):
    path = tmp_path / "rounding.mkv"
    _, pcm = make_av_fixture(path, channels)
    # Exercise the legacy audio property alone: a positive sub-sample trim
    # can have no video frames and would be rejected by FileFrames.__init__.
    legacy = FileFrames.__new__(FileFrames)
    legacy.video = Video(str(path), start, duration)
    expected, expected_rate = legacy.audio
    video = Video(str(path), start, duration)
    actual, rate = read_file_audio(ResolvedVideoInput.resolve(video))
    reference = pcm[:, first:stop].astype(np.float32) / 32768
    assert rate == expected_rate == 48000
    assert actual.dtype == np.float32 and actual.shape == (channels, stop - first)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual, reference)
    assert video.trim_calls == video.rate_calls == video.source_calls == 1
    path.unlink()

from fractions import Fraction
from hashlib import sha256
from io import BytesIO
import weakref

import av
import numpy as np
import pytest

from recavsr import frame_reader
from recavsr.blocks import iter_decoded_blocks
from recavsr.frame_reader import ResolvedVideoInput, SequentialFrameReader


def collect(reader):
    chunks = [block.frames for block in iter_decoded_blocks(reader.read)]
    return np.concatenate(chunks, axis=0)


@pytest.mark.parametrize("count", [1, 20, 21, 22, 28, 29, 30, 37, 601])
def test_one_video_decode_traversal(make_video, monkeypatch, count):
    video, expected = make_video(count, metadata_count=100000, unique_ids=True)
    real_open = av.open
    calls = {"open": 0, "decode": 0}

    class TrackingContainer:
        def __init__(self, container):
            self.container = container

        def __getattr__(self, key):
            return getattr(self.container, key)

        def decode(self, stream):
            calls["decode"] += 1
            yield from self.container.decode(stream)

    def open_video(*args, **kwargs):
        calls["open"] += 1
        return TrackingContainer(real_open(*args, **kwargs))

    monkeypatch.setattr(frame_reader.av, "open", open_video)
    spec = ResolvedVideoInput.resolve(video)
    with SequentialFrameReader(spec) as reader:
        actual = collect(reader)
        assert reader.decoded_count == count
        assert reader.eof
        assert reader.read(1) is None
    np.testing.assert_array_equal(actual, expected)
    # Independently recover frame IDs, including those more than 256 apart.
    pixel = actual[:, 0, 0].astype(np.uint32)
    identities = pixel[:, 0] + 256 * pixel[:, 1] + 65536 * pixel[:, 2]
    np.testing.assert_array_equal(identities, np.arange(count, dtype=np.uint32))
    assert calls == {"open": 1, "decode": 1}
    assert video.count_calls == 0
    video.path.unlink()


@pytest.mark.parametrize("metadata", [None, 0, 2, 100])
def test_metadata_count_ignored(make_video, metadata):
    video, expected = make_video(23, metadata_count=metadata)
    with SequentialFrameReader(ResolvedVideoInput.resolve(video)) as reader:
        np.testing.assert_array_equal(collect(reader), expected)
        assert reader.decoded_count == 23
    assert video.count_calls == 0


@pytest.mark.parametrize("first, count", [(0, 4), (3, 5), (12, 1), (17, 6)])
def test_trim_matches_pixels(make_video, first, count):
    video, expected = make_video(23, start=Fraction(first, 25), duration=Fraction(count, 25))
    with SequentialFrameReader(ResolvedVideoInput.resolve(video)) as reader:
        np.testing.assert_array_equal(collect(reader), expected[first:first + count])


def test_empty_in_range_trim(make_video):
    video, _ = make_video(4, start=Fraction(50, 1000), duration=Fraction(20, 1000))
    with SequentialFrameReader(ResolvedVideoInput.resolve(video)) as reader:
        with pytest.raises(ValueError, match="No decodable video frames"):
            next(iter_decoded_blocks(reader.read))
        assert reader.eof and reader.decoded_count == 0


def test_fractional_pts_boundaries_preserve_integer_conversion(make_video):
    # Matroska fixture timebase is 1/1000. 40.5ms truncates to 40 ticks,
    # 80.5ms truncates to 80, so the 40ms frame is included and 80ms excluded.
    video, expected = make_video(4, start=Fraction(81, 2000), duration=Fraction(40, 1000))
    with av.open(str(video.path)) as container:
        stream = container.streams.video[0]
        assert stream.time_base == Fraction(1, 1000)
        assert [f.pts for f in container.decode(stream)] == [0, 40, 80, 120]
    with SequentialFrameReader(ResolvedVideoInput.resolve(video)) as reader:
        np.testing.assert_array_equal(collect(reader), expected[1:2])


def test_nonzero_stream_pts_origin_preserves_raw_pts_filter(make_video):
    # Preserve the historical raw stream PTS rule, not a new origin-normalized rule.
    video, expected = make_video(8, pts_offset=10, start=Fraction(12, 25), duration=Fraction(3, 25))
    with av.open(str(video.path)) as container:
        stream = container.streams.video[0]
        timestamps = [f.pts * f.time_base for f in container.decode(stream)]
    assert timestamps == [Fraction(i + 10, 25) for i in range(8)]
    with SequentialFrameReader(ResolvedVideoInput.resolve(video)) as reader:
        np.testing.assert_array_equal(collect(reader), expected[2:5])


@pytest.mark.parametrize("use_buffer", [False, True])
def test_replay_same_resolved_trim_and_borrowed_source(make_video, use_buffer):
    video, expected = make_video(40, start=Fraction(3, 25), duration=Fraction(29, 25))
    buffer = BytesIO(video.path.read_bytes()) if use_buffer else None

    class ReplayInput:
        trim_calls = rate_calls = source_calls = 0

        def get_active_trim_window(self):
            self.trim_calls += 1
            return video.get_active_trim_window()

        def get_frame_rate(self):
            self.rate_calls += 1
            return video.get_frame_rate()

        def get_stream_source(self):
            self.source_calls += 1
            if buffer is not None:
                buffer.seek(0)
                return buffer
            return video.get_stream_source()

        def get_frame_count(self):
            pytest.fail("metadata count must not be used")

    adapter = ReplayInput()
    try:
        spec = ResolvedVideoInput.resolve(adapter)
        with SequentialFrameReader(spec) as first:
            original = collect(first)
        if buffer is not None:
            assert not buffer.closed
        with SequentialFrameReader(spec) as second:
            replay = collect(second)
        np.testing.assert_array_equal(original, expected[3:32])
        np.testing.assert_array_equal(replay, original)
        assert sha256(replay.tobytes()).digest() == sha256(original.tobytes()).digest()
        assert adapter.trim_calls == adapter.rate_calls == 1
        assert adapter.source_calls == 2
        if buffer is not None:
            assert not buffer.closed
            buffer.seek(0)
            assert buffer.read(4)
    finally:
        if buffer is not None:
            buffer.close()


def test_reader_does_not_retain_returned_array(make_video):
    video, expected = make_video(30)
    with SequentialFrameReader(ResolvedVideoInput.resolve(video)) as reader:
        first = reader.read(21)
        np.testing.assert_array_equal(first, expected[:21])
        reference = weakref.ref(first)
        del first
        assert reference() is None
        assert not reader.eof
        np.testing.assert_array_equal(reader.read(8), expected[21:29])
        np.testing.assert_array_equal(reader.read(8), expected[29:])
        assert reader.eof and reader.decoded_count == 30


def test_early_close_leaves_borrowed_buffer_reusable(make_video):
    video, expected = make_video(40)
    with BytesIO(video.path.read_bytes()) as buffer:
        class BufferInput:
            def get_stream_source(self):
                buffer.seek(0)
                return buffer

            def get_active_trim_window(self):
                return video.get_active_trim_window()

            def get_frame_rate(self):
                return video.get_frame_rate()

        spec = ResolvedVideoInput.resolve(BufferInput())
        with SequentialFrameReader(spec) as first:
            np.testing.assert_array_equal(first.read(21), expected[:21])
            assert not first.eof
            assert first.decoded_count == 21
        assert first.closed and not buffer.closed
        with SequentialFrameReader(spec) as replay:
            np.testing.assert_array_equal(collect(replay), expected)
            assert replay.eof and replay.decoded_count == 40
        assert not buffer.closed


def test_out_of_range_trim_is_rejected(make_video):
    video, _ = make_video(4, start=Fraction(10, 25), duration=Fraction(2, 25))
    # Native seek may reject an out-of-range request, or the cursor may
    # discover no accepted frames. Neither may publish an inference block.
    with pytest.raises((ValueError, av.FFmpegError)):
        with SequentialFrameReader(ResolvedVideoInput.resolve(video)) as reader:
            next(iter_decoded_blocks(reader.read))
    video.path.unlink()

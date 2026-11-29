from fractions import Fraction

import av
import numpy as np
import pytest

from recavsr import frame_reader
from recavsr.scheduling import block_schedule


@pytest.mark.parametrize("count", [1, 20, 21, 22, 29, 30, 37])
def test_full_video_matches_fixture(make_video, count):
    video, expected = make_video(count)
    assert frame_reader.count_decoded_frames(video) == count
    reader = frame_reader.FileFrames(video)
    try:
        assert reader.total == count
        assert reader.fps == Fraction(25)
        for start, valid, _ in block_schedule(count):
            np.testing.assert_array_equal(reader.get(start, start + valid),
                                          expected[start:start + valid])
        assert reader.audio is None
    finally:
        reader.close()
    # On Windows, an unclosed file handle can prevent deletion.
    video.path.unlink()
    assert not video.path.exists()


@pytest.mark.parametrize("metadata_count", [None, 0, 2, 100])
def test_metadata_count_is_not_used(make_video, metadata_count):
    video, expected = make_video(13, metadata_count=metadata_count)
    reader = frame_reader.FileFrames(video)
    try:
        assert reader.total == 13
        assert video.count_calls == 0
        np.testing.assert_array_equal(reader.get(0, 13), expected)
    finally:
        reader.close()


@pytest.mark.parametrize("first, count", [(0, 4), (3, 5), (12, 1), (17, 6)])
def test_trim_selects_exact_frames(make_video, first, count):
    video, expected = make_video(23, start=Fraction(first, 25),
                                 duration=Fraction(count, 25))
    reader = frame_reader.FileFrames(video)
    try:
        assert reader.total == count
        np.testing.assert_array_equal(reader.get(0, count), expected[first:first + count])
    finally:
        reader.close()


def test_out_of_range_trim_is_rejected(make_video):
    video, _ = make_video(4, start=Fraction(10, 25), duration=Fraction(2, 25))
    # The trim starts past the end of the clip. A demuxer may reject the seek
    # or the count function may discover an empty decoded window.
    with pytest.raises((ValueError, av.FFmpegError)):
        frame_reader.count_decoded_frames(video)


def test_in_range_trim_with_no_frame_timestamps(make_video):
    # Frame timestamps are 0, 40, 80 and 120 ms. The nonzero interval
    # [50, 70) ms lies inside the clip but contains no frame timestamp.
    start, duration = Fraction(50, 1000), Fraction(20, 1000)
    video, _ = make_video(4, start=start, duration=duration)
    with av.open(str(video.path)) as container:
        stream = container.streams.video[0]
        timestamps = [frame.pts * frame.time_base for frame in container.decode(stream)]
    assert timestamps == [Fraction(i, 25) for i in range(4)]
    assert timestamps[0] < start < start + duration < timestamps[-1]
    assert not any(start <= timestamp < start + duration for timestamp in timestamps)
    with pytest.raises(ValueError, match="No decodable video frames"):
        frame_reader.count_decoded_frames(video)


def test_count_first_uses_two_video_opens(make_video, monkeypatch):
    video, expected = make_video(30)
    real_open = frame_reader.av.open
    opened = []

    def tracking_open(*args, **kwargs):
        opened.append(args[0])
        return real_open(*args, **kwargs)

    monkeypatch.setattr(frame_reader.av, "open", tracking_open)
    reader = frame_reader.FileFrames(video)
    try:
        np.testing.assert_array_equal(reader.get(0, 30), expected)
        # Characterizes the temporary workaround, deliberately changes in Stage 1.
        assert len(opened) == 2
    finally:
        reader.close()


def test_forward_cache_with_output_chunk_lookups(make_video):
    video, expected = make_video(181)
    reader = frame_reader.FileFrames(video)
    try:
        for start, valid, block in block_schedule(len(expected)):
            stop = start + valid
            np.testing.assert_array_equal(reader.get(start, stop), expected[start:stop])
            # Mimic the current decoder's source-reference lookup sequence.
            cursor = start
            while cursor < stop:
                take = 1 if cursor == 0 else min(4, stop - cursor)
                end = cursor + take
                np.testing.assert_array_equal(reader.get(cursor, end), expected[cursor:end])
                assert len(reader.cache) <= block
                cursor = end
    finally:
        reader.close()


def test_eof_short_read_characterization(make_video):
    video, expected = make_video(3)
    reader = frame_reader.FileFrames(video)
    try:
        # Existing reader does not enforce the requested length.
        np.testing.assert_array_equal(reader.get(0, 8), expected)
        np.testing.assert_array_equal(reader.get(0, 8), expected)
        # No cached frame exists in this requested range: np.stack raises.
        with pytest.raises(ValueError):
            reader.get(3, 4)
    finally:
        reader.close()


class UnexpectedFrameSubstitution(AssertionError):
    """Only incorrect returned pixels qualify for the known expected failure."""


@pytest.mark.xfail(
    strict=True,
    raises=UnexpectedFrameSubstitution,
    reason="Baseline FileFrames can return unrelated cached frames on backward lookup; Stage 1",
)
def test_evicted_frames_must_not_be_silently_substituted(make_video):
    video, expected = make_video(12)
    reader = frame_reader.FileFrames(video)
    try:
        np.testing.assert_array_equal(reader.get(0, 5), expected[:5])
        assert reader.first == 0
        np.testing.assert_array_equal(np.stack(reader.cache), expected[:5])

        np.testing.assert_array_equal(reader.get(5, 10), expected[5:10])
        assert reader.first == 5
        np.testing.assert_array_equal(np.stack(reader.cache), expected[5:10])

        # On the baseline the cache slice is [-5:-3], selecting frames 5 and 6.
        # A future explicit ValueError rejection is acceptable, but must trigger
        # XPASS(strict) and review rather than silently keeping the xfail.
        try:
            result = reader.get(0, 2)
        except ValueError:
            return
        try:
            np.testing.assert_array_equal(result, expected[:2])
        except AssertionError as error:
            raise UnexpectedFrameSubstitution(
                f"Requested frame IDs [0, 1]; returned first-pixel red values "
                f"{result[:, 0, 0, 0].tolist()}, shape={result.shape}"
            ) from error
    finally:
        reader.close()

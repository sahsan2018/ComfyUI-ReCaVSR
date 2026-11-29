from fractions import Fraction
from types import SimpleNamespace

import pytest

from recavsr import frame_reader


class FakeContainer:
    """Controlled decoder behavior; the production count function remains unmocked.

    seek() records the request without repositioning the supplied frame list.
    These tests characterize filtering and errors, not real demuxer seeking,
    native ComfyUI trimming or the creation of missing-PTS media.
    """

    def __init__(self, pts, *, failure=None):
        self.stream = SimpleNamespace(time_base=Fraction(1, 25), thread_type=None)
        self.streams = SimpleNamespace(video=[self.stream])
        self.pts = pts
        self.failure = failure
        self.seeks = []
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True

    def seek(self, pts, *, stream):
        assert stream is self.stream
        self.seeks.append(pts)

    def decode(self, stream):
        assert stream is self.stream
        for pts in self.pts:
            yield SimpleNamespace(pts=pts)
        if self.failure:
            raise self.failure


def source(start=0, duration=0):
    return SimpleNamespace(
        get_active_trim_window=lambda: (Fraction(start), Fraction(duration)),
        get_stream_source=lambda: "synthetic",
    )


@pytest.mark.parametrize(
    "pts, start, duration, expected",
    [
        ([0, 1, 2], 0, 0, 3),
        ([None, 0, 1], 0, 0, 3),
        ([0, 1, 2, 3, 4], Fraction(1, 25), Fraction(2, 25), 2),
        # Characterization, not a proposed missing-PTS trim policy.
        ([0, None, 1, 2, 3], Fraction(1, 25), Fraction(2, 25), 3),
    ],
)
def test_count_with_controlled_pts(monkeypatch, pts, start, duration, expected):
    container = FakeContainer(pts)
    monkeypatch.setattr(frame_reader.av, "open", lambda _: container)
    assert frame_reader.count_decoded_frames(source(start, duration)) == expected
    assert container.closed
    assert container.stream.thread_type == "AUTO"
    assert container.seeks == ([int(start * 25)] if start else [])


@pytest.mark.parametrize("pts,start,duration", [
    ([], 0, 0),
    ([0, 1, 2], Fraction(4, 25), Fraction(1, 25)),
])
def test_empty_decoded_window(monkeypatch, pts, start, duration):
    container = FakeContainer(pts)
    monkeypatch.setattr(frame_reader.av, "open", lambda _: container)
    with pytest.raises(ValueError, match="No decodable video frames"):
        frame_reader.count_decoded_frames(source(start, duration))
    assert container.closed


def test_decode_error_is_not_eof(monkeypatch):
    container = FakeContainer([0], failure=RuntimeError("synthetic decode failure"))
    monkeypatch.setattr(frame_reader.av, "open", lambda _: container)
    with pytest.raises(RuntimeError, match="synthetic decode failure"):
        frame_reader.count_decoded_frames(source())
    assert container.closed

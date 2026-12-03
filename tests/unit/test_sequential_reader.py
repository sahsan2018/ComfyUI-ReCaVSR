from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from recavsr import frame_reader
from recavsr.frame_reader import ResolvedVideoInput, SequentialFrameReader


class Frame:
    def __init__(self, pts, identity, shape=(2, 3, 3), failure=None):
        self.pts = pts
        self.identity = identity
        self.shape = shape
        self.failure = failure

    def to_ndarray(self, *, format):
        assert format == "rgb24"
        if self.failure is not None:
            raise self.failure
        return np.full(self.shape, self.identity, dtype=np.uint8)


class Container:
    def __init__(self, frames, *, seek_error=None, decode_error=None, close_error=None):
        self.stream = SimpleNamespace(time_base=Fraction(1, 25), thread_type=None)
        self.streams = SimpleNamespace(video=[self.stream])
        self.frames = frames
        self.seek_error = seek_error
        self.decode_error = decode_error
        self.close_error = close_error
        self.seeks = []
        self.decode_calls = self.fetched = self.close_calls = 0

    def seek(self, pts, *, stream):
        assert stream is self.stream
        self.seeks.append(pts)
        if self.seek_error is not None:
            raise self.seek_error

    def decode(self, stream):
        assert stream is self.stream
        self.decode_calls += 1
        for frame in self.frames:
            self.fetched += 1
            yield frame
        if self.decode_error is not None:
            raise self.decode_error

    def close(self):
        self.close_calls += 1
        if self.close_error is not None:
            raise self.close_error


def resolved(monkeypatch, container, start=0, duration=0):
    monkeypatch.setattr(frame_reader.av, "open", lambda _: container)
    video = SimpleNamespace(get_stream_source=lambda: "synthetic")
    return ResolvedVideoInput(video, Fraction(start), Fraction(duration), Fraction(25))


def test_metadata_resolution_once_before_stream_open():
    calls = []

    def unexpected_count():
        pytest.fail("frame count must not be consulted")

    video = SimpleNamespace(
        get_active_trim_window=lambda: (calls.append("trim") or (0.25, 0.5)),
        get_frame_rate=lambda: (calls.append("rate") or Fraction(25)),
        get_stream_source=lambda: pytest.fail("resolution must not open inference reader"),
        get_frame_count=unexpected_count,
    )
    spec = ResolvedVideoInput.resolve(video)
    assert (spec.start, spec.duration, spec.fps) == (0.25, 0.5, Fraction(25))
    assert spec.video is video
    assert calls == ["trim", "rate"]


def test_trim_boundary_sticky_even_with_later_missing_pts(monkeypatch):
    container = Container([Frame(0, 0), Frame(None, 1), Frame(1, 2), Frame(2, 3),
                           Frame(3, 4), Frame(None, 5), Frame(2, 6)])
    spec = resolved(monkeypatch, container, Fraction(1, 25), Fraction(2, 25))
    with SequentialFrameReader(spec) as reader:
        # Fake seek records position, does not alter the provided frame sequence.
        assert reader.read(2)[:, 0, 0, 0].tolist() == [1, 2]
        assert reader.read(4)[:, 0, 0, 0].tolist() == [3]
        assert reader.eof
        assert reader.decoded_count == 3
        assert reader.read(1) is None
        assert reader.read(8) is None
        assert container.fetched == 5
        assert container.decode_calls == 1
        assert container.seeks == [1]
        assert container.stream.thread_type == "AUTO"
    assert container.close_calls == 1


def test_exact_boundary_eof_and_close(monkeypatch):
    container = Container([Frame(i, i) for i in range(2)])
    with SequentialFrameReader(resolved(monkeypatch, container)) as reader:
        assert len(reader.read(2)) == 2
        assert not reader.eof
        assert reader.read(2) is None
        assert reader.eof
        assert reader.read(2) is None
        assert reader.decoded_count == 2
    reader.close()
    assert container.close_calls == 1
    with pytest.raises(RuntimeError, match="closed"):
        reader.read(1)


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_invalid_read_limit(monkeypatch, limit):
    container = Container([Frame(0, 0)])
    with SequentialFrameReader(resolved(monkeypatch, container)) as reader:
        with pytest.raises(ValueError, match="positive integer"):
            reader.read(limit)
        assert reader.decoded_count == container.fetched == 0
        assert len(reader.read(1)) == 1


def test_empty_reader_returns_terminal_sentinel(monkeypatch):
    container = Container([])
    with SequentialFrameReader(resolved(monkeypatch, container)) as reader:
        assert reader.read(21) is None
        assert reader.eof and reader.decoded_count == 0
        assert reader.read(21) is None
    assert container.close_calls == 1


@pytest.mark.parametrize("kind", ["decode", "conversion", "geometry"])
def test_partial_read_failure_is_not_a_short_block(monkeypatch, kind):
    error = RuntimeError("synthetic failure")
    if kind == "decode":
        container = Container([Frame(0, 0)], decode_error=error)
        error_type, match = RuntimeError, "synthetic failure"
    elif kind == "conversion":
        container = Container([Frame(0, 0), Frame(1, 1, failure=error)])
        error_type, match = RuntimeError, "synthetic failure"
    else:
        container = Container([Frame(0, 0), Frame(1, 1, shape=(3, 3, 3))])
        error_type, match = ValueError, "geometry changed"
    with SequentialFrameReader(resolved(monkeypatch, container)) as reader:
        with pytest.raises(error_type, match=match):
            reader.read(21)
        assert reader.failed and not reader.eof
        assert reader.decoded_count == 0
        with pytest.raises(RuntimeError, match="failed video reader"):
            reader.read(1)
    assert container.close_calls == 1


def test_geometry_change_across_reads(monkeypatch):
    container = Container([Frame(0, 0), Frame(1, 1, shape=(3, 3, 3))])
    with SequentialFrameReader(resolved(monkeypatch, container)) as reader:
        assert len(reader.read(1)) == 1
        with pytest.raises(ValueError, match="geometry changed"):
            reader.read(1)
        assert reader.decoded_count == 1


def test_constructor_seek_failure_closes_container(monkeypatch):
    container = Container([], seek_error=RuntimeError("seek failure"))
    with pytest.raises(RuntimeError, match="seek failure"):
        SequentialFrameReader(resolved(monkeypatch, container, Fraction(1, 25)))
    assert container.close_calls == 1


def test_constructor_missing_video_stream_closes_container(monkeypatch):
    container = Container([])
    container.streams.video = []
    with pytest.raises(IndexError):
        SequentialFrameReader(resolved(monkeypatch, container))
    assert container.close_calls == 1


class Cancelled(BaseException):
    pass


def test_context_cleanup_preserves_primary_baseexception(monkeypatch, caplog):
    container = Container([], close_error=RuntimeError("secondary close failure"))
    with pytest.raises(Cancelled, match="cancelled"):
        with SequentialFrameReader(resolved(monkeypatch, container)):
            raise Cancelled("cancelled")
    assert container.close_calls == 1
    assert "secondary error closing sequential video reader" in caplog.text


def test_successful_context_surfaces_close_error(monkeypatch):
    container = Container([], close_error=RuntimeError("close failure"))
    with pytest.raises(RuntimeError, match="close failure"):
        with SequentialFrameReader(resolved(monkeypatch, container)):
            pass
    assert container.close_calls == 1


@pytest.mark.parametrize("boundary", ["exhaustion", "trim"])
def test_failed_final_stack_does_not_publish_eof(monkeypatch, boundary):
    frames = [Frame(0, 0), Frame(1, 1)]
    if boundary == "trim":
        frames += [Frame(2, 2), Frame(None, 3)]
    container = Container(frames)
    duration = Fraction(2, 25) if boundary == "trim" else 0
    error = MemoryError("synthetic stack allocation failure")
    spec = resolved(monkeypatch, container, duration=duration)
    with SequentialFrameReader(spec) as reader:
        assert reader.read(1)[:, 0, 0, 0].tolist() == [0]

        def fail_stack(frames):
            assert len(frames) == 1
            # Exhaustion was discovered but has not been published yet.
            assert not reader.eof
            raise error

        monkeypatch.setattr(frame_reader.np, "stack", fail_stack)
        with pytest.raises(MemoryError) as caught:
            reader.read(8)
        assert caught.value is error
        assert reader.failed and not reader.eof
        assert reader.decoded_count == 1
        assert container.fetched == (3 if boundary == "trim" else 2)
        with pytest.raises(RuntimeError, match="failed video reader"):
            reader.read(1)
    assert container.close_calls == 1


@pytest.mark.parametrize("phase", ["decode", "conversion"])
def test_read_baseexception_poisoning_and_cleanup(monkeypatch, phase):
    error = Cancelled("read cancelled")
    if phase == "decode":
        container = Container([Frame(0, 0)], decode_error=error)
    else:
        container = Container([Frame(0, 0), Frame(1, 1, failure=error)])
    with pytest.raises(Cancelled) as caught:
        with SequentialFrameReader(resolved(monkeypatch, container)) as reader:
            try:
                reader.read(21)
            finally:
                assert reader.failed and not reader.eof
                assert reader.decoded_count == 0
    assert caught.value is error
    assert container.close_calls == 1


@pytest.mark.parametrize("phase", ["constructor", "body"])
@pytest.mark.parametrize("logging_fails", [False, True])
def test_cleanup_preserves_primary_identity_even_if_reporting_fails(
        monkeypatch, caplog, phase, logging_fails):
    primary = Cancelled("primary cancellation")
    secondary = OSError("secondary close failure")
    container = Container([], seek_error=primary if phase == "constructor" else None,
                          close_error=secondary)
    spec = resolved(monkeypatch, container, start=Fraction(1, 25))
    reporting_attempts = []

    if logging_fails:
        def fail_report(*args, **kwargs):
            reporting_attempts.append(args)
            raise OSError("synthetic logging failure")

        monkeypatch.setattr(frame_reader.log, "exception", fail_report)

    with pytest.raises(Cancelled) as caught:
        with SequentialFrameReader(spec):
            assert phase == "body"
            raise primary
    assert caught.value is primary
    assert container.close_calls == 1
    if logging_fails:
        assert len(reporting_attempts) == 1
    else:
        assert "secondary error closing sequential video reader" in caplog.text

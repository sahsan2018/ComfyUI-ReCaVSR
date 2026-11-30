from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from recavsr import frame_reader
from recavsr.frame_reader import ResolvedVideoInput, SequentialFrameReader, read_file_audio


class Cancelled(BaseException):
    pass


@pytest.mark.parametrize("phase,expected", [(1, []), (2, ["trim"]), (3, ["trim", "rate"])])
def test_metadata_cancellation(phase, expected):
    calls = []
    checks = 0
    primary = Cancelled("metadata")

    def cancel():
        nonlocal checks
        checks += 1
        if checks == phase:
            raise primary

    video = SimpleNamespace(
        get_active_trim_window=lambda: (calls.append("trim") or (0, 0)),
        get_frame_rate=lambda: (calls.append("rate") or Fraction(25)),
        get_frame_count=lambda: pytest.fail("metadata count"),
    )
    with pytest.raises(Cancelled) as caught:
        ResolvedVideoInput.resolve(video, cancel)
    assert caught.value is primary and calls == expected


class Container:
    def __init__(self, *, close_error=None):
        self.video = SimpleNamespace(time_base=Fraction(1, 25))
        self.audio = SimpleNamespace(rate=48000)
        self.streams = SimpleNamespace(video=[self.video], audio=[self.audio])
        self.fetched = self.converted = self.close_calls = 0
        self.close_error = close_error

    def seek(self, pts, *, stream):
        assert stream is self.video

    def decode(self, stream):
        for pts in range(5):
            self.fetched += 1
            yield SimpleNamespace(pts=pts, to_ndarray=self.convert)

    def convert(self, **kwargs):
        self.converted += 1
        if kwargs:
            return np.full((2, 3, 3), self.fetched, dtype=np.uint8)
        return np.ones((1, 4), dtype=np.float32)

    def close(self):
        self.close_calls += 1
        if self.close_error is not None:
            raise self.close_error


def resolved(monkeypatch, container, start=0):
    monkeypatch.setattr(frame_reader.av, "open", lambda source: container)
    return ResolvedVideoInput(SimpleNamespace(get_stream_source=lambda: "source"),
                              Fraction(start), Fraction(0), Fraction(25))


@pytest.mark.parametrize("skipped", [False, True])
def test_video_cancellation_between_decoded_frames(monkeypatch, skipped):
    container = Container()
    primary = Cancelled("video")

    def cancel():
        if container.fetched == 2:
            raise primary

    spec = resolved(monkeypatch, container, start=Fraction(4, 25) if skipped else 0)
    with pytest.raises(Cancelled) as caught:
        with SequentialFrameReader(spec, cancel) as reader:
            try:
                reader.read(21)
            finally:
                assert reader.failed and not reader.eof and reader.decoded_count == 0
    assert caught.value is primary
    assert container.fetched == 2
    assert container.converted == (0 if skipped else 1)
    assert container.close_calls == 1 and reader.close_succeeded


def test_video_cancel_after_stack_before_publication(monkeypatch):
    container = Container()
    primary = Cancelled("stack")
    stacked = False
    real_stack = np.stack

    def stack(frames):
        nonlocal stacked
        result = real_stack(frames)
        stacked = True
        return result

    def cancel():
        if stacked:
            raise primary

    monkeypatch.setattr(frame_reader.np, "stack", stack)
    with SequentialFrameReader(resolved(monkeypatch, container), cancel) as reader:
        with pytest.raises(Cancelled) as caught:
            reader.read(21)
        assert caught.value is primary
        assert reader.failed and not reader.eof and reader.decoded_count == 0


@pytest.mark.parametrize("phase", ["decode", "converted", "close"])
@pytest.mark.parametrize("logging_fails", [False, True])
def test_audio_cancellation_preserves_primary(monkeypatch, phase, logging_fails):
    primary = Cancelled("audio")
    secondary = OSError("close")
    # For the post-close checkpoint let the native close succeed.
    container = Container(close_error=None if phase == "close" else secondary)
    spec = resolved(monkeypatch, container)
    monkeypatch.setattr(frame_reader.av, "AudioResampler",
                        lambda **kwargs: SimpleNamespace(resample=lambda frame: [frame]))

    def cancel():
        if ((phase == "decode" and container.fetched == 2)
                or (phase == "converted" and container.converted == 1)
                or (phase == "close" and container.close_calls == 1)):
            raise primary

    if logging_fails:
        def fail_log(*args, **kwargs):
            raise RuntimeError("logging")
        monkeypatch.setattr(frame_reader.log, "exception", fail_log)
    with pytest.raises(Cancelled) as caught:
        read_file_audio(spec, cancel)
    assert caught.value is primary and container.close_calls == 1
    if phase == "decode":
        assert container.fetched == 2 and container.converted == 1
    elif phase == "converted":
        assert container.fetched == container.converted == 1


def test_audio_successful_decode_close_failure_is_primary(monkeypatch):
    primary = OSError("close")
    container = Container(close_error=primary)
    monkeypatch.setattr(frame_reader.av, "AudioResampler",
                        lambda **kwargs: SimpleNamespace(resample=lambda frame: [frame]))
    with pytest.raises(OSError) as caught:
        read_file_audio(resolved(monkeypatch, container))
    assert caught.value is primary and container.close_calls == 1


def test_audio_no_stream_still_closes(monkeypatch):
    container = Container()
    container.streams.audio = []
    assert read_file_audio(resolved(monkeypatch, container)) is None
    assert container.fetched == 0 and container.close_calls == 1

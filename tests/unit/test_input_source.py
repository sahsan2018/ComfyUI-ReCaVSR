from fractions import Fraction
from types import SimpleNamespace
import weakref

import numpy as np
import pytest

from recavsr import frame_reader, input_source
from recavsr.blocks import iter_decoded_blocks
from recavsr.input_source import ArrayFrameCursor, prepare_array_input, prepare_file_input


class Cancelled(BaseException):
    pass


def frames(count):
    return np.arange(count * 2 * 3 * 3, dtype=np.int64).astype(np.uint8).reshape(count, 2, 3, 3)


@pytest.mark.parametrize("count", [0, 1, 4, 5, 8, 21, 22, 29, 30])
def test_array_cursor_forward_exact_and_partial(count):
    pixels = frames(count)
    with ArrayFrameCursor(pixels) as cursor:
        offset = 0
        while offset < count:
            batch = cursor.read(4)
            take = min(4, count - offset)
            np.testing.assert_array_equal(batch, pixels[offset:offset + take])
            assert np.shares_memory(batch, pixels)
            offset += take
            assert cursor.decoded_count == offset
            assert cursor.eof == (offset == count)
        assert cursor.read(4) is None and cursor.eof
        assert cursor.read(1) is None
    cursor.close()
    assert cursor._frames is None
    with pytest.raises(RuntimeError, match="closed"):
        cursor.read(1)


@pytest.mark.parametrize("limit", [0, -1, True, 1.0, np.int64(1)])
def test_array_invalid_read_does_not_advance(limit):
    cursor = ArrayFrameCursor(frames(1))
    with pytest.raises(ValueError, match="positive integer"):
        cursor.read(limit)
    assert cursor.decoded_count == 0
    assert len(cursor.read(1)) == 1


@pytest.mark.parametrize("pixels", [
    None, np.empty((1, 2, 3, 4), dtype=np.uint8),
    np.empty((1, 0, 3, 3), dtype=np.uint8),
    np.empty((1, 2, 3, 3), dtype=np.float32),
    np.empty((2, 3, 3), dtype=np.uint8),
])
def test_invalid_array_rejected(pixels):
    with pytest.raises(ValueError, match="RGB8 array"):
        ArrayFrameCursor(pixels)


def test_prepared_array_independent_cursors_preserve_payload():
    pixels = frames(30)[:, :, ::-1, :]
    audio = (np.ones((2, 7), dtype=np.float32), 48000)
    source = SimpleNamespace(frames=pixels, fps=Fraction(24000, 1001), audio=audio, total=30)
    prepared = prepare_array_input(source)
    assert prepared.known_frames == 30 and prepared.fps == source.fps
    assert prepared.audio is audio and not prepared.requires_replay_digest
    with prepared.open_reader() as first:
        blocks = iter_decoded_blocks(first.read)
        block = next(blocks)
        np.testing.assert_array_equal(block.frames, pixels[:21])
        ref = weakref.ref(block.frames)
        del block
        blocks.close()
        assert ref() is None
        with prepared.open_reference_reader() as second:
            np.testing.assert_array_equal(second.read(4), pixels[:4])
        np.testing.assert_array_equal(first.read(8), pixels[21:29])


def test_prepared_empty_array_stays_empty():
    source = SimpleNamespace(frames=frames(0), fps=Fraction(30), audio=None)
    prepared = prepare_array_input(source)
    assert prepared.known_frames == 0
    with prepared.open_reader() as cursor:
        with pytest.raises(ValueError, match="No decodable video frames"):
            next(iter_decoded_blocks(cursor.read))


@pytest.mark.parametrize("phase", [1, 2])
def test_array_cancellation_never_publishes_partial_read(phase):
    primary = Cancelled("array")
    calls = 0

    def cancel():
        nonlocal calls
        calls += 1
        if calls == phase:
            raise primary

    with ArrayFrameCursor(frames(4), cancel) as cursor:
        with pytest.raises(Cancelled) as caught:
            cursor.read(2)
        assert caught.value is primary
        assert cursor.failed and not cursor.eof and cursor.decoded_count == 0
        with pytest.raises(RuntimeError, match="failed array"):
            cursor.read(1)


def fake_video():
    return SimpleNamespace(
        get_active_trim_window=lambda: (0, 0),
        get_frame_rate=lambda: Fraction(25),
        get_stream_source=lambda: "source",
        get_frame_count=lambda: pytest.fail("unexpected count"),
    )


def test_prepared_file_failed_audio_prevents_publication(monkeypatch):
    error = Cancelled("audio failure")

    def fail_audio(*args):
        raise error

    monkeypatch.setattr(input_source, "read_file_audio", fail_audio)
    monkeypatch.setattr(input_source, "SequentialFrameReader",
                        lambda *args: pytest.fail("video cursor opened"))
    with pytest.raises(Cancelled) as caught:
        prepare_file_input(fake_video())
    assert caught.value is error


def test_prepared_file_rejects_overlap_and_uncertain_close(monkeypatch):
    monkeypatch.setattr(input_source, "read_file_audio", lambda *args: None)
    opened = []

    class Container:
        streams = SimpleNamespace(video=[SimpleNamespace(time_base=Fraction(1, 25))])
        def decode(self, stream):
            return iter(())
        def close(self):
            raise OSError("uncertain native close")

    def open_container(source):
        opened.append(source)
        return Container()

    monkeypatch.setattr(frame_reader.av, "open", open_container)
    prepared = prepare_file_input(fake_video())
    cursor = prepared.open_reader()
    with pytest.raises(RuntimeError, match="not successfully closed"):
        prepared.open_reference_reader()
    with pytest.raises(OSError, match="uncertain"):
        cursor.close()
    assert cursor.closed and not cursor.close_succeeded
    cursor.close()
    with pytest.raises(RuntimeError, match="not successfully closed"):
        prepared.open_reference_reader()
    assert opened == ["source"]


def test_prepared_file_constructor_failure_blocks_new_cursor(monkeypatch):
    monkeypatch.setattr(input_source, "read_file_audio", lambda *args: None)
    primary = OSError("open failed")
    attempts = []

    def fail_open(source):
        attempts.append(source)
        raise primary

    monkeypatch.setattr(frame_reader.av, "open", fail_open)
    prepared = prepare_file_input(fake_video())
    with pytest.raises(OSError) as caught:
        prepared.open_reader()
    assert caught.value is primary
    with pytest.raises(RuntimeError, match="not successfully closed"):
        prepared.open_reference_reader()
    assert attempts == ["source"]



@pytest.mark.parametrize("count", [0, 4, 5])
def test_array_cached_eof_remains_cancellable(count):
    primary = Cancelled("cached array EOF")
    armed = False
    checks = 0

    def cancel():
        nonlocal checks
        checks += 1
        if armed:
            raise primary

    with ArrayFrameCursor(frames(count), cancel) as cursor:
        while not cursor.eof:
            cursor.read(4)
        assert cursor.decoded_count == count
        before = checks
        assert cursor.read(1) is None
        assert checks == before + 1
        armed = True
        with pytest.raises(Cancelled) as caught:
            cursor.read(1)
        assert caught.value is primary
        assert cursor.failed and not cursor.eof
        assert cursor.decoded_count == count
        with pytest.raises(RuntimeError, match="failed array"):
            cursor.read(1)


@pytest.mark.parametrize("catch_nested", [False, True])
@pytest.mark.parametrize("after_close", [False, True])
def test_file_acquisition_reserved_before_callback(monkeypatch, catch_nested, after_close):
    monkeypatch.setattr(input_source, "read_file_audio", lambda *args: None)
    opened = []
    active = []
    rejected = []

    class Container:
        streams = SimpleNamespace(video=[SimpleNamespace(time_base=Fraction(1, 25))])

        def decode(self, stream):
            return iter(())

        def close(self):
            assert active == [self]
            active.pop()

    def open_container(source):
        assert not active, "second live native cursor"
        container = Container()
        opened.append(container)
        active.append(container)
        return container

    monkeypatch.setattr(frame_reader.av, "open", open_container)
    armed = False

    def cancel():
        nonlocal armed
        if armed:
            armed = False
            try:
                nested = prepared.open_reference_reader()
            except RuntimeError as error:
                assert "not successfully closed" in str(error)
                rejected.append(error)
                if not catch_nested:
                    raise
            else:
                nested.close()
                pytest.fail("nested file cursor was admitted")

    prepared = prepare_file_input(fake_video(), cancel)
    if after_close:
        with prepared.open_reader() as first:
            assert first.read(1) is None
        assert first.close_succeeded and not active

    before = len(opened)
    armed = True
    if catch_nested:
        with prepared.open_reader() as outer:
            assert len(opened) == before + 1 and len(active) == 1
            assert len(rejected) == 1
            with pytest.raises(RuntimeError, match="not successfully closed"):
                prepared.open_reference_reader()
            assert len(opened) == before + 1
        assert outer.close_succeeded and not active
        with prepared.open_reference_reader() as replay:
            assert replay.read(1) is None
        assert len(opened) == before + 2 and not active
    else:
        with pytest.raises(RuntimeError, match="not successfully closed") as caught:
            prepared.open_reader()
        assert len(rejected) == 1 and caught.value is rejected[0]
        assert len(opened) == before and not active
        with pytest.raises(RuntimeError, match="not successfully closed"):
            prepared.open_reference_reader()
        assert len(opened) == before


def test_file_cancellation_before_constructor_fails_closed(monkeypatch):
    monkeypatch.setattr(input_source, "read_file_audio", lambda *args: None)
    monkeypatch.setattr(frame_reader.av, "open", lambda *args: pytest.fail("native open"))
    primary = Cancelled("before constructor")
    armed = False

    def cancel():
        if armed:
            raise primary

    prepared = prepare_file_input(fake_video(), cancel)
    armed = True
    with pytest.raises(Cancelled) as caught:
        prepared.open_reader()
    assert caught.value is primary
    armed = False
    with pytest.raises(RuntimeError, match="not successfully closed"):
        prepared.open_reference_reader()

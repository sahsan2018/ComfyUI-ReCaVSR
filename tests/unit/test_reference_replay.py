from hashlib import sha256
import weakref

import numpy as np
import pytest

from recavsr.input_source import ArrayFrameCursor
from recavsr.replay import RGB8Digest, ReplayVerifier


def pixels(start, count):
    ids = np.arange(start, start + count, dtype=np.uint32)
    result = np.zeros((count, 2, 3, 3), dtype=np.uint8)
    result[..., 0] = (ids & 255)[:, None, None]
    result[..., 1] = ((ids >> 8) & 255)[:, None, None]
    result[..., 2] = ((ids >> 16) & 255)[:, None, None]
    return result


def fingerprint(frames):
    digest = RGB8Digest()
    digest.update(frames)
    return digest.snapshot()


@pytest.mark.parametrize("count", [1, 21, 22, 30, 601])
def test_digest_independent_of_chunk_boundaries(count):
    frames = pixels(0, count)
    digest = RGB8Digest()
    digest.update(frames[:21])
    for start in range(21, count, 8):
        digest.update(frames[start:start + 8])
    expected = digest.snapshot()
    assert expected.sha256 == sha256(frames.tobytes()).hexdigest()
    assert expected.count == count and expected.shape == (2, 3, 3)
    with ArrayFrameCursor(frames) as cursor:
        replay = ReplayVerifier(cursor, count, expected.shape, expected)
        for start in range(0, count, 4):
            np.testing.assert_array_equal(replay.read_exact(min(4, count - start)),
                                          frames[start:start + 4])
        assert not replay.verified
        replay.finish()
        assert replay.verified and replay.count == count
        replay.finish()
        with pytest.raises(RuntimeError, match="already verified"):
            replay.read_exact(1)


@pytest.mark.parametrize("mutation", ["short", "extra", "geometry", "swap", "pixel"])
def test_replay_rejects_mismatch(mutation):
    original = pixels(0, 30)
    expected = fingerprint(original)
    actual = original.copy()
    if mutation == "short":
        actual = actual[:-1]
    elif mutation == "extra":
        actual = np.concatenate((actual, pixels(30, 1)))
    elif mutation == "geometry":
        actual = actual[:, :1].copy()
    elif mutation == "swap":
        actual[[0, 29]] = actual[[29, 0]]
    else:
        actual[23, 1, 2, 2] ^= 1
    match = {"short": "batch length", "extra": "excess", "geometry": "geometry",
             "swap": "digest mismatch", "pixel": "digest mismatch"}[mutation]
    with ArrayFrameCursor(actual) as cursor:
        replay = ReplayVerifier(cursor, 30, expected.shape, expected)
        with pytest.raises(ValueError, match=match):
            for start in range(0, 30, 4):
                replay.read_exact(min(4, 30 - start))
            replay.finish()
        assert replay.failed and not replay.verified
        with pytest.raises(RuntimeError, match="failed reference"):
            replay.finish()


def test_array_replay_uses_no_digest_and_supports_strided_views(monkeypatch):
    import recavsr.replay as module
    monkeypatch.setattr(module, "RGB8Digest", lambda: pytest.fail("unexpected digest"))
    frames = pixels(0, 5)[:, :, ::-1, :]
    with ArrayFrameCursor(frames) as cursor:
        replay = ReplayVerifier(cursor, 5, frames.shape[1:])
        np.testing.assert_array_equal(replay.read_exact(4), frames[:4])
        np.testing.assert_array_equal(replay.read_exact(1), frames[4:])
        replay.finish()
        assert replay.verified


@pytest.mark.parametrize("bad", [None, np.empty((0, 2, 3, 3), dtype=np.uint8),
                                  np.empty((1, 2, 3, 3), dtype=np.float32),
                                  np.empty((2, 3, 3), dtype=np.uint8)])
def test_digest_rejects_invalid_frames(bad):
    digest = RGB8Digest()
    with pytest.raises(ValueError, match="nonempty RGB8"):
        digest.update(bad)
    assert digest.count == 0
    with pytest.raises(ValueError, match="empty"):
        digest.snapshot()


def test_digest_rejects_noncontiguous_file_frames_and_geometry():
    digest = RGB8Digest()
    digest.update(pixels(0, 1))
    expected = digest.snapshot()
    with pytest.raises(ValueError, match="contiguous"):
        digest.update(pixels(1, 1)[:, :, ::-1, :])
    with pytest.raises(ValueError, match="geometry"):
        digest.update(np.zeros((1, 4, 3, 3), dtype=np.uint8))
    assert digest.snapshot() == expected


@pytest.mark.parametrize("result", [None, pixels(0, 0), pixels(0, 5)])
def test_replay_rejects_missing_empty_or_oversized_batch(result):
    class Reader:
        def read(self, limit):
            return result
    replay = ReplayVerifier(Reader(), 4, (2, 3, 3))
    with pytest.raises(ValueError):
        replay.read_exact(4)
    assert replay.failed and replay.count == 0


def test_replay_requires_explicit_complete_consumption():
    with ArrayFrameCursor(pixels(0, 4)) as cursor:
        replay = ReplayVerifier(cursor, 4, (2, 3, 3))
        replay.read_exact(2)
        with pytest.raises(ValueError, match="incomplete"):
            replay.finish()
        assert replay.failed and not replay.verified


def test_replay_rejects_inconsistent_inference_fingerprint():
    expected = fingerprint(pixels(0, 4))
    with ArrayFrameCursor(pixels(0, 5)) as cursor:
        with pytest.raises(ValueError, match="fingerprint count/geometry"):
            ReplayVerifier(cursor, 5, expected.shape, expected)


@pytest.mark.parametrize("phase", ["read", "eof"])
def test_replay_cancellation_is_not_success(phase):
    class Cancelled(BaseException):
        pass
    primary = Cancelled("replay")
    class Reader:
        def read(self, limit):
            if phase == "read" or limit == 1:
                raise primary
            return pixels(0, limit)
    replay = ReplayVerifier(Reader(), 4, (2, 3, 3))
    with pytest.raises(Cancelled) as caught:
        replay.read_exact(4)
        replay.finish()
    assert caught.value is primary
    assert replay.failed and not replay.verified


@pytest.mark.parametrize("count", [30, 10001])
def test_replay_and_digest_do_not_retain_arrays(count):
    digest = RGB8Digest()
    for start in range(0, count, 8):
        frames = pixels(start, min(8, count - start))
        reference = weakref.ref(frames)
        digest.update(frames)
        del frames
        assert reference() is None
    expected = digest.snapshot()

    class Reader:
        offset = 0
        previous = None
        high_water = 0
        def read(self, limit):
            if self.previous is not None:
                assert self.previous() is None
            take = min(limit, count - self.offset)
            if not take:
                return None
            frames = pixels(self.offset, take)
            self.offset += take
            self.previous = weakref.ref(frames)
            self.high_water = max(self.high_water, take)
            return frames

    reader = Reader()
    replay = ReplayVerifier(reader, count, expected.shape, expected)
    for start in range(0, count, 4):
        frames = replay.read_exact(min(4, count - start))
        del frames
    replay.finish()
    assert replay.verified and reader.high_water == 4



@pytest.mark.parametrize("count", [4, 5])
def test_array_replay_cached_eof_cancellation(count):
    class Cancelled(BaseException):
        pass

    primary = Cancelled("array replay terminal")
    armed = False

    def cancel():
        if armed:
            raise primary

    frames = pixels(0, count)
    with ArrayFrameCursor(frames, cancel) as cursor:
        replay = ReplayVerifier(cursor, count, frames.shape[1:])
        for start in range(0, count, 4):
            take = min(4, count - start)
            np.testing.assert_array_equal(replay.read_exact(take), frames[start:start + take])
        assert cursor.eof and not replay.verified
        armed = True
        with pytest.raises(Cancelled) as caught:
            replay.finish()
        assert caught.value is primary
        assert replay.failed and not replay.verified and replay.count == count
        assert cursor.failed and not cursor.eof and cursor.decoded_count == count
        with pytest.raises(RuntimeError, match="failed reference"):
            replay.finish()


def test_digest_free_geometry_rejected_before_reference_return():
    # A digest must not mask a missing early geometry check.
    frames = pixels(0, 4)[:, :1]
    with ArrayFrameCursor(frames) as cursor:
        replay = ReplayVerifier(cursor, 4, (2, 3, 3))
        with pytest.raises(ValueError, match="reference replay geometry mismatch"):
            replay.read_exact(4)
        assert replay.count == 0 and replay.failed and not replay.verified
        with pytest.raises(RuntimeError, match="failed reference"):
            replay.finish()

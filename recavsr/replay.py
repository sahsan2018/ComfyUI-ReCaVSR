"""Bounded reference replay checks for corrected full-VAE output.

Only file-backed corrected VAE needs an ordered pixel digest. Its source
arrays are contiguous RGB8 from SequentialFrameReader. The orchestration
owns and closes the cursor; this module retains no returned reference arrays.
"""
from dataclasses import dataclass
import hashlib

import numpy as np


def _rgb8_shape(frames):
    if (not isinstance(frames, np.ndarray) or frames.dtype != np.uint8
            or frames.ndim != 4 or frames.shape[-1] != 3
            or len(frames) == 0 or min(frames.shape[1:3]) <= 0):
        raise ValueError("ReCaVSR: expected nonempty RGB8 references [T, H, W, 3].")
    return frames.shape[1:]


@dataclass(frozen=True)
class ReferenceFingerprint:
    count: int
    shape: tuple[int, int, int]
    sha256: str


class RGB8Digest:
    """Constant-size ordered digest, independent of traversal chunk lengths."""

    def __init__(self):
        self._hash = hashlib.sha256()
        self.count = 0
        self.shape = None

    def update(self, frames):
        shape = _rgb8_shape(frames)
        if self.shape is not None and shape != self.shape:
            raise ValueError("ReCaVSR: reference geometry changed.")
        if not frames.flags.c_contiguous:
            raise ValueError("ReCaVSR: file reference digest requires contiguous RGB8.")
        # No tobytes() copy or stored view; hash the accepted pixels in order.
        with memoryview(frames).cast("B") as data:
            self._hash.update(data)
        self.shape = shape
        self.count += len(frames)

    def snapshot(self):
        if self.count == 0:
            raise ValueError("ReCaVSR: cannot fingerprint empty references.")
        return ReferenceFingerprint(self.count, self.shape, self._hash.hexdigest())


class ReplayVerifier:
    """Read exact reference batches and require EOF/integrity before finish.

    Caller owns the cursor, closes it on every exit and must drop each returned
    array/view before the next read. For arrays omit the fingerprint; validate
    count and shape using the same retained backing data. For file replay
    provide the fingerprint from the inference traversal. Errors poison this
    verifier; no successful verification may follow a failed replay.
    """

    def __init__(self, reader, expected_count, expected_shape, fingerprint=None):
        if (not isinstance(expected_count, int) or isinstance(expected_count, bool)
                or expected_count <= 0):
            raise ValueError("ReCaVSR: expected reference count must be a positive integer.")
        shape = tuple(expected_shape)
        if len(shape) != 3 or shape[-1] != 3 or min(shape[:2]) <= 0:
            raise ValueError("ReCaVSR: invalid expected reference geometry.")
        if fingerprint is not None and (fingerprint.count != expected_count or fingerprint.shape != shape):
            raise ValueError("ReCaVSR: inference fingerprint count/geometry mismatch.")
        self.reader = reader
        self.expected_count = expected_count
        self.expected_shape = shape
        self.fingerprint = fingerprint
        self._digest = RGB8Digest() if fingerprint is not None else None
        self.count = 0
        self.failed = False
        self.verified = False

    def _check_pending(self):
        if self.failed:
            raise RuntimeError("ReCaVSR: cannot resume failed reference replay.")
        if self.verified:
            raise RuntimeError("ReCaVSR: reference replay already verified.")

    def read_exact(self, count):
        self._check_pending()
        if (not isinstance(count, int) or isinstance(count, bool)
                or not 0 < count <= self.expected_count - self.count):
            raise ValueError("ReCaVSR: invalid reference batch length.")
        try:
            frames = self.reader.read(count)
            if frames is None:
                raise ValueError("ReCaVSR: short reference replay.")
            shape = _rgb8_shape(frames)
            if len(frames) != count:
                raise ValueError("ReCaVSR: unexpected reference replay batch length.")
            if shape != self.expected_shape:
                raise ValueError("ReCaVSR: reference replay geometry mismatch.")
            if self._digest is not None:
                self._digest.update(frames)
            self.count += count
            return frames
        except BaseException:
            self.failed = True
            raise

    def finish(self):
        if self.verified:
            return
        self._check_pending()
        try:
            if self.count != self.expected_count:
                raise ValueError("ReCaVSR: incomplete reference replay.")
            if self.reader.read(1) is not None:
                raise ValueError("ReCaVSR: excess reference replay frames.")
            if self._digest is not None and self._digest.snapshot() != self.fingerprint:
                raise ValueError("ReCaVSR: reference replay RGB8 digest mismatch.")
            self.verified = True
        except BaseException:
            self.failed = True
            raise

"""Prepared file/array inputs for Stage 1C; no Torch or ComfyUI imports.

One producer owns a prepared input. File cursors must be opened serially,
including reference replay, because the VIDEO may return a borrowed BytesIO.
Array inputs retain their existing RGB8 backing array and can use fresh views.
"""
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable

import numpy as np

from .frame_reader import ResolvedVideoInput, SequentialFrameReader, read_file_audio, _checkpoint


@dataclass(frozen=True)
class PreparedInput:
    fps: Fraction
    audio: tuple[np.ndarray, int] | None
    known_frames: int | None
    open_reader: Callable
    requires_replay_digest: bool

    def open_reference_reader(self):
        """Fresh cursor from the start of the same resolved input."""
        return self.open_reader()


class ArrayFrameCursor:
    """Forward views over already converted RGB8 frames; no extra full copy."""

    def __init__(self, frames, check_cancel=None):
        if (not isinstance(frames, np.ndarray) or frames.dtype != np.uint8
                or frames.ndim != 4 or frames.shape[-1] != 3
                or min(frames.shape[1:3]) <= 0):
            raise ValueError("ReCaVSR: expected RGB8 array [T, H, W, 3].")
        self._frames = frames
        self._check_cancel = check_cancel
        self.decoded_count = 0
        self.eof = False
        self.failed = False
        self.closed = False

    def read(self, limit):
        if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
            raise ValueError("ReCaVSR: frame read limit must be a positive integer.")
        if self.closed:
            raise RuntimeError("ReCaVSR: cannot read a closed array cursor.")
        if self.failed:
            raise RuntimeError("ReCaVSR: cannot resume a failed array cursor.")
        try:
            _checkpoint(self._check_cancel)
            if self.eof:
                return None
            stop = min(self.decoded_count + limit, len(self._frames))
            result = self._frames[self.decoded_count:stop]
            _checkpoint(self._check_cancel)
            self.decoded_count = stop
            self.eof = stop == len(self._frames)
            return result if len(result) else None
        except BaseException:
            self.failed = True
            self.eof = False
            raise

    def close(self):
        if not self.closed:
            self.closed = True
            self._frames = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
        return False


def prepare_array_input(source, check_cancel=None):
    """Adapt an existing ArrayFrames (conversion and audio policy stay there)."""
    _checkpoint(check_cancel)
    frames = source.frames
    # Validate before publishing the adapter, without copying pixels.
    with ArrayFrameCursor(frames):
        pass

    def open_reader():
        _checkpoint(check_cancel)
        return ArrayFrameCursor(frames, check_cancel)

    return PreparedInput(source.fps, source.audio, len(frames), open_reader, False)


def prepare_file_input(video, check_cancel=None):
    """Resolve once, complete audio, then permit serial video cursors.

    This factory is intentionally fail-closed: an uncertain close or a failed
    reader construction prohibits another traversal within this invocation.
    This is not a cross-invocation lock for VIDEO objects shared elsewhere.
    """
    resolved = ResolvedVideoInput.resolve(video, check_cancel)
    audio = read_file_audio(resolved, check_cancel)
    previous = None
    acquisition_failed = False

    def open_reader():
        nonlocal previous, acquisition_failed
        if acquisition_failed or (previous is not None and not previous.close_succeeded):
            raise RuntimeError("ReCaVSR: prior video cursor not successfully closed.")
        # Reserve before invoking callback code: same-thread re-entry must
        # not open a second cursor. A raised callback/constructor leaves
        # this invocation failed closed, just like uncertain native close.
        acquisition_failed = True
        _checkpoint(check_cancel)
        previous = SequentialFrameReader(resolved, check_cancel)
        acquisition_failed = False
        return previous

    return PreparedInput(resolved.fps, audio, None, open_reader, True)

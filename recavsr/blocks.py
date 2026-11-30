"""EOF-driven blocks with caller-owned source references; no model runtime imports."""
from dataclasses import dataclass

import numpy as np

from .scheduling import BODY_FRAMES, PREFIX_FRAMES


def _is_int(value):
    """Python integer indices only; exclude bool and NumPy integer scalars."""
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class DecodedBlock:
    """Actual RGB8 frames, indexed relative to the active trim.

    The caller owns this array and its views until postprocessing finishes.
    Treat pixels as read-only by contract (frozen fields do not freeze NumPy).
    """

    start: int
    frames: np.ndarray
    model_length: int

    def __post_init__(self):
        if not _is_int(self.start) or self.start < 0:
            raise ValueError("ReCaVSR: block start must be a nonnegative integer.")
        expected = PREFIX_FRAMES if self.start == 0 else BODY_FRAMES
        if not _is_int(self.model_length):
            raise ValueError("ReCaVSR: model block length must be an integer.")
        if self.model_length != expected:
            raise ValueError(f"ReCaVSR: expected model block length {expected}.")
        if (not isinstance(self.frames, np.ndarray) or self.frames.dtype != np.uint8
                or self.frames.ndim != 4 or self.frames.shape[-1] != 3
                or min(self.frames.shape[1:3]) <= 0 or not 0 < len(self.frames) <= expected):
            raise ValueError("ReCaVSR: block must contain 1 to model_length nonempty RGB8 frames.")

    @property
    def valid(self):
        return len(self.frames)

    @property
    def stop(self):
        return self.start + self.valid

    def references(self, start, stop):
        """Exact nonempty half-open slice; no reading, eviction or negative wraparound."""
        if not _is_int(start) or not _is_int(stop):
            raise ValueError("ReCaVSR: source reference bounds must be integers.")
        if not self.start <= start < stop <= self.stop:
            raise ValueError(
                f"ReCaVSR: requested source range [{start}, {stop}) "
                f"outside retained block [{self.start}, {self.stop})."
            )
        return self.frames[start - self.start:stop - self.start]


def iter_decoded_blocks(read):
    """Call read(limit) lazily, using actual returned length, never metadata.

    None means terminal exhaustion. A nonempty short read is also terminal.
    The first empty read is an error. The caller must release its previous
    block and any views before requesting the next to avoid retaining arrays.
    """
    start = 0
    shape = None
    while True:
        limit = PREFIX_FRAMES if start == 0 else BODY_FRAMES
        frames = read(limit)
        if frames is None:
            if start == 0:
                raise ValueError("ReCaVSR: No decodable video frames found.")
            return
        block = DecodedBlock(start, frames, limit)
        if shape is None:
            shape = frames.shape[1:]
        elif frames.shape[1:] != shape:
            raise ValueError("ReCaVSR: source frame geometry changed between blocks.")
        start = block.stop
        final = block.valid < limit
        yield block
        # Do not retain the previous array while performing the next read.
        del block, frames
        if final:
            return

"""File-backed video input, independent of the model and tensor runtime.

The legacy two-pass reader remains active until Stage 1C. The new sequential
reader is tested independently and does not retain previously returned blocks.
"""
from dataclasses import dataclass
from fractions import Fraction
import logging

import av
import numpy as np


log = logging.getLogger(__name__)


def _checkpoint(check_cancel):
    if check_cancel is not None:
        check_cancel()


def count_decoded_frames(video):
    """Count actual decoded video frames within the active trim window."""
    start, duration = video.get_active_trim_window()

    with av.open(video.get_stream_source()) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"

        start_pts = int(start / stream.time_base)
        end_pts = (
            int((start + duration) / stream.time_base)
            if duration else None
        )

        if start_pts:
            container.seek(start_pts, stream=stream)

        count = 0

        for frame in container.decode(stream):
            pts = frame.pts

            if pts is not None:
                if pts < start_pts:
                    continue

                if end_pts is not None and pts >= end_pts:
                    break

            count += 1

    if count == 0:
        raise ValueError("ReCaVSR: No decodable video frames found.")

    return count


class FileFrames:
    """A file-backed VIDEO decoded forward as rgb24, keeping only the frames a block still needs. Honours the
    VIDEO's trim window as ComfyUI's own decode does."""

    def __init__(self, video):
        self.video = video
        self.fps = video.get_frame_rate()
        self.total = count_decoded_frames(video)
        self.container = av.open(video.get_stream_source())
        stream = self.container.streams.video[0]
        stream.thread_type = "AUTO"
        start, duration = video.get_active_trim_window()
        self.start_pts, self.end_pts = int(start / stream.time_base), int((start + duration) / stream.time_base) if duration else None
        if self.start_pts:
            self.container.seek(self.start_pts, stream=stream)
        self.frames = (f for f in self.container.decode(stream) if f.pts is None or f.pts >= self.start_pts)
        self.cache, self.first = [], 0

    def get(self, start, stop):
        while self.first + len(self.cache) < stop:
            frame = next(self.frames, None)
            if frame is None or (self.end_pts is not None and frame.pts is not None and frame.pts >= self.end_pts):
                break
            self.cache.append(frame.to_ndarray(format="rgb24"))
        if start > self.first:
            del self.cache[:start - self.first]
            self.first = start
        return np.stack(self.cache[start - self.first:stop - self.first])

    @property
    def audio(self):
        """(samples [C, S] float32, sample rate) of the first audio stream within the trim window, or None."""
        with av.open(self.video.get_stream_source()) as container:
            if not container.streams.audio:
                return None
            stream = container.streams.audio[0]
            start, duration = self.video.get_active_trim_window()
            resampler = av.AudioResampler(format="fltp")
            chunks = [f.to_ndarray() for frame in container.decode(stream) for f in resampler.resample(frame)]
            if not chunks:
                return None
            samples, rate = np.concatenate(chunks, 1), stream.rate
            first = int(start * rate)
            return samples[:, first:first + int(duration * rate)] if duration else samples[:, first:], rate

    def close(self):
        self.container.close()


@dataclass(frozen=True)
class ResolvedVideoInput:
    """A borrowed VIDEO and its resolved trim/rate, reusable for sequential replay.

    Resolve metadata before opening an inference container. In particular, the
    installed ComfyUI may scan to resolve an end-relative trim. Never request
    get_frame_count(). Do not open simultaneous readers over a shared buffer.
    """

    video: object
    start: float | Fraction
    duration: float | Fraction
    fps: Fraction

    @classmethod
    def resolve(cls, video, check_cancel=None):
        _checkpoint(check_cancel)
        start, duration = video.get_active_trim_window()
        _checkpoint(check_cancel)
        fps = video.get_frame_rate()
        _checkpoint(check_cancel)
        return cls(video, start, duration, fps)


def _decode_audio(container, resolved, check_cancel):
    _checkpoint(check_cancel)
    if not container.streams.audio:
        return None
    stream = container.streams.audio[0]
    resampler = av.AudioResampler(format="fltp")
    chunks = []
    # Preserve legacy resampling, including no explicit resampler flush.
    # Check around native advancement, not just accepted audio chunks.
    frames = iter(container.decode(stream))
    while True:
        _checkpoint(check_cancel)
        try:
            frame = next(frames)
        except StopIteration:
            break
        _checkpoint(check_cancel)
        for converted in resampler.resample(frame):
            _checkpoint(check_cancel)
            chunks.append(converted.to_ndarray())
            _checkpoint(check_cancel)
    _checkpoint(check_cancel)
    if not chunks:
        return None
    samples, rate = np.concatenate(chunks, 1), stream.rate
    first = int(resolved.start * rate)
    duration = resolved.duration
    result = samples[:, first:first + int(duration * rate)] if duration else samples[:, first:]
    _checkpoint(check_cancel)
    return result, rate


def read_file_audio(resolved: ResolvedVideoInput, check_cancel=None):
    """Read the existing audio payload before opening a video cursor.

    Own only this container. Use the already resolved trim; do not rewind a
    borrowed source while another cursor is live. Whole-audio memory remains
    duration-dependent. A failed close prevents successful preparation.
    """
    _checkpoint(check_cancel)
    source = resolved.video.get_stream_source()
    _checkpoint(check_cancel)
    container = av.open(source)
    try:
        result = _decode_audio(container, resolved, check_cancel)
    except BaseException:
        try:
            container.close()
        except BaseException:
            try:
                log.exception("ReCaVSR: secondary error closing audio reader")
            except BaseException:
                pass
        raise
    container.close()
    _checkpoint(check_cancel)
    return result


class SequentialFrameReader:
    """Read accepted frames once, transferring RGB8 blocks to the caller.

    Own the PyAV container, not the VIDEO or its underlying file-like object.
    A read returns up to limit frames, or None at terminal EOF. A nonempty
    short read is final. No previously returned frame arrays are cached here.
    decoded_count counts frames in successfully returned arrays. Any failed
    read poisons this reader; it cannot be resumed or mistaken for normal EOF.
    """

    def __init__(self, resolved: ResolvedVideoInput, check_cancel=None):
        self.fps = resolved.fps
        self._check_cancel = check_cancel
        self._close_succeeded = False
        self.decoded_count = 0
        self.eof = False
        self.closed = False
        self.failed = False
        self._shape = None
        self._container = None
        self._frames = None
        try:
            _checkpoint(self._check_cancel)
            # The VIDEO rewinds its borrowed BytesIO here, if applicable.
            source = resolved.video.get_stream_source()
            _checkpoint(self._check_cancel)
            self._container = av.open(source)
            _checkpoint(self._check_cancel)
            stream = self._container.streams.video[0]
            stream.thread_type = "AUTO"
            # Preserve baseline integer conversion and raw stream PTS origin.
            self._start_pts = int(resolved.start / stream.time_base)
            self._end_pts = (
                int((resolved.start + resolved.duration) / stream.time_base)
                if resolved.duration else None
            )
            if self._start_pts:
                self._container.seek(self._start_pts, stream=stream)
            _checkpoint(self._check_cancel)
            self._frames = iter(self._container.decode(stream))
            _checkpoint(self._check_cancel)
        except BaseException:
            self._close_preserving_error()
            raise

    def read(self, limit):
        if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
            raise ValueError("ReCaVSR: frame read limit must be a positive integer.")
        if self.closed:
            raise RuntimeError("ReCaVSR: cannot read a closed video reader.")
        if self.failed:
            raise RuntimeError("ReCaVSR: cannot resume a failed video reader.")
        frames = []
        reached_eof = False
        try:
            if self.eof:
                # A cached terminal result is still a cancellable read.
                _checkpoint(self._check_cancel)
                return None
            while len(frames) < limit:
                _checkpoint(self._check_cancel)
                # Only exhaustion of the decoder itself is normal EOF.
                try:
                    frame = next(self._frames)
                except StopIteration:
                    reached_eof = True
                    break
                # This check also covers frames skipped by the PTS filter.
                _checkpoint(self._check_cancel)
                pts = frame.pts
                if pts is not None:
                    if pts < self._start_pts:
                        continue
                    if self._end_pts is not None and pts >= self._end_pts:
                        reached_eof = True
                        break

                rgb = frame.to_ndarray(format="rgb24")
                _checkpoint(self._check_cancel)
                if (rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3
                        or min(rgb.shape[:2]) <= 0):
                    raise ValueError(f"ReCaVSR: expected nonempty RGB8 frame, got {rgb.shape} {rgb.dtype}.")
                if self._shape is None:
                    self._shape = rgb.shape
                elif rgb.shape != self._shape:
                    raise ValueError(
                        f"ReCaVSR: source frame geometry changed from {self._shape} to {rgb.shape} "
                        f"at accepted frame {self.decoded_count + len(frames)}."
                    )
                frames.append(rgb)

            # Publish terminal exhaustion only after the read succeeds.
            # Allocation can fail even after reaching the final boundary.
            _checkpoint(self._check_cancel)
            if not frames:
                self.eof = reached_eof
                return None
            result = np.stack(frames)
            _checkpoint(self._check_cancel)
            self.decoded_count += len(result)
            self.eof = reached_eof
            return result
        except BaseException:
            self.failed = True
            self.eof = False
            raise

    def close(self):
        """Close once, without explicitly closing the borrowed source object."""
        if self.closed:
            return
        self.closed = True
        self._frames = None
        container, self._container = self._container, None
        if container is not None:
            container.close()
        self._close_succeeded = True

    @property
    def close_succeeded(self):
        """True only after successful close; never retry an uncertain close."""
        return self._close_succeeded

    def _close_preserving_error(self):
        try:
            self.close()
        except BaseException:
            # Diagnostic handlers can fail too. This helper only runs while
            # preserving an existing primary exception.
            try:
                log.exception("ReCaVSR: secondary error closing sequential video reader")
            except BaseException:
                pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if exc_type is None:
            self.close()
        else:
            self._close_preserving_error()
        return False

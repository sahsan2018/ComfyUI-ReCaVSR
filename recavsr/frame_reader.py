"""File-backed video input, independent of the model and tensor runtime.

The baseline two-pass counting and forward-cache behavior are intentionally unchanged.
"""
import av
import numpy as np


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

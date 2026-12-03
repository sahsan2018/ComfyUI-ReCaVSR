"""Shared test fixtures; no imports of ComfyUI or the model runtime."""
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest


@dataclass
class VideoInput:
    """Minimal stand-in for the file-backed ComfyUI VIDEO protocol used by the sequential reader."""

    path: Path
    start: Fraction = Fraction(0)
    duration: Fraction = Fraction(0)
    metadata_count: int | None = None
    count_calls: int = 0

    def get_stream_source(self):
        return str(self.path)

    def get_active_trim_window(self):
        return self.start, self.duration

    def get_frame_rate(self):
        return Fraction(25)

    def get_frame_count(self):
        self.count_calls += 1
        return self.metadata_count


@pytest.fixture
def make_video(tmp_path):
    """Generate tiny FFV1/bgr0 clips with RGB8 patterns and exact 25fps timestamps.

    unique_ids encodes the frame index in one RGB pixel (24 bits); the
    default preserves the historical red-channel pattern, which repeats at 256.
    """
    serial = 0

    def make(count, *, start=0, duration=0, metadata_count=None, pts_offset=0, unique_ids=False):
        nonlocal serial
        if unique_ids and count > 2**24:
            raise ValueError("unique_ids supports at most 2**24 frames")
        path = tmp_path / f"fixture-{serial}.mkv"
        serial += 1
        frames = []
        with av.open(str(path), "w", format="matroska") as container:
            stream = container.add_stream("ffv1", rate=25)
            stream.width = 16
            stream.height = 16
            stream.pix_fmt = "bgr0"
            stream.codec_context.gop_size = 1
            for i in range(count):
                rgb = np.empty((16, 16, 3), dtype=np.uint8)
                rgb[..., 0] = i % 256
                rgb[..., 1] = np.arange(16, dtype=np.uint8)
                rgb[..., 2] = np.arange(16, dtype=np.uint8)[:, None] + 100
                if unique_ids:
                    rgb[0, 0] = [i & 0xFF, (i >> 8) & 0xFF, (i >> 16) & 0xFF]
                frames.append(rgb)
                frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                frame.pts = i + pts_offset
                frame.time_base = Fraction(1, 25)
                container.mux(stream.encode(frame))
            container.mux(stream.encode())
        return VideoInput(path, Fraction(start), Fraction(duration), metadata_count), np.stack(frames)

    return make

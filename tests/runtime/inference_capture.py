"""Local-only ordered RGB8 capture and comparison; no Torch or ComfyUI imports."""
from contextlib import contextmanager
import hashlib
import math
from pathlib import Path
import re

SHA256 = re.compile(r"[0-9a-f]{64}")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


class RGB8Capture:
    """Observe one frame at a time on the existing encoder thread.

    Keep only hashes unless explicitly asked to retain local raw RGB8.
    A raw capture is an uncompressed stream of HWC uint8 frames.
    """
    def __init__(self, width, height, count, raw_path=None):
        require(all(type(n) is int and n > 0 for n in (width, height, count)),
                "invalid capture geometry/count")
        self.width, self.height, self.count = width, height, count
        self.raw_path = Path(raw_path) if raw_path is not None else None
        self.handle = None
        self.digest = hashlib.sha256()
        self.hashes = []
        self.active = False

    def __enter__(self):
        require(not self.active and not self.hashes, "capture cannot be reused")
        if self.raw_path is not None:
            self.handle = self.raw_path.open("xb")
        self.active = True
        return self

    def observe(self, frame):
        require(self.active, "capture not active")
        require(str(frame.dtype) == "uint8" and frame.shape == (self.height, self.width, 3),
                "unexpected RGB8 geometry or dtype")
        require(len(self.hashes) < self.count, "too many submitted frames")
        data = frame.tobytes(order="C")
        self.digest.update(data)
        self.hashes.append(hashlib.sha256(data).hexdigest())
        if self.handle is not None:
            require(self.handle.write(data) == len(data), "short raw capture write")

    def __exit__(self, *exc):
        self.active = False
        if self.handle is not None:
            self.handle.close()
            self.handle = None

    def report(self):
        require(not self.active and len(self.hashes) == self.count, "incomplete capture")
        return dict(width=self.width, height=self.height, frames=self.count,
                    frame_sha256=list(self.hashes), stream_sha256=self.digest.hexdigest(),
                    raw_path=str(self.raw_path) if self.raw_path is not None else None)


class CaptureAV:
    """Module-local proxy forwarding original arguments to the real PyAV call."""
    def __init__(self, av, capture):
        self._av = av

        class VideoFrame:
            @staticmethod
            def from_ndarray(array, *args, **kwargs):
                require(kwargs.get("format") == "rgb24", "unexpected encoder input format")
                capture.observe(array)
                return av.VideoFrame.from_ndarray(array, *args, **kwargs)

        self.VideoFrame = VideoFrame

    def __getattr__(self, name):
        return getattr(self._av, name)


@contextmanager
def observe_writer(video_io, capture):
    original = video_io.av
    video_io.av = CaptureAV(original, capture)
    try:
        with capture:
            yield
    finally:
        video_io.av = original


def validate_report(report):
    require(isinstance(report, dict), "capture report must be an object")
    for name in ("width", "height", "frames"):
        require(type(report.get(name)) is int and report[name] > 0, "invalid capture " + name)
    hashes = report.get("frame_sha256")
    require(isinstance(hashes, list) and len(hashes) == report["frames"]
            and all(isinstance(x, str) and SHA256.fullmatch(x) for x in hashes),
            "invalid ordered frame hashes")
    digest = report.get("stream_sha256")
    require(isinstance(digest, str) and SHA256.fullmatch(digest), "invalid stream hash")
    require(report.get("raw_path") is None or isinstance(report["raw_path"], str), "invalid raw path")


def compare_captures(left, right):
    """Zero-based changed-frame indices; no automatic numerical tolerance."""
    validate_report(left)
    validate_report(right)
    require(all(left[key] == right[key] for key in ("width", "height", "frames")),
            "capture geometry/count mismatch")
    different = [i for i, (a, b) in enumerate(zip(left["frame_sha256"], right["frame_sha256"])) if a != b]
    same_stream = left["stream_sha256"] == right["stream_sha256"]
    require(same_stream == (not different), "inconsistent ordered capture hashes")
    result = dict(exact=same_stream, changed_frame_indices=different)
    require(bool(left.get("raw_path")) == bool(right.get("raw_path")), "unmatched raw capture option")
    if left.get("raw_path"):
        result["metrics"] = compare_raw(left, right)
        require(result["metrics"]["exact"] == same_stream, "raw/hash comparison disagreement")
    return result


def compare_raw(left, right):
    """Verify raw capture integrity, then accumulate RGB8 error one frame at a time."""
    import numpy as np

    validate_report(left)
    validate_report(right)
    require(all(left[key] == right[key] for key in ("width", "height", "frames")),
            "raw capture geometry/count mismatch")
    require(left.get("raw_path") and right.get("raw_path"), "raw captures required")
    pixels = left["width"] * left["height"]
    size = pixels * 3
    count = left["frames"]
    maximum = absolute_sum = squared_sum = changed_channels = changed_pixels = 0
    streams = [hashlib.sha256(), hashlib.sha256()]
    with Path(left["raw_path"]).open("rb") as a, Path(right["raw_path"]).open("rb") as b:
        for index in range(count):
            pair = (a.read(size), b.read(size))
            for data, report, digest in zip(pair, (left, right), streams):
                require(len(data) == size, "truncated raw capture")
                require(hashlib.sha256(data).hexdigest() == report["frame_sha256"][index],
                        "raw frame hash mismatch")
                digest.update(data)
            x, y = (np.frombuffer(data, dtype=np.uint8).astype(np.int16) for data in pair)
            delta = np.abs(x - y)
            maximum = max(maximum, int(delta.max()))
            absolute_sum += int(delta.sum(dtype=np.int64))
            squared_sum += int(np.square(delta, dtype=np.int32).sum(dtype=np.int64))
            changed_channels += int(np.count_nonzero(delta))
            changed_pixels += int(np.count_nonzero(np.any(delta.reshape(-1, 3), axis=1)))
        require(not a.read(1) and not b.read(1), "trailing raw capture data")
    require(all(d.hexdigest() == report["stream_sha256"]
                for d, report in zip(streams, (left, right))), "raw stream hash mismatch")
    channels = size * count
    mse = squared_sum / channels
    return dict(exact=maximum == 0, max_channel_error=maximum,
                mean_absolute_channel_error=absolute_sum / channels, mse=mse,
                changed_channels=changed_channels, changed_pixels=changed_pixels,
                changed_channel_percent=100 * changed_channels / channels,
                changed_pixel_percent=100 * changed_pixels / (pixels * count),
                psnr_db=10 * math.log10(255**2 / mse) if mse else None)

"""Synthetic CPU tests of the actual ordered capture and metrics helpers."""
import hashlib
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

PATH = Path(__file__).resolve().parents[1] / "runtime/inference_capture.py"
spec = importlib.util.spec_from_file_location("inference_capture_test", PATH)
cap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cap)


def record(frames, path=None):
    h, w, _ = frames[0].shape
    with cap.RGB8Capture(w, h, len(frames), path) as c:
        for frame in frames:
            c.observe(frame)
    return c.report()


def pixels(n):
    return np.full((1, 2, 3), n, dtype=np.uint8)


def test_exact_and_ordered_hashes():
    frames = [pixels(1), pixels(2), pixels(3)]
    a = record(frames)
    assert a["stream_sha256"] == hashlib.sha256(b"".join(f.tobytes() for f in frames)).hexdigest()
    assert a["frame_sha256"] == [hashlib.sha256(f.tobytes()).hexdigest() for f in frames]
    assert cap.compare_captures(a, record(frames)) == dict(exact=True, changed_frame_indices=[])
    assert a["raw_path"] is None


@pytest.mark.parametrize("order,changed", [([0, 2, 1], [1, 2]), ([0, 0, 2], [1])])
def test_reorder_and_duplicate(order, changed):
    frames = [pixels(1), pixels(2), pixels(3)]
    result = cap.compare_captures(record(frames), record([frames[i] for i in order]))
    assert not result["exact"] and result["changed_frame_indices"] == changed


def test_missing_and_excess_frames():
    with cap.RGB8Capture(2, 1, 2) as c:
        c.observe(pixels(1))
    with pytest.raises(RuntimeError, match="incomplete"):
        c.report()
    with cap.RGB8Capture(2, 1, 1) as c:
        c.observe(pixels(1))
        with pytest.raises(RuntimeError, match="too many"):
            c.observe(pixels(2))
    with pytest.raises(RuntimeError, match="geometry/count"):
        cap.compare_captures(record([pixels(1)]), record([pixels(1), pixels(2)]))


@pytest.mark.parametrize("frame", [np.zeros((2, 2, 3), np.uint8), np.zeros((1, 2, 3), np.float32)])
def test_reject_invalid_frame(frame):
    with cap.RGB8Capture(2, 1, 1) as c:
        with pytest.raises(RuntimeError, match="geometry or dtype"):
            c.observe(frame)


def test_proxy_forwards_and_restores():
    calls = []
    sentinel = object()

    def original(array, *args, **kwargs):
        calls.append((array, args, kwargs))
        return sentinel

    av = SimpleNamespace(VideoFrame=SimpleNamespace(from_ndarray=original), marker=sentinel)
    vio = SimpleNamespace(av=av)
    c = cap.RGB8Capture(2, 1, 1)
    frame = pixels(4)
    with cap.observe_writer(vio, c):
        assert vio.av.marker is sentinel
        assert vio.av.VideoFrame.from_ndarray(frame, format="rgb24") is sentinel
    assert vio.av is av
    assert calls[0][0] is frame and calls[0][1:] == ((), {"format": "rgb24"})
    assert c.report()["frames"] == 1


def test_proxy_restored_on_failure(tmp_path):
    av = SimpleNamespace()
    vio = SimpleNamespace(av=av)
    c = cap.RGB8Capture(2, 1, 1, tmp_path / "local.rgb8")
    with pytest.raises(ValueError, match="intentional"):
        with cap.observe_writer(vio, c):
            raise ValueError("intentional")
    assert vio.av is av and not c.active and c.handle is None


def test_raw_metrics_known_errors(tmp_path):
    a = np.array([[[0, 255, 100], [5, 5, 5]]], dtype=np.uint8)
    b = np.array([[[255, 0, 90], [5, 5, 5]]], dtype=np.uint8)
    left = record([a], tmp_path / "a.rgb8")
    right = record([b], tmp_path / "b.rgb8")
    m = cap.compare_captures(left, right)["metrics"]
    assert m["max_channel_error"] == 255
    assert m["mean_absolute_channel_error"] == pytest.approx(520 / 6)
    assert m["mse"] == pytest.approx((2 * 255**2 + 10**2) / 6)
    assert m["changed_channels"] == 3 and m["changed_pixels"] == 1
    assert m["changed_channel_percent"] == m["changed_pixel_percent"] == 50
    assert m["psnr_db"] == pytest.approx(10 * math.log10(255**2 / m["mse"]))
    equal = cap.compare_captures(left, left)["metrics"]
    assert equal["exact"] and equal["psnr_db"] is None and equal["mse"] == 0


@pytest.mark.parametrize("mutation,message", [
    ("truncate", "truncated"), ("append", "trailing"), ("replace", "raw frame hash mismatch"),
])
def test_raw_integrity(tmp_path, mutation, message):
    a = record([pixels(1)], tmp_path / "a.rgb8")
    b = record([pixels(1)], tmp_path / "b.rgb8")
    path = Path(b["raw_path"])
    data = path.read_bytes()
    path.write_bytes(data[:-1] if mutation == "truncate" else
                     data + b"x" if mutation == "append" else b"x" + data[1:])
    with pytest.raises(RuntimeError, match=message):
        cap.compare_captures(a, b)


def test_raw_exclusive_creation(tmp_path):
    path = tmp_path / "existing.rgb8"
    path.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        with cap.RGB8Capture(2, 1, 1, path):
            pass
    assert path.read_bytes() == b"keep"


def test_inconsistent_hash_report():
    a = record([pixels(1)])
    b = dict(a, stream_sha256="f" * 64)
    with pytest.raises(RuntimeError, match="inconsistent"):
        cap.compare_captures(a, b)

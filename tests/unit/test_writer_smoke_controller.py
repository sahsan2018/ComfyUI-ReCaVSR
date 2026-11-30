"""Torch-free tests of the standalone runner's plan and result policy."""
import importlib.util
from pathlib import Path
import json
import subprocess
import sys

import pytest


RUNNER = Path(__file__).resolve().parents[1] / "runtime" / "writer_smoke.py"
spec = importlib.util.spec_from_file_location("writer_smoke", RUNNER)
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)


def test_plan_full_matrix():
    cases = smoke.plan("all", "both", "both")
    assert len(cases) == 26
    assert len([c for c in cases if c["device"] == "cpu"]) == 8
    assert len([c for c in cases if c["kind"] == "recovery"]) == 2
    bench = [c for c in cases if c["kind"] == "benchmark"]
    assert [c["frames"] for c in bench] == [300, 300, 1200, 1200]
    assert [c["variant"] for c in bench] == ["baseline", "candidate", "candidate", "baseline"]
    assert {c["allocator"] for c in bench} == {"cudaMallocAsync"}
    assert len({(c["name"], c["variant"], c["allocator"]) for c in cases}) == len(cases)


def test_lane_and_workload_selection():
    cases = smoke.plan("benchmark", "native", "sustained")
    assert len(cases) == 2
    assert all(c["allocator"] == "native" and c["frames"] == 1200 for c in cases)


def test_child_environment_isolation():
    old = {"PYTORCH_ALLOC_CONF": "old", "PYTORCH_CUDA_ALLOC_CONF": "old",
           "PYTORCH_NO_CUDA_MEMORY_CACHING": "1", "CUDA_LAUNCH_BLOCKING": "1", "PATH": "keep"}
    new = smoke.child_env("cudaMallocAsync", old)
    assert new == {"PYTORCH_ALLOC_CONF": "backend:cudaMallocAsync",
                   "PYTORCH_CUDA_ALLOC_CONF": "backend:cudaMallocAsync", "PATH": "keep"}
    assert old["CUDA_LAUNCH_BLOCKING"] == "1"


def fixture(rgb="rgb", audio=None, pre="pre"):
    return {"run": {"preencode_sha256": [pre], "output": {"video": {
        "frames": 1, "rgb_sha256": [rgb], "codec": "h264"}, "audio": audio, "file_sha256": "file"}}}


def test_comparison_policy():
    assert smoke.compare_pair(fixture(), fixture(), "correctness")["status"] == "passed"
    assert smoke.compare_pair(fixture(), fixture(rgb="different"), "correctness")["status"] == "review"
    assert smoke.compare_pair(fixture(), fixture(audio={"samples": 1}), "correctness")["status"] == "review"
    with pytest.raises(AssertionError, match="pre-encode"):
        smoke.compare_pair(fixture(), fixture(pre="different"), "correctness")


def test_benchmark_median_review_threshold():
    b = {"runs": [{"fps": value} for value in (98, 100, 102)]}
    c = {"runs": [{"fps": value} for value in (99, 94, 93)]}
    result = smoke.compare_pair(b, c, "benchmark")
    assert result["baseline_median_fps"] == 100
    assert result["candidate_median_fps"] == 94
    assert result["throughput_drop_percent"] == 6
    assert result["status"] == "review"


def test_numpy_reference_and_partial_batch():
    import numpy as np
    base = smoke.base_pattern(np, 16, 12)
    frames = smoke.batch_pattern(np, base, 60, 1)
    assert frames.shape == (1, 12, 16, 3)
    assert frames.dtype == np.uint8
    assert frames[0, 0, 0].tolist() == [164, 223, 26]
    assert smoke.digest_array(frames[0]) != smoke.digest_array(
        smoke.batch_pattern(np, base, 59, 1)[0])



def test_dry_run_works_without_git_or_native_dependencies(tmp_path):
    completed = subprocess.run(
        [sys.executable, "-I", "-B", str(RUNNER), "--dry-run", "--group", "recovery",
         "--allocator", "native"], cwd=tmp_path, capture_output=True, text=True, timeout=15)
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout) == smoke.plan("recovery", "native", "both")


def test_inspect_real_pyav_mp4_and_capture_boundary(tmp_path):
    # Real PyAV 16 on CPU CI verifies timestamp/format/audio assertions.
    # This is a tiny harness fixture, not a substitute for native Writer tests.
    import av
    import numpy as np
    path = tmp_path / "probe.mp4"
    spec = {"width": 32, "height": 24, "encoder": "h264", "channels": 1}
    base = smoke.base_pattern(np, 32, 24)
    pixels = smoke.batch_pattern(np, base, 0, 5)
    received = []
    proxy = smoke.CaptureAV(av, received)
    samples, rate = smoke.audio_fixture(np, 5, 1)
    with proxy.open(str(path), "w") as container:
        video = container.add_stream("libx264", rate=smoke.FPS,
                                     options={"crf": "14", "preset": "medium"})
        video.width, video.height, video.pix_fmt = 32, 24, "yuv420p"
        audio = container.add_stream("aac", rate=rate, layout="mono")
        for array in pixels:
            container.mux(video.encode(proxy.VideoFrame.from_ndarray(array, format="rgb24")))
        container.mux(video.encode())
        frame = proxy.AudioFrame.from_ndarray(samples, format="fltp", layout="mono")
        frame.sample_rate = rate
        container.mux(audio.encode(frame))
        container.mux(audio.encode())
    assert received == [smoke.digest_array(array) for array in pixels]
    result = smoke.inspect_output(av, path, spec, 5, pixels=True)
    assert result["video"]["frames"] == 5
    assert result["video"]["last_pts"] == "1/15"
    assert len(result["video"]["rgb_sha256"]) == 5
    assert result["audio"]["submitted_samples"] == 4000
    assert result["audio"]["samples"] > 0
    assert result["audio"]["layout"] == "mono"
    with pytest.raises(AssertionError, match="decoded 5 frames"):
        smoke.inspect_output(av, path, spec, 6, pixels=False)


def test_structural_mismatch_fails():
    candidate = fixture()
    candidate["run"]["output"]["video"]["frames"] = 2
    with pytest.raises(AssertionError, match="metadata/PTS"):
        smoke.compare_pair(fixture(), candidate, "correctness")

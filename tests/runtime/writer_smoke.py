"""Standalone Stage 1B.2 Writer validation; run with the existing EZi Python.

The controller uses only the standard library. Native imports occur exclusively
in deadline-bounded children with explicit source snapshots and allocator env.
No ComfyUI startup, model weights, dependency installation or production edits.
"""
import argparse
from contextlib import nullcontext
from fractions import Fraction
import hashlib
import importlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
import zipfile


BASELINE = "a9c5b9bfe3c1e46f4158b8d0ac210ac4a888b97f"
ACCEPTED = "3d9b6e0bb146f7615386fdc57126193169619433"
ALLOCATORS = ("native", "cudaMallocAsync")
ENCODERS = {"h264": "h264", "hevc nvenc": "hevc", "h264 nvenc": "h264"}
FPS = Fraction(60)
SMALL = (320, 240, 61)
WORKLOADS = {"production": (2560, 1920, 300), "sustained": (2560, 1920, 1200)}
ROOT = Path(__file__).resolve().parents[2]
RUNNER = Path(__file__).resolve()


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def write_json(path, value):
    # Keep the last complete report if a process is interrupted during writing.
    path = Path(path)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(pending, path)


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def snapshot(revision, directory):
    directory.mkdir()
    archive = directory.parent / (directory.name + ".zip")
    subprocess.run(["git", "-C", str(ROOT), "archive", "--format=zip",
                    "--output=" + str(archive), revision, "recavsr"], check=True)
    with zipfile.ZipFile(archive) as source:
        for member in source.infolist():
            parts = Path(member.filename).parts
            require(parts and parts[0] == "recavsr" and ".." not in parts
                    and not Path(member.filename).is_absolute()
                    and (member.external_attr >> 16) & 0o170000 != 0o120000,
                    "unexpected member in trusted Git snapshot: " + member.filename)
        source.extractall(directory)
    archive.unlink()
    return {p.relative_to(directory).as_posix(): sha_file(p)
            for p in sorted((directory / "recavsr").rglob("*.py"))}


def child_env(allocator, environ=None):
    env = dict(os.environ if environ is None else environ)
    # Both names are set identically for compatibility with Torch releases.
    # Remove switches that would disable the allocator or force synchronous
    # launches. These changes apply only to the child, never the user's shell.
    for key in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF",
                "PYTORCH_NO_CUDA_MEMORY_CACHING", "CUDA_LAUNCH_BLOCKING"):
        env.pop(key, None)
    env["PYTORCH_ALLOC_CONF"] = env["PYTORCH_CUDA_ALLOC_CONF"] = "backend:" + allocator
    return env


def plan(group, allocator, workload):
    lanes = ALLOCATORS if allocator == "both" else (allocator,)
    groups = ("cpu", "cuda", "recovery", "benchmark") if group == "all" else (group,)
    cases = []

    def add(name, variant, lane, device, encoder, geometry, channels=0, kind="correctness"):
        width, height, frames = geometry
        cases.append(dict(name=name, variant=variant, allocator=lane, device=device,
                          encoder=encoder, width=width, height=height, frames=frames,
                          channels=channels, kind=kind))

    for selected in groups:
        if selected == "cpu":
            for channels in (0, 1, 2, 3):
                for variant in ("baseline", "candidate"):
                    add(f"cpu-audio{channels}", variant, "native", "cpu", "h264", SMALL, channels)
        elif selected == "cuda":
            for lane in lanes:
                for encoder in ENCODERS:
                    for variant in ("baseline", "candidate"):
                        add("cuda-" + encoder.replace(" ", "-"), variant, lane, "cuda", encoder, SMALL)
        elif selected == "recovery":
            for lane in lanes:
                add("recover", "candidate", lane, "cuda", "h264", SMALL, kind="recovery")
        elif selected == "benchmark":
            # Both is the default for correctness. Benchmark the production
            # allocator by default; explicit native selects that lane instead.
            lane = "cudaMallocAsync" if allocator == "both" else allocator
            sizes = WORKLOADS if workload == "both" else {workload: WORKLOADS[workload]}
            for index, (name, geometry) in enumerate(sizes.items()):
                # Reverse variant order on the second size to reduce, not
                # eliminate, systematic warm-device/order bias.
                order = ("baseline", "candidate") if index % 2 == 0 else ("candidate", "baseline")
                for variant in order:
                    add(name, variant, lane, "cuda", "hevc nvenc", geometry, kind="benchmark")
    return cases


def load_native(spec):
    root = Path(spec["source"]).resolve()
    for relative, expected in spec["source_hashes"].items():
        require(sha_file(root / relative) == expected, "source snapshot hash mismatch: " + relative)
    require("recavsr" not in sys.modules, "unexpected preloaded recavsr")
    sys.path.insert(0, str(root))
    vio = importlib.import_module("recavsr.video_io")
    import av
    import numpy as np
    import torch

    for name, module in tuple(sys.modules.items()):
        if name == "recavsr" or name.startswith("recavsr."):
            filename = Path(module.__file__).resolve()
            require(filename.is_relative_to(root / "recavsr"), f"wrong import: {name}: {filename}")
            relative = filename.relative_to(root).as_posix()
            require(relative in spec["source_hashes"], "unverified import: " + relative)
    require(Path(vio.__file__).resolve() == root / "recavsr/video_io.py", "incorrect Writer module")
    expected_options = {
        "hevc nvenc": ("hevc_nvenc", {"preset": "p5", "tune": "hq", "rc": "vbr", "cq": "19", "b": "0"}),
        "h264 nvenc": ("h264_nvenc", {"preset": "p5", "tune": "hq", "rc": "vbr", "cq": "17", "b": "0"}),
        "h264": ("libx264", {"crf": "14", "preset": "medium"}),
    }
    require(list(vio.ENCODERS.items()) == list(expected_options.items()), "encoder settings differ")
    device = torch.device("cpu")
    info = dict(python=sys.version, executable=sys.executable, torch=str(torch.__version__),
                torch_cuda_build=torch.version.cuda, av=av.__version__, numpy=np.__version__,
                av_libraries=av.library_versions, writer_module=str(Path(vio.__file__).resolve()),
                writer_sha256=sha_file(vio.__file__), requested_allocator=spec["allocator"])
    if spec["device"] == "cuda":
        require(torch.cuda.is_available(), "CUDA not available in embedded interpreter")
        torch.cuda.set_device(spec["device_index"])
        device = torch.device("cuda", spec["device_index"])
        actual = torch.cuda.memory.get_allocator_backend()
        require(actual == spec["allocator"], f"allocator mismatch: {actual} != {spec['allocator']}")
        props = torch.cuda.get_device_properties(device)
        info.update(actual_allocator=actual, device=str(device), gpu=props.name,
                    compute_capability=[props.major, props.minor], total_vram_bytes=props.total_memory,
                    visible_cuda_devices=torch.cuda.device_count())
    else:
        info.update(actual_allocator=None, device="cpu")
    return vio, av, np, torch, device, info


def base_pattern(lib, width, height, *, device=None):
    # Shared arithmetic, independently evaluated on NumPy CPU and Torch device.
    # Moderate spatial detail and per-frame phase changes; no full-video tensor.
    if device is None:
        arange = lambda size: lib.arange(size, dtype=lib.int32)
    else:
        arange = lambda size: lib.arange(size, dtype=lib.int32, device=device)
    x = arange(width)[None, :, None]
    y = arange(height)[:, None, None]
    channel = arange(3)[None, None, :]
    return (3 * (x // 8) + 5 * (y // 8) + (x * y) % 31 + 59 * channel) % 256


def batch_pattern(lib, base, start, count, *, device=None):
    if device is None:
        phase = lib.arange(start, start + count, dtype=lib.int32)[:, None, None, None]
        return ((base[None, ...] + 7 * phase) % 256).astype(lib.uint8)
    phase = lib.arange(start, start + count, dtype=lib.int32, device=device)[:, None, None, None]
    return ((base[None, ...] + 7 * phase) % 256).to(lib.uint8)


def digest_array(array):
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


class CaptureAV:
    """Module-local proxy at the actual production VideoFrame creation call.

    Forward all other operations, including native mux/codec/audio methods,
    untouched. Only correctness runs pay this full-frame hash cost.
    """
    def __init__(self, av, hashes):
        self._av = av

        class VideoFrame:
            @staticmethod
            def from_ndarray(array, *args, **kwargs):
                require(kwargs.get("format") == "rgb24", "unexpected encoder input format")
                hashes.append(digest_array(array))
                return av.VideoFrame.from_ndarray(array, *args, **kwargs)

        self.VideoFrame = VideoFrame

    def __getattr__(self, name):
        return getattr(self._av, name)


def audio_fixture(np, frames, channels):
    if not channels:
        return None
    rate = 48000
    samples = int(Fraction(frames, FPS) * rate)
    t = np.arange(samples, dtype=np.float64) / rate
    return np.stack([0.15 * np.sin(2 * np.pi * (220 + i * 110) * t)
                     for i in range(channels)]).astype(np.float32), rate


def inspect_output(av, path, spec, frame_count, *, pixels):
    rgb_hashes = []
    pts = []
    with av.open(str(path)) as container:
        require(len(container.streams.video) == 1, "expected one video stream")
        require(len(container.streams.audio) == int(bool(spec["channels"])), "unexpected audio streams")
        stream = container.streams.video[0]
        metadata = dict(codec=stream.codec_context.name, width=stream.width, height=stream.height,
                        pix_fmt=None, average_rate=str(stream.average_rate))
        require(metadata["codec"] == ENCODERS[spec["encoder"]], "wrong output codec (fallback?)")
        require((stream.width, stream.height) == (spec["width"], spec["height"]), "wrong output geometry")
        require(stream.average_rate == FPS, "wrong average video rate")
        for i, frame in enumerate(container.decode(stream)):
            require((frame.width, frame.height) == (spec["width"], spec["height"]), "decoded geometry changed")
            require(frame.format.name == "yuv420p", "wrong decoded pixel format")
            metadata["pix_fmt"] = frame.format.name
            require(frame.pts is not None and frame.time_base is not None, "missing video timestamp")
            stamp = frame.pts * frame.time_base
            require(stamp == Fraction(i, FPS), f"unexpected video PTS at frame {i}: {stamp}")
            pts.append(str(stamp))
            if pixels:
                rgb_hashes.append(digest_array(frame.to_ndarray(format="rgb24")))
        require(len(pts) == frame_count, f"decoded {len(pts)} frames, expected {frame_count}")
    metadata.update(frames=len(pts), pts_sha256=hashlib.sha256("|".join(pts).encode()).hexdigest(),
                    first_pts=pts[0], last_pts=pts[-1], rgb_sha256=rgb_hashes if pixels else None)
    audio = None
    if spec["channels"]:
        with av.open(str(path)) as container:
            stream = container.streams.audio[0]
            layout = "mono" if spec["channels"] == 1 else "stereo"
            require(stream.codec_context.name == "aac" and stream.rate == 48000
                    and stream.layout.name == layout, "wrong AAC stream configuration")
            digest = hashlib.sha256()
            samples, timestamps = 0, []
            for frame in container.decode(stream):
                samples += frame.samples
                timestamps.append([str(frame.pts), str(frame.time_base), frame.samples])
                digest.update(frame.to_ndarray().tobytes())
            require(samples > 0, "audio decoded no samples")
            audio = dict(codec="aac", rate=stream.rate, layout=layout, samples=samples,
                         submitted_samples=int(Fraction(frame_count, FPS) * 48000),
                         pcm_sha256=digest.hexdigest(), timestamps=timestamps)
    return dict(video=metadata, audio=audio, bytes=path.stat().st_size, file_sha256=sha_file(path))


def check_clean(vio, writer, *, finished):
    if hasattr(writer, "state"):
        require(writer.state == ("FINISHED" if finished else "ABORTED"), "wrong terminal state")
        require(writer._ack.is_set() and not writer.thread.is_alive(), "worker not relinquished")
        require(writer.container is None and writer._handle is None, "output still owned")
        require(not writer._ledger and writer._transfer is None, "transfer resources still owned")
        require(not vio._ACTIVE and not vio._QUARANTINED and not vio._UNACKNOWLEDGED,
                "unexpected retained/quarantined resources")
        if finished:
            require(writer.submitted_count == writer.encoded_count, "Writer accounting mismatch")
    else:
        require(not writer.thread.is_alive() and writer.error is None, "baseline worker not clean")


def check_slots(writer, device, spec):
    slots = ([slot.buffer for slot in writer._ledger] if hasattr(writer, "_ledger")
             else writer.slots)
    require(len(slots) == 3, "expected three slots")
    for buffer in slots:
        require(tuple(buffer.shape) == (4, spec["height"], spec["width"], 3)
                and buffer.device.type == "cpu"
                and buffer.is_pinned() == (device.type == "cuda"), "unexpected host slot")


def device_metrics(torch, device):
    if device.type != "cuda":
        return None
    free, total = torch.cuda.mem_get_info(device)
    return dict(allocated_bytes=torch.cuda.memory_allocated(device),
                reserved_bytes=torch.cuda.memory_reserved(device),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                device_free_bytes=free, device_total_bytes=total)


def process_peak_working_set():
    if os.name != "nt":
        return None
    # Process-lifetime peak resident working set, not per-run private bytes.
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                "PagefileUsage", "PeakPagefileUsage")]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        return None
    return int(counters.PeakWorkingSetSize)


def encode(native, spec, path, count, *, verify_pixels):
    vio, av, np, torch, device, _ = native
    cuda = device.type == "cuda"
    producer = torch.cuda.Stream(device=device) if cuda else None
    context = lambda: torch.cuda.stream(producer) if cuda else nullcontext()
    with context():
        base = base_pattern(torch, spec["width"], spec["height"], device=device)
    cpu_base = base_pattern(np, spec["width"], spec["height"]) if verify_pixels else None
    audio = audio_fixture(np, count, spec["channels"])
    expected, received = [], []
    old_av = vio.av
    if verify_pixels:
        vio.av = CaptureAV(av, received)
    writer = None
    put_seconds = generation_seconds = 0.0
    try:
        if cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start_memory = device_metrics(torch, device)
        begin = time.perf_counter()
        writer = vio.Writer(str(path), spec["width"], spec["height"], FPS, spec["encoder"],
                            device, audio=audio)
        init_seconds = time.perf_counter() - begin
        check_slots(writer, device, spec)
        for start in range(0, count, 4):
            n = min(4, count - start)
            if verify_pixels:
                expected.extend(digest_array(f) for f in batch_pattern(np, cpu_base, start, n))
            gen_start = time.perf_counter()
            with context():
                frames = batch_pattern(torch, base, start, n, device=device)
                if verify_pixels and start % 8 == 4:
                    frames = frames.transpose(1, 2).contiguous().transpose(1, 2)
                    require(not frames.is_contiguous(), "noncontiguous fixture unexpectedly contiguous")
                put_start = time.perf_counter()
                generation_seconds += put_start - gen_start
                writer.put(frames)
                put_seconds += time.perf_counter() - put_start
            del frames
        finalize_start = time.perf_counter()
        writer.close()
        elapsed = time.perf_counter() - begin
        finalize_seconds = time.perf_counter() - finalize_start
        end_memory = device_metrics(torch, device)
        check_clean(vio, writer, finished=True)
        if verify_pixels:
            require(len(received) == count and received == expected,
                    "pre-encode RGB8 hashes differ from independent expected frames")
        output = inspect_output(av, path, spec, count, pixels=verify_pixels)
        return dict(frames=count, seconds=elapsed, fps=count / elapsed,
                    init_seconds=init_seconds, generation_enqueue_seconds=generation_seconds,
                    put_seconds=put_seconds, finalize_seconds=finalize_seconds,
                    preencode_sha256=received if verify_pixels else None,
                    start_memory=start_memory, end_memory=end_memory,
                    process_peak_working_set_bytes=process_peak_working_set(), output=output)
    finally:
        try:
            if writer is not None and hasattr(writer, "abort") and writer.state == "OPEN":
                writer.abort()
        finally:
            vio.av = old_av
    # A failed legacy operation is isolated to this child; do not try to
    # salvage its unsafe lifecycle by blindly calling close again.


class TestCancellation(BaseException):
    """Controlled producer callback; not a CUDA driver fault."""


def recovery(native, spec, directory):
    vio, av, np, torch, device, _ = native
    results = []
    for mode in ("copy", "cancel"):
        path = directory / (mode + "-partial.mp4")
        primary = RuntimeError("controlled after-copy failure") if mode == "copy" else TestCancellation("controlled cancellation")
        copied = []
        settled = []

        def cancel():
            if mode == "cancel" and copied:
                raise primary

        writer = vio.Writer(str(path), spec["width"], spec["height"], FPS, spec["encoder"],
                            device, check_cancel=cancel)
        adapter = writer._transfer
        original_copy, original_settle = adapter.copy, adapter.settle

        def copy_then_fail(slot):
            original_copy(slot)
            require(slot.possible and slot.source is not None, "copy ownership not established")
            copied.append(True)
            if mode == "copy":
                raise primary

        def settle():
            settled.append(True)
            return original_settle()

        adapter.copy = copy_then_fail
        adapter.settle = settle
        try:
            producer = torch.cuda.Stream(device=device)
            with torch.cuda.stream(producer):
                base = base_pattern(torch, spec["width"], spec["height"], device=device)
                frames = batch_pattern(torch, base, 0, 4, device=device)
                try:
                    writer.put(frames)
                except BaseException as error:
                    require(error is primary, "recovery lost primary exception")
                else:
                    raise AssertionError("controlled failure did not propagate")
            require(copied == [True] and settled == [True], "real copy/settlement not observed")
            require(not path.exists(), "partial output survived recoverable failure")
            check_clean(vio, writer, finished=False)
        finally:
            if writer.state == "OPEN":
                writer.abort()
        # Prove a new Writer works in the same process and device. No reset,
        # empty_cache, quarantine clearing or backend restart between runs.
        # The caught exception's traceback can itself retain put() locals.
        # Clear test-owned references before the independent healthy run.
        primary.__traceback__ = None
        del frames, base, writer, adapter, original_copy, original_settle
        del primary, cancel, copy_then_fail, settle
        healthy_path = directory / (mode + "-healthy.mp4")
        healthy = encode(native, spec, healthy_path, spec["frames"], verify_pixels=True)
        healthy_path.unlink()
        results.append(dict(mode=mode, copy_submitted=True, settlement_calls=1,
                            partial_removed=True, recovery=healthy))
    return results


def run_case(spec):
    native = load_native(spec)
    directory = Path(spec["media_dir"])
    info = native[-1]
    print(json.dumps(info, default=str), flush=True)
    if spec["kind"] == "recovery":
        return dict(environment=info, recovery=recovery(native, spec, directory))
    if spec["kind"] == "benchmark":
        # One 61-frame same-geometry warm-up, then three measured runs.
        # Hashing/decoding is outside the timed interval; pre-encode hash
        # instrumentation is disabled. No explicit disk fsync.
        warmup_path = directory / "warmup.mp4"
        warmup = encode(native, spec, warmup_path, 61, verify_pixels=False)
        warmup_path.unlink()
        runs = []
        for index in range(3):
            path = directory / f"sample-{index}.mp4"
            run = encode(native, spec, path, spec["frames"], verify_pixels=False)
            path.unlink()
            runs.append(run)
            print(f"sample {index + 1}: {run['fps']:.3f} fps", flush=True)
        return dict(environment=info, warmup=warmup, runs=runs)
    path = directory / "correctness.mp4"
    result = encode(native, spec, path, spec["frames"], verify_pixels=True)
    path.unlink()
    return dict(environment=info, run=result)


def child(spec_path):
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    result = {"case": spec["name"], "variant": spec["variant"], "allocator": spec["allocator"]}
    try:
        result.update(run_case(spec), status="passed")
    except BaseException:
        result.update(status="failed", traceback=traceback.format_exc())
        print(result["traceback"], file=sys.stderr, flush=True)
    write_json(spec["result_path"], result)
    return 0 if result["status"] == "passed" else 1


def compare_pair(baseline, candidate, kind):
    if kind == "benchmark":
        b = [r["fps"] for r in baseline["runs"]]
        c = [r["fps"] for r in candidate["runs"]]
        bm, cm = statistics.median(b), statistics.median(c)
        drop = 100 * (bm - cm) / bm
        return dict(kind=kind, baseline_fps=b, candidate_fps=c,
                    baseline_median_fps=bm, candidate_median_fps=cm,
                    throughput_drop_percent=drop, status="review" if drop > 5 else "passed")
    b, c = baseline["run"], candidate["run"]
    require(b["preencode_sha256"] == c["preencode_sha256"], "baseline/candidate pre-encode hashes differ")
    bv, cv = b["output"]["video"], c["output"]["video"]
    structural = {k: v for k, v in bv.items() if k != "rgb_sha256"}
    require(structural == {k: v for k, v in cv.items() if k != "rgb_sha256"}, "video metadata/PTS differ")
    audio_equal = b["output"]["audio"] == c["output"]["audio"]
    rgb_equal = bv["rgb_sha256"] == cv["rgb_sha256"]
    # No arbitrary lossy-output tolerance. A difference requires investigation
    # against baseline repeatability, not automatic acceptance.
    return dict(kind=kind, preencode_equal=True, decoded_rgb_equal=rgb_equal,
                decoded_audio_equal=audio_equal,
                mp4_bytes_equal=b["output"]["file_sha256"] == c["output"]["file_sha256"],
                status="passed" if rgb_equal and audio_equal else "review")


def execute(args):
    cases = plan(args.group, args.allocator, args.workload)
    if args.dry_run:
        print(json.dumps(cases, indent=2))
        return 0
    head = git("rev-parse", "HEAD")
    require(git("rev-parse", "--verify", BASELINE + "^{commit}") == BASELINE, "missing recovery commit")
    require(git("rev-parse", "--verify", ACCEPTED + "^{commit}") == ACCEPTED, "missing accepted commit")
    # Refuse accidental production changes; the runner itself must be tracked
    # and match HEAD. Other local/untracked files are neither used nor edited.
    subprocess.run(["git", "-C", str(ROOT), "diff", "--quiet", ACCEPTED, head, "--", "recavsr"], check=True)
    git("ls-files", "--error-unmatch", RUNNER.relative_to(ROOT).as_posix())
    subprocess.run(["git", "-C", str(ROOT), "diff", "--quiet", "HEAD", "--",
                    RUNNER.relative_to(ROOT).as_posix()], check=True)
    output = Path(args.output_dir).resolve() if args.output_dir else Path(tempfile.mkdtemp(prefix="recavsr-writer-"))
    if args.output_dir:
        output.mkdir(parents=True, exist_ok=False)
    print("Reports:", output, flush=True)
    report_path = output / "summary.json"
    report = dict(status="running", baseline=BASELINE, candidate=head, accepted_writer=ACCEPTED,
                  runner_sha256=sha_file(RUNNER), timeout_seconds=args.timeout, cases=[], comparisons=[])
    write_json(report_path, report)
    paired = {}
    try:
        with tempfile.TemporaryDirectory(prefix="scratch-", dir=output) as scratch_path:
            scratch = Path(scratch_path)
            sources = {}
            for variant, revision in (("baseline", BASELINE), ("candidate", head)):
                path = scratch / variant
                sources[variant] = (path, snapshot(revision, path))
            for index, case in enumerate(cases):
                label = f"{index + 1:02d}-{case['name']}-{case['variant']}-{case['allocator']}"
                print("Running", label, flush=True)
                case_dir = scratch / label
                case_dir.mkdir()
                source, hashes = sources[case["variant"]]
                spec_path = output / (label + ".spec.json")
                result_path = output / (label + ".json")
                spec = dict(case, source=str(source), source_hashes=hashes, media_dir=str(case_dir),
                            device_index=args.device_index, result_path=str(result_path))
                write_json(spec_path, spec)
                command = [sys.executable, "-I", "-B", str(RUNNER), "--child", str(spec_path)]
                try:
                    run = subprocess.run(command, env=child_env(case["allocator"]), cwd=scratch,
                                         capture_output=True, encoding="utf-8", errors="replace",
                                         timeout=args.timeout)
                    stdout, stderr, code = run.stdout, run.stderr, run.returncode
                except subprocess.TimeoutExpired as error:
                    def as_text(value):
                        return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else value or ""
                    stdout, stderr, code = as_text(error.stdout), as_text(error.stderr), None
                (output / (label + ".stdout.txt")).write_text(stdout, encoding="utf-8")
                (output / (label + ".stderr.txt")).write_text(stderr, encoding="utf-8")
                entry = dict(case, label=label, exit_code=code)
                if result_path.exists():
                    entry["result"] = json.loads(result_path.read_text(encoding="utf-8"))
                report["cases"].append(entry)
                write_json(report_path, report)
                require(code == 0 and entry.get("result", {}).get("status") == "passed",
                        f"{label} failed or timed out; inspect its reports. Stopping matrix.")
                if case["kind"] != "recovery":
                    key = (case["name"], case["allocator"])
                    pair = paired.setdefault(key, {})
                    pair[case["variant"]] = entry["result"]
                    if len(pair) == 2:
                        comparison = compare_pair(pair["baseline"], pair["candidate"], case["kind"])
                        report["comparisons"].append(dict(case=case["name"], allocator=case["allocator"], **comparison))
                        write_json(report_path, report)
                        print("Comparison:", json.dumps(comparison), flush=True)
            report["status"] = "review" if any(c["status"] == "review" for c in report["comparisons"]) else "passed"
    except BaseException:
        report.update(status="failed", traceback=traceback.format_exc())
        print(report["traceback"], file=sys.stderr)
    finally:
        write_json(report_path, report)
    print("Result:", report["status"], "|", report_path, flush=True)
    return {"passed": 0, "failed": 1, "review": 2}[report["status"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=("cpu", "cuda", "recovery", "benchmark", "all"), default="all")
    parser.add_argument("--allocator", choices=("both", *ALLOCATORS), default="both")
    parser.add_argument("--workload", choices=("both", *WORKLOADS), default="both")
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--output-dir", help="new report directory on desired output drive; must not exist")
    parser.add_argument("--timeout", type=int, default=120, help="child deadline seconds (default 120)")
    parser.add_argument("--dry-run", action="store_true", help="print case matrix without Git or native imports")
    parser.add_argument("--child", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        return child(args.child)
    if args.timeout <= 0 or args.device_index < 0:
        parser.error("positive timeout and nonnegative device index required")
    return execute(args)


if __name__ == "__main__":
    sys.exit(main())

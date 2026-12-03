"""Stage 1D.1 native inference preflight and synthetic smoke (local only).

The controller imports only the standard library. A fresh embedded Python
process per pinned revision initializes actual ComfyUI, not a mock runtime.
Do not publish local manifests, reports, logs, model hashes or private media.
"""
import argparse
from contextlib import nullcontext
import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import zipfile
from fractions import Fraction

ROOT = Path(__file__).resolve().parents[2]
RUNNER = Path(__file__).resolve()
CAPTURE_PATH = RUNNER.with_name("inference_capture.py")
MATRIX_PATH = RUNNER.with_name("inference_matrix.py")
BENCHMARK_PATH = RUNNER.with_name("inference_benchmark.py")
TELEMETRY_PATH = RUNNER.with_name("benchmark_telemetry.py")
PARITY_FRAMES = (1, 30)
PARITY_REPEATS = 2
REVISIONS = {
    "baseline": "a9c5b9bfe3c1e46f4158b8d0ac210ac4a888b97f",
    "candidate": "5648b5aee301124b112f21a6f34ea44ce57cd84e",
}
MODEL_FILES = (
    "recavsr/transformer_int8_convrot.safetensors",
    "recavsr/flashdecoder.safetensors",
    "recavsr/prompt.safetensors",
)
PACKAGE = "_recavsr_validation_snapshot"
ARCHIVE_PATHS = ("__init__.py", "nodes.py", "recavsr", "pyproject.toml", "LICENSE")
WIDTH, HEIGHT, FPS, SCALE = 320, 240, 30, 4
SHA256 = re.compile(r"[0-9a-f]{64}")
SHA1 = re.compile(r"[0-9a-f]{40}")
GPU_UUID = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for data in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(pending, path)


def git(root, *args):
    return subprocess.check_output(
        ["git", "-C", str(root), *args], text=True, stderr=subprocess.PIPE
    ).strip()


def absolute_path(value, name):
    require(isinstance(value, str) and Path(value).is_absolute(), name + " must be an absolute path")
    return Path(value).resolve()


def load_manifest(path):
    """Validate local-only configuration without importing native packages."""
    raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    keys = {"comfyui", "python", "models", "scratch", "comfyui_revision",
            "gpu_uuid", "model_hashes", "timeout_seconds"}
    require(isinstance(raw, dict) and set(raw) == keys, "unexpected or missing manifest keys")
    for name in ("comfyui", "python", "models", "scratch"):
        raw[name] = str(absolute_path(raw[name], name))
    for name in ("comfyui", "models"):
        require(Path(raw[name]).is_dir(), name + " directory missing")
    require(Path(raw["python"]).is_file(), "embedded interpreter missing")
    require((Path(raw["comfyui"]) / "main.py").is_file(), "ComfyUI main.py missing")
    require(isinstance(raw["comfyui_revision"], str) and SHA1.fullmatch(raw["comfyui_revision"]),
            "expected exact ComfyUI commit")
    require(isinstance(raw["gpu_uuid"], str) and GPU_UUID.fullmatch(raw["gpu_uuid"]),
            "expected GPU UUID from nvidia-smi -L")
    require(type(raw["timeout_seconds"]) in (int, float)
            and math.isfinite(raw["timeout_seconds"]) and raw["timeout_seconds"] > 0,
            "timeout_seconds must be positive and finite")
    hashes = raw["model_hashes"]
    require(isinstance(hashes, dict) and set(hashes) == set(MODEL_FILES),
            "expected hashes for exactly the three smoke model files")
    for name, digest in hashes.items():
        require(isinstance(digest, str) and SHA256.fullmatch(digest), "invalid model SHA-256: " + name)
        require((Path(raw["models"]) / name).is_file(), "missing model: " + name)
    scratch = Path(raw["scratch"])
    for protected in (ROOT, Path(raw["comfyui"]), Path(raw["models"]), Path(raw["python"]).parent):
        require(not scratch.is_relative_to(protected) and not protected.is_relative_to(scratch),
                "scratch must be separate from checkout, installation and model directories")
    return raw


def verify_revision(root, revision):
    require(git(root, "rev-parse", "--verify", revision + "^{commit}") == revision,
            "incorrect pinned revision: " + revision)


def snapshot(revision, directory, *, root=ROOT):
    """Archive only the tracked package; never copy the active installation."""
    verify_revision(root, revision)
    directory = Path(directory)
    directory.mkdir()
    archive = directory.parent / (directory.name + ".zip")
    subprocess.run(["git", "-C", str(root), "archive", "--format=zip",
                    "--output=" + str(archive), revision, *ARCHIVE_PATHS], check=True)
    with zipfile.ZipFile(archive) as source:
        for member in source.infolist():
            parts = PurePosixPath(member.filename).parts
            require(parts and parts[0] in ARCHIVE_PATHS and ".." not in parts
                    and not PurePosixPath(member.filename).is_absolute()
                    and "\\" not in member.filename and ":" not in member.filename
                    and (member.external_attr >> 16) & 0o170000 != 0o120000,
                    "unexpected archive member: " + member.filename)
            require((directory / member.filename).resolve().is_relative_to(directory.resolve()),
                    "archive member escapes snapshot")
        source.extractall(directory)
    archive.unlink()
    return source_hashes(directory)


def source_hashes(directory):
    directory = Path(directory)
    return {p.relative_to(directory).as_posix(): sha_file(p)
            for p in sorted(directory.rglob("*")) if p.is_file()}


def verify_snapshot(directory, hashes):
    require(source_hashes(directory) == hashes, "snapshot content mismatch")


def verify_imports(directory, hashes, modules=None):
    """Check all loaded snapshot modules, including late imports after inference."""
    root = Path(directory).resolve()
    modules = sys.modules if modules is None else modules
    for name, module in tuple(modules.items()):
        if name == PACKAGE or name.startswith(PACKAGE + "."):
            path = Path(module.__file__).resolve()
            require(path.is_relative_to(root), "snapshot import escaped: " + name)
            relative = path.relative_to(root).as_posix()
            require(relative in hashes and sha_file(path) == hashes[relative],
                    "unverified snapshot import: " + name)
    require(PACKAGE + ".nodes" in modules, "snapshot nodes were not imported")


def child_env(config, directory, environ=None):
    env = dict(os.environ if environ is None else environ)
    for key in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF",
                "PYTORCH_NO_CUDA_MEMORY_CACHING", "CUDA_LAUNCH_BLOCKING",
                "PYTHONPATH", "PYTHONHOME"):
        env.pop(key, None)
    env["CUDA_VISIBLE_DEVICES"] = config["gpu_uuid"]
    env["HIP_VISIBLE_DEVICES"] = "0"
    env["HF_HUB_DISABLE_TELEMETRY"] = env["DO_NOT_TRACK"] = "1"
    env["HF_HUB_OFFLINE"] = env["TRANSFORMERS_OFFLINE"] = "1"
    for key, suffix in {
        "TEMP": "os-temp", "TMP": "os-temp", "TMPDIR": "os-temp",
        "XDG_CACHE_HOME": "cache", "HF_HOME": "hf-cache",
        "TORCH_HOME": "torch-cache", "CUDA_CACHE_PATH": "cuda-cache",
        "TRITON_CACHE_DIR": "triton-cache", "TORCHINDUCTOR_CACHE_DIR": "inductor-cache",
    }.items():
        env[key] = str(Path(directory) / suffix)
    return env


def build_child_command(config, spec_path):
    return [config["python"], "-I", "-B", str(RUNNER), "_child", str(spec_path)]


def run_child(command, *, env, cwd, timeout, log_path, report_path):
    """Always retain local logs. A timeout is failure, not cleanup evidence."""
    with Path(log_path).open("wb") as log:
        try:
            completed = subprocess.run(command, env=env, cwd=cwd, stdout=log,
                                       stderr=subprocess.STDOUT, timeout=timeout)
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "timeout_seconds": timeout}
        except OSError as exc:
            return {"status": "launch_failed", "error": str(exc)}
    try:
        report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        report = {}
    if completed.returncode or report.get("status") != "passed":
        return {"status": "failed", "returncode": completed.returncode, "child": report}
    return report


def initialize_runtime(config, directory):
    """Mirror required launcher-only pre-Torch setup; import main for AIMDO."""
    comfy_root = Path(config["comfyui"])
    base = Path(directory) / "base"
    for name in ("input", "output", "user", "temp", "custom_nodes", "previews"):
        (base / name).mkdir(parents=True)
    require("torch" not in sys.modules, "Torch imported before allocator setup")
    sys.path.insert(0, str(comfy_root))
    sys.argv = [str(comfy_root / "main.py"), "--base-directory", str(base),
                "--models-directory", config["models"], "--disable-all-custom-nodes",
                "--offline", "--disable-assets", "--disable-auto-launch",
                "--cache-none", "--use-ck-attention", "--cuda-device", "0", "--cuda-malloc"]
    import comfy.options
    comfy.options.enable_args_parsing()
    import cuda_malloc  # installed launcher module sets allocator before Torch
    require("torch" not in sys.modules, "allocator bootstrap imported Torch early")
    main = importlib.import_module("main")
    import torch
    import av
    import numpy as np
    import folder_paths
    import comfy.memory_management as memory
    import comfy.model_management as management
    import comfy.model_patcher as patcher
    from comfy.ldm.modules import attention

    require(Path(main.__file__).resolve() == comfy_root / "main.py", "wrong ComfyUI main")
    require(Path(cuda_malloc.__file__).resolve() == comfy_root / "cuda_malloc.py", "wrong allocator module")
    require(Path(folder_paths.__file__).resolve() == comfy_root / "folder_paths.py", "wrong folder_paths")
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "expected one visible CUDA device")
    device = management.get_torch_device()
    require(device.type == "cuda" and device.index == 0, "wrong ComfyUI device")
    properties = torch.cuda.get_device_properties(device)
    uuid = str(properties.uuid).lower().removeprefix("gpu-")
    require(uuid == config["gpu_uuid"].lower().removeprefix("gpu-"), "wrong physical GPU")
    allocator = torch.cuda.memory.get_allocator_backend()
    require(allocator == "cudaMallocAsync", "wrong CUDA allocator: " + allocator)
    require(memory.aimdo_enabled and patcher.CoreModelPatcher is patcher.ModelPatcherDynamic,
            "DynamicVRAM not initialized")
    require(attention.optimized_attention is attention.attention_comfy_kitchen_int8,
            "CK attention not active")
    require(Path(folder_paths.models_dir).resolve() == Path(config["models"]), "wrong model root")
    require(Path(folder_paths.get_temp_directory()).resolve() == base / "temp", "wrong temp directory")
    require(Path(folder_paths.get_output_directory()).resolve() == base / "output", "wrong output directory")
    require(Path(folder_paths.get_user_directory()).resolve() == base / "user", "wrong user directory")
    require([Path(p).resolve() for p in folder_paths.get_folder_paths("custom_nodes")] == [base / "custom_nodes"],
            "unexpected custom node search path")
    info = dict(python=sys.version, executable=sys.executable, torch=str(torch.__version__),
                torch_cuda_build=torch.version.cuda, pyav=av.__version__, numpy=np.__version__,
                comfyui_revision=config["comfyui_revision"], comfyui_main=str(main.__file__),
                gpu=properties.name, gpu_uuid=str(properties.uuid), device=str(device),
                allocator=allocator, aimdo_enabled=bool(memory.aimdo_enabled),
                patcher=patcher.CoreModelPatcher.__name__, attention=attention.optimized_attention.__name__)
    return torch, av, np, folder_paths, info


def load_snapshot_package(directory, hashes):
    root = Path(directory).resolve()
    verify_snapshot(root, hashes)
    require(not any(n == PACKAGE or n.startswith(PACKAGE + ".") for n in sys.modules),
            "snapshot package already imported")
    spec = importlib.util.spec_from_file_location(
        PACKAGE, root / "__init__.py", submodule_search_locations=[str(root)])
    package = importlib.util.module_from_spec(spec)
    sys.modules[PACKAGE] = package
    spec.loader.exec_module(package)
    nodes = importlib.import_module(PACKAGE + ".nodes")
    verify_imports(root, hashes)
    return nodes


def verify_models(config, folder_paths):
    resolved = Path(folder_paths.get_full_path_or_raise(
        "recavsr", Path(MODEL_FILES[0]).name)).resolve()
    for relative in MODEL_FILES:
        expected = (Path(config["models"]) / relative).resolve()
        actual = (resolved.parent / Path(relative).name).resolve()
        require(actual == expected, "model resolved outside pinned location: " + relative)
        require(sha_file(actual) == config["model_hashes"][relative], "model hash mismatch: " + relative)
    return str(resolved)


def fixture_pixels(np, index):
    y, x = np.indices((HEIGHT, WIDTH))
    return np.stack(((x + y + 7 * index) % 256, (2 * x + y + 13 * index) % 256,
                     (x + 3 * y + 19 * index) % 256), axis=-1).astype(np.uint8)


def make_fixture(av, np, path, frames=1):
    """Generate and independently decode ordered lossless synthetic RGB8."""
    require(type(frames) is int and 1 <= frames <= 256, "invalid synthetic frame count")
    with av.open(str(path), "w", format="matroska") as container:
        stream = container.add_stream("ffv1", rate=FPS)
        stream.width, stream.height, stream.pix_fmt = WIDTH, HEIGHT, "bgr0"
        for index in range(frames):
            frame = av.VideoFrame.from_ndarray(fixture_pixels(np, index), format="rgb24")
            frame.pts, frame.time_base = index, Fraction(1, FPS)
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    hashes, pts = [], []
    with av.open(str(path)) as container:
        require(len(container.streams.video) == 1 and not container.streams.audio, "wrong fixture streams")
        stream = container.streams.video[0]
        require(stream.average_rate == FPS, "wrong fixture FPS")
        for index, frame in enumerate(container.decode(stream)):
            require(index < frames, "too many fixture frames")
            rgb = frame.to_ndarray(format="rgb24")
            require(np.array_equal(rgb, fixture_pixels(np, index)), "synthetic fixture round trip failed")
            require(frame.pts is not None and frame.time_base is not None, "missing fixture timestamp")
            stamp = frame.pts * frame.time_base
            # Matroska stores 30 fps timestamps on its millisecond time base.
            require(abs(stamp - Fraction(index, FPS)) <= frame.time_base, "wrong fixture timestamp")
            require(not pts or stamp > Fraction(pts[-1]), "non-increasing fixture timestamp")
            pts.append(str(stamp))
            hashes.append(hashlib.sha256(rgb.tobytes(order="C")).hexdigest())
    require(len(hashes) == frames and len(set(hashes)) == frames, "wrong fixture count/identity")
    return dict(frames=frames, width=WIDTH, height=HEIGHT, fps=str(FPS),
                frame_sha256=hashes, pts=pts)


def inspect_output(av, path, frames=1):
    with av.open(str(path)) as container:
        require(len(container.streams.video) == 1 and not container.streams.audio,
                "wrong stream inventory")
        stream = container.streams.video[0]
        require(stream.codec_context.name == "hevc", "wrong encoded codec")
        require(stream.average_rate == FPS, "wrong output FPS")
        require((stream.width, stream.height) == (WIDTH * SCALE, HEIGHT * SCALE), "wrong output geometry")
        count = 0
        for frame in container.decode(stream):
            require(frame.pts is not None and frame.time_base is not None
                    and frame.pts * frame.time_base == Fraction(count, FPS), "wrong output PTS")
            require((frame.width, frame.height) == (WIDTH * SCALE, HEIGHT * SCALE), "wrong decoded geometry")
            count += 1
        require(count == frames, "wrong decoded frame count")
        return dict(frames=count, width=stream.width, height=stream.height,
                    fps=str(stream.average_rate), codec=stream.codec_context.name, audio=False)


def run_smoke(nodes, torch, av, np, directory, folder_paths):
    """Forward real model/session/Writer calls; observe native codec and step."""
    from comfy_api.latest import InputImpl
    directory = Path(directory)
    fixture = directory / "synthetic.mkv"
    make_fixture(av, np, fixture)
    events = {"encoder": [], "steps": 0}
    original_writer, original_stream = nodes.Writer, nodes.VideoStream

    class ObservedWriter(original_writer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            events["encoder"].append(self.stream.codec_context.name)

    class ObservedStream(original_stream):
        def step(self, *args, **kwargs):
            result = super().step(*args, **kwargs)
            events["steps"] += 1
            return result

    nodes.Writer, nodes.VideoStream = ObservedWriter, ObservedStream
    try:
        with torch.inference_mode():
            start = time.perf_counter()
            model = nodes.ReCaVSRLoader.execute(Path(MODEL_FILES[0]).name).result[0]
            require(model.transformer.is_dynamic() and model.decoder.is_dynamic(), "model patchers are not dynamic")
            require("int8" in str(model.precision).lower(), "expected INT8 transformer")
            loaded = time.perf_counter()
            output = nodes.ReCaVSRUpscale.execute(
                model, scale=SCALE, color_fix="none", seed=42, decoder="flashdecoder",
                kernels="fast", kv_offload=False, encoder="auto",
                video=InputImpl.VideoFromFile(str(fixture))).result[0]
            elapsed = time.perf_counter() - loaded
    finally:
        nodes.Writer, nodes.VideoStream = original_writer, original_stream
    require(events["encoder"] == ["hevc_nvenc"] and events["steps"] == 1,
            "unexpected actual encoder or transformer activity: " + repr(events))
    path = Path(output.get_stream_source()).resolve()
    output_root = Path(folder_paths.get_temp_directory()).resolve() / "recavsr"
    require(path.parent == output_root and path.is_file(), "missing or unexpected node output path")
    require(list(output_root.glob("*.mp4")) == [path], "unexpected additional outputs")
    result = inspect_output(av, path)
    return dict(model_load_seconds=loaded - start, upscale_seconds=elapsed,
                output=str(path), media=result, activity=events, fixture_sha256=sha_file(fixture))



def load_capture_module(expected_hash):
    # -I excludes the runner's directory from sys.path; use the exact sibling.
    require(sha_file(CAPTURE_PATH) == expected_hash, "capture helper changed")
    spec = importlib.util.spec_from_file_location("_recavsr_inference_capture", CAPTURE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    require(Path(module.__file__).resolve() == CAPTURE_PATH, "wrong capture helper")
    return module


def plan_jobs(mode, frames=None):
    if mode != "parity":
        return [dict(name=variant, variant=variant, revision=revision)
                for variant, revision in REVISIONS.items()]
    counts = PARITY_FRAMES if frames is None else (frames,)
    require(all(n in PARITY_FRAMES for n in counts), "unsupported parity case")
    return [dict(name=f"frames-{count}-{variant}", variant=variant,
                 revision=revision, frames=count)
            for count in counts for variant, revision in REVISIONS.items()]


def run_parity(nodes, torch, av, np, directory, folder_paths, capture_module, frames, raw=False):
    """One warm-up plus two captured executions with the same loaded patchers."""
    from comfy_api.latest import InputImpl
    directory = Path(directory)
    fixture = directory / "synthetic.mkv"
    identity = make_fixture(av, np, fixture, frames)
    fixture_sha = sha_file(fixture)
    video_io = sys.modules[nodes.__package__ + ".recavsr.video_io"]
    original_writer, original_stream = nodes.Writer, nodes.VideoStream
    original_decoder = nodes.DecoderStream
    output_root = Path(folder_paths.get_temp_directory()).resolve() / "recavsr"
    paths = set()
    runs = []
    with torch.inference_mode():
        start = time.perf_counter()
        model = nodes.ReCaVSRLoader.execute(Path(MODEL_FILES[0]).name).result[0]
        require(model.transformer.is_dynamic() and model.decoder.is_dynamic(), "model patchers are not dynamic")
        require("int8" in str(model.precision).lower(), "expected INT8 transformer")
        load_seconds = time.perf_counter() - start
        for index in range(PARITY_REPEATS + 1):
            events = dict(encoder=[], streams=0, decoders=0, steps=0)

            class ObservedWriter(original_writer):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    events["encoder"].append(self.stream.codec_context.name)

            class ObservedStream(original_stream):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    events["streams"] += 1

                def step(self, *args, **kwargs):
                    result = super().step(*args, **kwargs)
                    events["steps"] += 1
                    return result

            class ObservedDecoder(original_decoder):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    events["decoders"] += 1

            capture = None
            if index:
                raw_path = directory / f"repeat-{index}.rgb8" if raw else None
                capture = capture_module.RGB8Capture(WIDTH * SCALE, HEIGHT * SCALE, frames, raw_path)
            context = capture_module.observe_writer(video_io, capture) if capture else nullcontext()
            nodes.Writer, nodes.VideoStream, nodes.DecoderStream = ObservedWriter, ObservedStream, ObservedDecoder
            try:
                start = time.perf_counter()
                with context:
                    output = nodes.ReCaVSRUpscale.execute(
                        model, scale=SCALE, color_fix="none", seed=42, decoder="flashdecoder",
                        kernels="fast", kv_offload=False, encoder="auto",
                        video=InputImpl.VideoFromFile(str(fixture))).result[0]
                elapsed = time.perf_counter() - start
            finally:
                nodes.Writer, nodes.VideoStream, nodes.DecoderStream = (
                    original_writer, original_stream, original_decoder)
            steps = 1 + (max(0, frames - 21) + 7) // 8
            require(events == dict(encoder=["hevc_nvenc"], streams=1, decoders=1, steps=steps),
                    "unexpected inference activity: " + repr(events))
            path = Path(output.get_stream_source()).resolve()
            require(path.parent == output_root and path.is_file() and path not in paths,
                    "missing, unexpected or reused node output path")
            paths.add(path)
            require(set(output_root.glob("*.mp4")) == paths, "unexpected additional outputs")
            result = dict(output=str(path), media=inspect_output(av, path, frames),
                          activity=events, upscale_seconds=elapsed)
            if capture:
                result["capture"] = capture.report()
            runs.append(result)
    require(sha_file(fixture) == fixture_sha, "synthetic fixture changed during inference")
    return dict(input=identity, fixture_sha256=fixture_sha, seed=42, scale=SCALE,
                decoder="flashdecoder", color_fix="none", kernels="fast",
                model_load_seconds=load_seconds, warmup=runs[0], repetitions=runs[1:])


def evaluate_parity(capture_module, baseline, candidate, frames, *, raw=False):
    """Compare matched inputs and two warmed repetitions; no implicit tolerance."""
    for report in (baseline, candidate):
        require(report.get("seed") == 42 and report.get("scale") == SCALE
                and report.get("decoder") == "flashdecoder" and report.get("color_fix") == "none"
                and report.get("kernels") == "fast", "unexpected parity configuration")
        identity = report["input"]
        require(identity["frames"] == frames and identity["width"] == WIDTH
                and identity["height"] == HEIGHT and identity["fps"] == str(FPS)
                and len(identity["frame_sha256"]) == frames and len(identity["pts"]) == frames
                and len(set(identity["frame_sha256"])) == frames, "invalid input identity")
        repetitions = report["repetitions"]
        require(len(repetitions) == PARITY_REPEATS, "incomplete parity repetitions")
        runs = [report["warmup"], *repetitions]
        require(len({run["output"] for run in runs}) == len(runs), "reused output path")
        for index, run in enumerate(runs):
            require(run["media"] == dict(frames=frames, width=WIDTH * SCALE, height=HEIGHT * SCALE,
                                         fps=str(FPS), codec="hevc", audio=False), "wrong parity output media")
            require(run["activity"] == dict(encoder=["hevc_nvenc"], streams=1, decoders=1,
                                            steps=1 + (max(0, frames - 21) + 7) // 8),
                    "wrong parity activity")
            if index:
                c = run["capture"]
                capture_module.validate_report(c)
                require(c["frames"] == frames and c["width"] == WIDTH * SCALE
                        and c["height"] == HEIGHT * SCALE, "wrong capture geometry/count")
                require(bool(c.get("raw_path")) == raw, "wrong raw capture option")
    require(baseline["input"] == candidate["input"], "baseline and candidate input pixels/PTS differ")
    a, b = (r["capture"] for r in baseline["repetitions"])
    c, d = (r["capture"] for r in candidate["repetitions"])
    comparisons = {
        "baseline_repeatability": capture_module.compare_captures(a, b),
        "candidate_repeatability": capture_module.compare_captures(c, d),
        "matched_repeat_1": capture_module.compare_captures(a, c),
        "matched_repeat_2": capture_module.compare_captures(b, d),
    }
    if not comparisons["baseline_repeatability"]["exact"]:
        status = "baseline_unstable"
    elif not comparisons["candidate_repeatability"]["exact"]:
        status = "candidate_unstable"
    elif not all(c["exact"] for c in comparisons.values()):
        status = "mismatch"
    else:
        status = "exact"
    return dict(frames=frames, status=status, comparisons=comparisons)


def load_matrix_module(expected_hash):
    require(sha_file(MATRIX_PATH) == expected_hash, "matrix helper changed")
    spec = importlib.util.spec_from_file_location("_recavsr_inference_matrix", MATRIX_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    require(Path(module.__file__).resolve() == MATRIX_PATH, "wrong matrix helper")
    return module


def load_helper(path, expected_hash, name):
    require(sha_file(path) == expected_hash, "benchmark helper changed")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    require(Path(module.__file__).resolve() == path, "wrong benchmark helper")
    return module


def native_child(spec_path):
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    directory = Path(spec_path).resolve().parent
    report_path = directory / "report.json"
    report = {"status": "failed", "variant": spec["variant"], "revision": spec["revision"]}
    try:
        require(REVISIONS[spec["variant"]] == spec["revision"], "wrong revision in child")
        require(sha_file(RUNNER) == spec["runner_sha256"], "runner changed")
        config = spec["config"]
        require(Path(sys.executable).resolve() == Path(config["python"]), "wrong embedded executable")
        verify_revision(config["comfyui"], config["comfyui_revision"])
        torch, av, np, folders, info = initialize_runtime(config, directory)
        report["runtime"] = info
        nodes = load_snapshot_package(spec["source"], spec["source_hashes"])
        report["transformer_path"] = verify_models(config, folders)
        if spec["mode"] == "smoke":
            report["smoke"] = run_smoke(nodes, torch, av, np, directory, folders)
        elif spec["mode"] == "parity":
            capture_module = load_capture_module(spec["capture_sha256"])
            report["capture_sha256"] = spec["capture_sha256"]
            report["parity"] = run_parity(nodes, torch, av, np, directory, folders,
                                          capture_module, spec["frames"], spec["raw"])
            require(sha_file(CAPTURE_PATH) == spec["capture_sha256"], "capture helper changed")
        elif spec["mode"] == "matrix":
            matrix = load_matrix_module(spec["matrix_sha256"])
            cap = load_capture_module(spec["capture_sha256"])
            report["job"] = spec["job"]
            report["hashes"] = {key: spec[key] for key in ("matrix_sha256", "capture_sha256", "runner_sha256")}
            report["matrix"] = matrix.execute_case(sys.modules[__name__], cap, nodes, torch, av, np,
                                                   folders, config, spec["case"], spec["job"], directory, spec["raw"])
            require(sha_file(MATRIX_PATH) == spec["matrix_sha256"] and sha_file(CAPTURE_PATH) == spec["capture_sha256"],
                    "matrix or capture helper changed")
        elif spec["mode"] == "benchmark":
            benchmark = load_helper(BENCHMARK_PATH, spec["benchmark_sha256"], "_recavsr_benchmark")
            matrix = load_matrix_module(spec["matrix_sha256"])
            cap = load_capture_module(spec["capture_sha256"])
            report["hashes"] = {key: spec[key] for key in ("benchmark_sha256", "telemetry_sha256",
                                "matrix_sha256", "capture_sha256", "runner_sha256")}
            report["benchmark"] = benchmark.run_case(sys.modules[__name__], matrix, cap, nodes, torch,
                                                       av, np, folders, spec, directory)
            for key, path in (("benchmark_sha256", BENCHMARK_PATH), ("matrix_sha256", MATRIX_PATH),
                              ("capture_sha256", CAPTURE_PATH), ("telemetry_sha256", TELEMETRY_PATH)):
                require(sha_file(path) == spec[key], "benchmark helper changed")
        verify_imports(spec["source"], spec["source_hashes"])
        verify_snapshot(spec["source"], spec["source_hashes"])
        report["status"] = "passed"
    except BaseException:
        report["error"] = traceback.format_exc()
        traceback.print_exc()
    write_json(report_path, report)
    return 0 if report["status"] == "passed" else 1


def controller(args):
    config = load_manifest(args.manifest)
    for revision in REVISIONS.values():
        verify_revision(ROOT, revision)
    verify_revision(config["comfyui"], config["comfyui_revision"])
    jobs = plan_jobs(args.mode, getattr(args, "frames", None))
    is_parity = args.mode == "parity"
    capture_hash = sha_file(CAPTURE_PATH) if is_parity else None
    if args.dry_run:
        print(json.dumps({"mode": args.mode, "revisions": REVISIONS, "jobs": jobs,
                          "capture_sha256": capture_hash, "raw": getattr(args, "raw", False),
                          "command": build_child_command(config, "<local-spec.json>"),
                          "fixture": "synthetic FFV1 (one warm-up, two captured repeats)" if is_parity else "synthetic one-frame FFV1",
                          "allocator": "cudaMallocAsync", "attention": "CK",
                          "runner_sha256": sha_file(RUNNER)}, indent=2))
        return 0
    scratch = Path(config["scratch"])
    scratch.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="stage1d-", dir=scratch))
    print("Local run directory:", run, flush=True)
    summary = {"status": "failed", "mode": args.mode, "runner_sha256": sha_file(RUNNER), "children": []}
    if is_parity:
        summary.update(capture_sha256=capture_hash, comparisons=[])
    try:
        require(shutil.disk_usage(run).free >= 2 * 1024**3, "less than 2 GiB scratch space")
        capture_module = load_capture_module(capture_hash) if is_parity else None
        reports = {}
        for job in jobs:
            variant, revision = job["variant"], job["revision"]
            directory = run / job["name"]
            directory.mkdir()
            source = directory / "source"
            hashes = snapshot(revision, source)
            spec = dict(variant=variant, revision=revision, mode=args.mode, config=config,
                        source=str(source), source_hashes=hashes, runner_sha256=summary["runner_sha256"])
            if is_parity:
                spec.update(capture_sha256=capture_hash, frames=job["frames"], raw=args.raw)
            spec_path = directory / "spec.json"
            write_json(spec_path, spec)
            env = child_env(config, directory)
            for key in ("TEMP", "XDG_CACHE_HOME", "HF_HOME", "TORCH_HOME",
                        "CUDA_CACHE_PATH", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"):
                Path(env[key]).mkdir(parents=True, exist_ok=True)
            report = run_child(build_child_command(config, spec_path), env=env, cwd=directory,
                               timeout=config["timeout_seconds"], log_path=directory / "child.log",
                               report_path=directory / "report.json")
            summary["children"].append(dict(job=job["name"], variant=variant, revision=revision, result=report))
            write_json(run / "summary.json", summary)
            print(variant, report["status"], flush=True)
            require(report["status"] == "passed", variant + " child failed; inspect local report/log")
            if is_parity:
                require(report["variant"] == variant and report["revision"] == revision
                        and report["capture_sha256"] == capture_hash, "wrong parity child report identity")
                reports[(job["frames"], variant)] = report["parity"]
                if variant == "candidate":
                    count = job["frames"]
                    comparison = evaluate_parity(capture_module, reports[(count, "baseline")],
                                                 reports[(count, "candidate")], count, raw=args.raw)
                    summary["comparisons"].append(comparison)
                    write_json(run / "summary.json", summary)
                    print(f"frames={count}: {comparison['status']}", flush=True)
                    require(comparison["status"] == "exact", "numerical comparison requires review")
        summary["status"] = "passed"
    except Exception:
        summary["error"] = traceback.format_exc()
        traceback.print_exc()
    finally:
        write_json(run / "summary.json", summary)
    return 0 if summary["status"] == "passed" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for name in ("preflight", "smoke"):
        command = sub.add_parser(name)
        command.add_argument("--manifest", required=True, type=Path)
        command.add_argument("--dry-run", action="store_true")
    parity = sub.add_parser("parity")
    parity.add_argument("--manifest", required=True, type=Path)
    parity.add_argument("--dry-run", action="store_true")
    parity.add_argument("--frames", type=int, choices=PARITY_FRAMES)
    parity.add_argument("--raw", action="store_true", help="retain local RGB8 and compute error metrics")
    matrix = sub.add_parser("matrix")
    matrix.add_argument("--manifest", required=True, type=Path)
    matrix.add_argument("--case", required=True)
    matrix.add_argument("--local-media", type=Path)
    matrix.add_argument("--vae-sha256")
    matrix.add_argument("--raw", action="store_true")
    matrix.add_argument("--dry-run", action="store_true")
    bench = sub.add_parser("benchmark")
    bench.add_argument("--manifest", required=True, type=Path)
    bench.add_argument("--benchmark-media", required=True, type=Path)
    bench.add_argument("--case", required=True, choices=("short", "lower", "upper", "upper-prefix", "lower-parity"))
    bench.add_argument("--start-temperature-c", type=float,
                       help="stricter child-start ceiling (at most 65 C); match first child within 2 C")
    bench.add_argument("--dry-run", action="store_true")
    child = sub.add_parser("_child")
    child.add_argument("spec", type=Path)
    args = parser.parse_args()
    if args.mode == "matrix":
        return load_matrix_module(sha_file(MATRIX_PATH)).controller(sys.modules[__name__], args)
    if args.mode == "benchmark":
        return load_helper(BENCHMARK_PATH, sha_file(BENCHMARK_PATH), "_recavsr_benchmark").controller(sys.modules[__name__], args)
    return native_child(args.spec) if args.mode == "_child" else controller(args)


if __name__ == "__main__":
    raise SystemExit(main())

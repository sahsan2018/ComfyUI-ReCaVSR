"""Torch-free controller tests; all inputs and paths are synthetic."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest

RUNNER = Path(__file__).resolve().parents[1] / "runtime/inference_validation.py"
spec = importlib.util.spec_from_file_location("inference_validation_test", RUNNER)
iv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(iv)


@pytest.fixture
def manifest(tmp_path, monkeypatch):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    monkeypatch.setattr(iv, "ROOT", checkout)
    comfy, models = tmp_path / "comfy", tmp_path / "models"
    comfy.mkdir()
    (comfy / "main.py").touch()
    python = tmp_path / "embedded" / "python.exe"
    python.parent.mkdir()
    python.touch()
    hashes = {}
    for name in iv.MODEL_FILES:
        file = models / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(b"synthetic test data")
        hashes[name] = iv.sha_file(file)
    config = dict(comfyui=str(comfy), models=str(models), python=str(python),
                  scratch=str(tmp_path / "scratch"), comfyui_revision="a" * 40,
                  gpu_uuid="GPU-12345678-1234-1234-1234-123456789abc",
                  model_hashes=hashes, timeout_seconds=60)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path, config


def test_manifest_and_command(manifest):
    path, config = manifest
    assert iv.load_manifest(path) == config
    assert iv.build_child_command(config, "spec.json") == [
        config["python"], "-I", "-B", str(iv.RUNNER), "_child", "spec.json"]


@pytest.mark.parametrize("key,value", [
    ("timeout_seconds", 0), ("timeout_seconds", float("inf")),
    ("timeout_seconds", True), ("gpu_uuid", "0"),
    ("comfyui_revision", "abcdef"), ("scratch", "relative"),
    ("model_hashes", {}), ("unexpected", "data"),
])
def test_invalid_manifest(manifest, key, value):
    path, config = manifest
    config[key] = value
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(RuntimeError):
        iv.load_manifest(path)


@pytest.mark.parametrize("protected", ["comfyui", "checkout"])
def test_scratch_cannot_overlap_protected_root(manifest, protected):
    path, config = manifest
    config["scratch"] = str(iv.ROOT) if protected == "checkout" else config[protected]
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(RuntimeError, match="scratch"):
        iv.load_manifest(path)


def test_child_env_isolation(manifest, tmp_path):
    _, config = manifest
    original = {"PYTORCH_ALLOC_CONF": "backend:native", "PYTORCH_CUDA_ALLOC_CONF": "backend:native",
                "CUDA_LAUNCH_BLOCKING": "1", "PYTHONPATH": "bad", "KEEP": "yes"}
    env = iv.child_env(config, tmp_path, original)
    assert env["CUDA_VISIBLE_DEVICES"] == config["gpu_uuid"]
    assert env["TEMP"] == str(tmp_path / "os-temp")
    assert env["KEEP"] == "yes"
    assert not any(k in env for k in original if k != "KEEP")
    assert original["CUDA_LAUNCH_BLOCKING"] == "1"


def test_pinned_snapshot_and_import_integrity(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    for path in ("__init__.py", "nodes.py", "pyproject.toml", "LICENSE", "recavsr/__init__.py"):
        p = repo / path
        p.parent.mkdir(exist_ok=True)
        p.write_text("original\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=Test", "-c",
                    "user.email=test@example.invalid", "commit", "-qm", "fixture"], check=True)
    revision = iv.git(repo, "rev-parse", "HEAD")
    (repo / "nodes.py").write_text("working tree change", encoding="utf-8")
    (repo / "untracked.txt").write_text("not archived", encoding="utf-8")
    root = tmp_path / "snapshot"
    hashes = iv.snapshot(revision, root, root=repo)
    assert (root / "nodes.py").read_text(encoding="utf-8") == "original\n"
    assert "untracked.txt" not in hashes
    iv.verify_snapshot(root, hashes)
    name = iv.PACKAGE + ".nodes"
    iv.verify_imports(root, hashes, {name: SimpleNamespace(__file__=root / "nodes.py")})
    with pytest.raises(RuntimeError, match="escaped"):
        iv.verify_imports(root, hashes, {name: SimpleNamespace(__file__=repo / "nodes.py")})
    (root / "nodes.py").write_text("tampered", encoding="utf-8")
    with pytest.raises(RuntimeError, match="unverified"):
        iv.verify_imports(root, hashes, {name: SimpleNamespace(__file__=root / "nodes.py")})
    with pytest.raises(RuntimeError, match="content mismatch"):
        iv.verify_snapshot(root, hashes)


@pytest.mark.parametrize("code,report,expected", [
    (0, {"status": "passed"}, "passed"),
    (1, {"status": "passed"}, "failed"),
    (0, {"status": "failed"}, "failed"),
    (0, None, "failed"),
])
def test_child_result(tmp_path, code, report, expected):
    report_path = tmp_path / "report.json"
    script = "import pathlib,sys; print('local log'); "
    if report is not None:
        script += "pathlib.Path(sys.argv[1]).write_text(" + repr(json.dumps(report)) + "); "
    script += "sys.exit(" + str(code) + ")"
    log = tmp_path / "log.txt"
    result = iv.run_child([sys.executable, "-I", "-B", "-c", script, str(report_path)],
                          env=os.environ.copy(), cwd=tmp_path, timeout=10,
                          log_path=log, report_path=report_path)
    assert result["status"] == expected
    assert "local log" in log.read_text(encoding="utf-8")


def test_timeout_is_not_success(tmp_path):
    result = iv.run_child([sys.executable, "-I", "-B", "-c", "import time; time.sleep(10)"],
                          env=os.environ.copy(), cwd=tmp_path, timeout=0.1,
                          log_path=tmp_path / "log.txt", report_path=tmp_path / "report.json")
    assert result["status"] == "timeout"


@pytest.fixture
def controlled_runtime(manifest, tmp_path, monkeypatch):
    """Real package imports, controlled native APIs; no Torch/CUDA initialization."""
    _, config = manifest
    root = Path(config["comfyui"])
    directory = tmp_path / "child"
    base = directory / "base"
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    monkeypatch.delitem(sys.modules, "torch", raising=False)

    def module(name, *, package=False, **attrs):
        result = ModuleType(name)
        if package:
            result.__path__ = []
        result.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, result)
        parent, _, child = name.rpartition(".")
        if parent:
            setattr(sys.modules[parent], child, result)
        return result

    events = []
    module("comfy", package=True)
    module("comfy.options", enable_args_parsing=lambda: events.append("args"))
    module("cuda_malloc", __file__=str(root / "cuda_malloc.py"))
    main = module("main", __file__=str(root / "main.py"))
    module("av", __version__="stub")
    module("numpy", __version__="stub")
    module("folder_paths", __file__=str(root / "folder_paths.py"),
           models_dir=config["models"], get_temp_directory=lambda: str(base / "temp"),
           get_output_directory=lambda: str(base / "output"),
           get_user_directory=lambda: str(base / "user"),
           get_folder_paths=lambda name: [str(base / name)])
    device = SimpleNamespace(type="cuda", index=0)
    module("comfy.memory_management", aimdo_enabled=True)
    module("comfy.model_management", get_torch_device=lambda: device)
    dynamic = type("ModelPatcherDynamic", (), {})
    module("comfy.model_patcher", CoreModelPatcher=dynamic, ModelPatcherDynamic=dynamic)
    module("comfy.ldm", package=True)
    module("comfy.ldm.modules", package=True)

    def attention_comfy_kitchen_int8():
        pass

    module("comfy.ldm.modules.attention", optimized_attention=attention_comfy_kitchen_int8,
           attention_comfy_kitchen_int8=attention_comfy_kitchen_int8)

    def import_main(name):
        assert name == "main"
        assert events == ["args"] and "torch" not in sys.modules
        assert sys.argv[0] == str(root / "main.py")
        cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: 1,
                               get_device_properties=lambda _: SimpleNamespace(
                                   name="synthetic GPU", uuid=config["gpu_uuid"]),
                               memory=SimpleNamespace(get_allocator_backend=lambda: "cudaMallocAsync"))
        module("torch", __version__="stub", version=SimpleNamespace(cuda="stub"), cuda=cuda)
        return main

    monkeypatch.setattr(iv, "importlib", SimpleNamespace(import_module=import_main))
    return config, directory


def test_initialize_runtime(controlled_runtime):
    config, directory = controlled_runtime
    torch, av, np, folders, info = iv.initialize_runtime(config, directory)
    assert (torch, av, np, folders) == tuple(sys.modules[name] for name in
                                           ("torch", "av", "numpy", "folder_paths"))
    assert info["comfyui_main"] == str(Path(config["comfyui"]) / "main.py")
    assert info["gpu_uuid"] == config["gpu_uuid"]
    assert info["allocator"] == "cudaMallocAsync"
    assert info["aimdo_enabled"] and info["patcher"] == "ModelPatcherDynamic"
    assert info["attention"] == "attention_comfy_kitchen_int8"


@pytest.mark.parametrize("name,message", [
    ("main", "wrong ComfyUI main"),
    ("cuda_malloc", "wrong allocator module"),
    ("folder_paths", "wrong folder_paths"),
])
def test_initialize_runtime_rejects_wrong_source(controlled_runtime, name, message):
    config, directory = controlled_runtime
    sys.modules[name].__file__ = str(directory / (name + ".py"))
    with pytest.raises(RuntimeError, match=message):
        iv.initialize_runtime(config, directory)


@pytest.mark.parametrize("frames", [1, 30])
def test_synthetic_fixture_order(tmp_path, frames):
    import av
    import numpy as np

    path = tmp_path / "fixture.mkv"
    identity = iv.make_fixture(av, np, path, frames)
    with av.open(str(path)) as container:
        decoded = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
    assert len(decoded) == frames
    assert [tuple(f[0, 0]) for f in decoded] == [(7*i % 256, 13*i % 256, 19*i % 256) for i in range(frames)]
    import hashlib
    assert identity["frame_sha256"] == [hashlib.sha256(f.tobytes()).hexdigest() for f in decoded]


def test_parity_plan_preserves_existing_modes():
    assert [job["name"] for job in iv.plan_jobs("smoke")] == ["baseline", "candidate"]
    assert iv.plan_jobs("preflight") == iv.plan_jobs("smoke")
    assert [(j["frames"], j["variant"]) for j in iv.plan_jobs("parity")] == [
        (1, "baseline"), (1, "candidate"), (30, "baseline"), (30, "candidate")]
    assert len(iv.plan_jobs("parity", 30)) == 2
    with pytest.raises(RuntimeError, match="unsupported"):
        iv.plan_jobs("parity", 20)


def test_capture_helper_identity():
    assert iv.load_capture_module(iv.sha_file(iv.CAPTURE_PATH)).RGB8Capture
    with pytest.raises(RuntimeError, match="helper changed"):
        iv.load_capture_module("0" * 64)


def parity_report(prefix, digests=("a", "a")):
    def run(index, digest=None):
        result = dict(output=f"{prefix}-{index}.mp4",
                      media=dict(frames=1, width=1280, height=960, fps="30", codec="hevc", audio=False),
                      activity=dict(encoder=["hevc_nvenc"], streams=1, decoders=1, steps=1))
        if digest is not None:
            result["capture"] = dict(width=1280, height=960, frames=1,
                                     frame_sha256=[digest * 64], stream_sha256=digest * 64, raw_path=None)
        return result
    return dict(input=dict(frames=1, width=320, height=240, fps="30",
                           frame_sha256=["0" * 64], pts=["0"]),
                seed=42, scale=4, decoder="flashdecoder", color_fix="none", kernels="fast",
                warmup=run(0), repetitions=[run(1, digests[0]), run(2, digests[1])])


@pytest.mark.parametrize("baseline,candidate,status", [
    (("a", "a"), ("a", "a"), "exact"),
    (("a", "b"), ("a", "a"), "baseline_unstable"),
    (("a", "a"), ("a", "b"), "candidate_unstable"),
    (("a", "a"), ("b", "b"), "mismatch"),
])
def test_parity_classification(baseline, candidate, status):
    cap = iv.load_capture_module(iv.sha_file(iv.CAPTURE_PATH))
    result = iv.evaluate_parity(cap, parity_report("a", baseline), parity_report("b", candidate), 1)
    assert result["status"] == status


@pytest.mark.parametrize("mutation,message", [
    ("input", "input pixels/PTS differ"), ("output", "reused output path"),
    ("missing", "incomplete parity repetitions"), ("activity", "wrong parity activity"),
    ("geometry", "wrong capture geometry/count"), ("raw", "wrong raw capture option"),
])
def test_parity_rejects_invalid_evidence(mutation, message):
    cap = iv.load_capture_module(iv.sha_file(iv.CAPTURE_PATH))
    a, b = parity_report("a"), parity_report("b")
    repeat = b["repetitions"][0]
    if mutation == "input":
        b["input"]["pts"] = ["1"]
    elif mutation == "output":
        repeat["output"] = b["warmup"]["output"]
    elif mutation == "missing":
        b["repetitions"].pop()
    elif mutation == "activity":
        repeat["activity"]["steps"] = 2
    elif mutation == "geometry":
        repeat["capture"]["width"] = 1
    elif mutation == "raw":
        repeat["capture"]["raw_path"] = "unexpected.rgb8"
    with pytest.raises(RuntimeError, match=message):
        iv.evaluate_parity(cap, a, b, 1)


@pytest.mark.parametrize("reuse", [False, True])
def test_repeated_native_adapter_with_controlled_nodes(tmp_path, monkeypatch, reuse):
    """Actual repetition/capture control flow, fake node computation only."""
    from contextlib import nullcontext
    import numpy as np

    cap = iv.load_capture_module(iv.sha_file(iv.CAPTURE_PATH))
    root = tmp_path / "temp" / "recavsr"
    root.mkdir(parents=True)
    calls = []
    module = ModuleType("comfy_api.latest")
    module.InputImpl = SimpleNamespace(VideoFromFile=lambda path: path)
    package = ModuleType("comfy_api")
    package.__path__ = []
    package.latest = module
    monkeypatch.setitem(sys.modules, "comfy_api", package)
    monkeypatch.setitem(sys.modules, "comfy_api.latest", module)
    av = SimpleNamespace(VideoFrame=SimpleNamespace(from_ndarray=lambda *a, **k: None))
    vio = SimpleNamespace(av=av)
    monkeypatch.setitem(sys.modules, "synthetic_package.recavsr.video_io", vio)
    dynamic = SimpleNamespace(is_dynamic=lambda: True)
    model = SimpleNamespace(transformer=dynamic, decoder=dynamic, precision="int8")
    nodes = SimpleNamespace(__package__="synthetic_package")

    class Writer:
        def __init__(self):
            self.stream = SimpleNamespace(codec_context=SimpleNamespace(name="hevc_nvenc"))

    class Stream:
        def step(self):
            pass

    class Decoder:
        pass

    nodes.Writer, nodes.VideoStream, nodes.DecoderStream = Writer, Stream, Decoder

    def execute(loaded_model, **kwargs):
        assert loaded_model is model and kwargs["seed"] == 42
        nodes.Writer()
        nodes.VideoStream().step()
        nodes.DecoderStream()
        vio.av.VideoFrame.from_ndarray(np.zeros((960, 1280, 3), np.uint8), format="rgb24")
        path = root / f"{0 if reuse else len(calls)}.mp4"
        path.write_bytes(b"synthetic")
        calls.append(kwargs)
        return SimpleNamespace(result=[SimpleNamespace(get_stream_source=lambda: str(path))])

    loads = []

    def load(*args):
        loads.append(args)
        return SimpleNamespace(result=[model])

    nodes.ReCaVSRLoader = SimpleNamespace(execute=load)
    nodes.ReCaVSRUpscale = SimpleNamespace(execute=execute)

    def fixture(av, np, path, frames):
        path.write_bytes(b"fixture")
        return parity_report("fixture")["input"]

    monkeypatch.setattr(iv, "make_fixture", fixture)
    monkeypatch.setattr(iv, "inspect_output", lambda *a: parity_report("fixture")["warmup"]["media"])
    args = (nodes, SimpleNamespace(inference_mode=nullcontext), av, np, tmp_path,
            SimpleNamespace(get_temp_directory=lambda: str(root.parent)), cap, 1)
    if reuse:
        with pytest.raises(RuntimeError, match="reused node output"):
            iv.run_parity(*args)
        assert len(calls) == 2
    else:
        result = iv.run_parity(*args)
        assert len(calls) == 3 and len(loads) == 1
        assert len(result["repetitions"]) == 2
        assert "capture" not in result["warmup"]
        assert cap.compare_captures(*(x["capture"] for x in result["repetitions"]))["exact"]
    assert (nodes.Writer, nodes.VideoStream, nodes.DecoderStream) == (Writer, Stream, Decoder)
    assert vio.av is av


@pytest.mark.parametrize("baseline,candidate,status", [
    (("a", "a"), ("a", "a"), "exact"),
    (("a", "b"), ("a", "a"), "baseline_unstable"),
    (("a", "a"), ("a", "b"), "candidate_unstable"),
    (("a", "a"), ("b", "b"), "mismatch"),
])
def test_controller_enforces_parity_gate(manifest, monkeypatch, baseline, candidate, status):
    """Real controller, comparison and persisted summary; only external work is stubbed."""
    path, config = manifest
    monkeypatch.setattr(iv, "verify_revision", lambda *args: None)
    monkeypatch.setattr(iv.shutil, "disk_usage", lambda _: SimpleNamespace(free=3 * 1024**3))

    def snapshot(revision, directory):
        directory.mkdir()
        return {}

    monkeypatch.setattr(iv, "snapshot", snapshot)
    calls = []

    def child(command, *, cwd, **kwargs):
        spec = json.loads(Path(command[-1]).read_text(encoding="utf-8"))
        variant, frames = spec["variant"], spec["frames"]
        calls.append((frames, variant))
        digests = (baseline if variant == "baseline" else candidate) if frames == 1 else ("c", "c")
        result = parity_report(Path(cwd).name, digests)
        if frames == 30:
            # Valid, stable controlled evidence for the subsequent workload.
            # It must be reached only after the first comparison passes.
            result["input"].update(frames=frames,
                                   frame_sha256=[f"{i:064x}" for i in range(frames)],
                                   pts=[str(iv.Fraction(i, iv.FPS)) for i in range(frames)])
            for run in [result["warmup"], *result["repetitions"]]:
                run["media"]["frames"] = frames
                run["activity"]["steps"] = 3
                if "capture" in run:
                    capture = run["capture"]
                    capture["frames"] = frames
                    capture["frame_sha256"] *= frames
        return dict(status="passed", variant=variant, revision=spec["revision"],
                    capture_sha256=spec["capture_sha256"], parity=result)

    monkeypatch.setattr(iv, "run_child", child)
    code = iv.controller(SimpleNamespace(manifest=path, mode="parity",
                                         frames=None, dry_run=False, raw=False))
    summaries = list(Path(config["scratch"]).glob("stage1d-*/summary.json"))
    assert len(summaries) == 1
    summary = json.loads(summaries[0].read_text(encoding="utf-8"))
    exact = status == "exact"
    assert code == (0 if exact else 1)
    assert summary["status"] == ("passed" if exact else "failed")
    assert calls == ([(1, "baseline"), (1, "candidate"),
                      (30, "baseline"), (30, "candidate")] if exact else
                     [(1, "baseline"), (1, "candidate")])
    assert len(summary["children"]) == len(calls)
    assert all(entry["result"]["status"] == "passed" for entry in summary["children"])
    assert [(c["frames"], c["status"]) for c in summary["comparisons"]] == (
        [(1, "exact"), (30, "exact")] if exact else [(1, status)])
    comparisons = summary["comparisons"][0]["comparisons"]
    assert comparisons["baseline_repeatability"]["exact"] == (baseline[0] == baseline[1])
    assert comparisons["candidate_repeatability"]["exact"] == (candidate[0] == candidate[1])
    assert comparisons["matched_repeat_1"]["exact"] == (baseline[0] == candidate[0])
    assert comparisons["matched_repeat_2"]["exact"] == (baseline[1] == candidate[1])
    if exact:
        assert "error" not in summary
    else:
        assert "numerical comparison requires review" in summary["error"]


def test_matrix_helper_identity():
    assert iv.load_matrix_module(iv.sha_file(iv.MATRIX_PATH)).CASES
    with pytest.raises(RuntimeError, match="matrix helper changed"):
        iv.load_matrix_module("0" * 64)

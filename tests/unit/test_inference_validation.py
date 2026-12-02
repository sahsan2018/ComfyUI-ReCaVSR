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

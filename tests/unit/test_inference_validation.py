"""Torch-free controller tests; all inputs and paths are synthetic."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

RUNNER = Path(__file__).resolve().parents[1] / "runtime/inference_validation.py"
spec = importlib.util.spec_from_file_location("inference_validation_test", RUNNER)
iv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(iv)


@pytest.fixture
def manifest(tmp_path):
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


def test_scratch_cannot_overlap_installation(manifest):
    path, config = manifest
    config["scratch"] = config["comfyui"]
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

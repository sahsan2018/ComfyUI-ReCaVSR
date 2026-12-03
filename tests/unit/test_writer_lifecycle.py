"""Run real Writer lifecycle cases in disposable deadline-bounded child processes."""
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("group", ["success", "acquire", "submit", "worker", "finalize", "quarantine"])
def test_writer_lifecycle_child(tmp_path, group):
    root = Path(__file__).resolve().parents[2]
    command = [
        sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider",
        "--basetemp", str(tmp_path / "child"), "-o", "faulthandler_timeout=10",
        "tests/writer_cases.py", "-k", f"test_{group}_",
    ]
    try:
        result = subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired as error:
        pytest.fail(f"Writer {group} child exceeded 30s deadline.\n{error.stdout}\n{error.stderr}")
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    print(result.stdout)

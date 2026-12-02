"""CPU policy and telemetry parsing tests; no real GPU access."""
import importlib.util
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[1]/"runtime/benchmark_telemetry.py"
spec = importlib.util.spec_from_file_location("telemetry_test", PATH)
tm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tm)
UUID = "GPU-12345678-1234-1234-1234-123456789abc"


def sample(temp):
    return dict(temperature_c=temp)


def test_parse_gpu():
    row = tm.parse_gpu(UUID+", 70, 21000, 99, N/A, 300.5, 2100, 13365, 45",UUID)
    assert row["temperature_c"] == 70 and row["gpu_used_mib"] == 21000
    assert row["encoder_util_pct"] is None and row["power_w"] == 300.5


@pytest.mark.parametrize("line", [
    "bad, 70, 21000, 99, 5, 300, 2100, 13365, 45",
    UUID+", N/A, 21000, 99, 5, 300, 2100, 13365, 45",
    UUID+", 70, NaN, 99, 5, 300, 2100, 13365, 45",
    UUID+", 70, 21000",
])
def test_bad_sample(line):
    with pytest.raises(RuntimeError):
        tm.parse_gpu(line,UUID)


def test_hot_sustained_and_reset():
    p = tm.ThermalPolicy()
    for t in range(30):
        assert p.observe(sample(85),t) is None
    assert p.observe(sample(85),30) == "sustained_temperature"
    p = tm.ThermalPolicy()
    for t in range(25):
        assert p.observe(sample(85),t) is None
    assert p.observe(sample(84),25) is None
    for t in range(26,56):
        assert p.observe(sample(85),t) is None
    assert p.observe(sample(85),56) == "sustained_temperature"


def test_immediate_and_monitor_gap():
    assert tm.ThermalPolicy().observe(sample(88),0) == "immediate_temperature"
    p = tm.ThermalPolicy()
    assert p.observe(sample(60),0) is None
    assert p.observe(sample(60),6) == "monitoring_gap"


def test_thermal_throttling():
    fields = tm.GPU_FIELDS+(tm.OPTIONAL_FIELDS[0],)
    row = tm.parse_gpu(UUID+", 70, 21000, 99, 5, 300, 2100, 13365, 45, Active",UUID,fields)
    assert tm.ThermalPolicy().observe(row,0) == "thermal_throttling"


def test_cooldown_and_stop(tmp_path,monkeypatch):
    values = iter([sample(70),sample(65)])
    monkeypatch.setattr(tm.time,"sleep",lambda _:None)
    assert tm.cool_start(lambda:next(values))["temperature_c"] == 65
    path = tmp_path/"stop.request"
    tm.request_stop(path,"thermal")
    assert path.read_text().strip() == "thermal"


@pytest.mark.parametrize("stop", ["thermal", "monitoring_failure", "none"])
def test_supervisor_classifies_real_child(tmp_path, monkeypatch, stop):
    """Actual subprocess and stop sentinel; controlled telemetry, no GPU calls."""
    import json
    import os
    import sys

    monkeypatch.setattr(tm, "INTERVAL", .02)
    monkeypatch.setattr(tm, "GRACE", 3)
    count = 0
    def gpu():
        nonlocal count
        count += 1
        if count >= 3:
            if stop == "thermal":
                return sample(88)
            if stop == "monitoring_failure":
                raise RuntimeError("synthetic sensor failure")
        return sample(60)

    class Memory:
        def __init__(self, pid):
            assert pid > 0
        def __enter__(self):
            return self
        def __exit__(self, *exc):
            pass
        def __call__(self):
            return dict(working_set_bytes=100,private_bytes=200,available_ram_bytes=300)

    script = (
        "import time,json,pathlib\n"
        "p=pathlib.Path('stop.request')\n"
        "end=time.monotonic()+0.5\n"
        "while not p.exists() and time.monotonic()<end: time.sleep(.01)\n"
        "pathlib.Path('report.json').write_text(json.dumps({'status':'passed'}))\n"
    )
    result = tm.supervise([sys.executable,"-c",script], env=os.environ.copy(),
                          cwd=tmp_path, timeout=10, gpu=gpu, memory_factory=Memory)
    assert (tmp_path/"telemetry.jsonl").is_file()
    if stop == "none":
        assert result["status"] == "passed" and result["supervision"]["stop_reason"] is None
        assert not (tmp_path/"stop.request").exists()
    else:
        assert result["status"] == "failed" and result["child"]["status"] == "passed"
        assert result["supervision"]["stop_reason"].startswith(
            "immediate_temperature" if stop == "thermal" else "monitoring_failure")
        assert (tmp_path/"stop.request").exists()
        assert not result["supervision"]["forced"]

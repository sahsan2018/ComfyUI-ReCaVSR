"""CPU checks of benchmark workload planning, measurements and comparison gates."""
import importlib.util
import json
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[1]/"runtime/inference_validation.py"
spec = importlib.util.spec_from_file_location("benchmark_runner_test",PATH)
iv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(iv)
bm = iv.load_helper(iv.BENCHMARK_PATH,iv.sha_file(iv.BENCHMARK_PATH),"_benchmark_test")
cap = iv.load_capture_module(iv.sha_file(iv.CAPTURE_PATH))


def test_plan():
    assert [j["variant"] for j in bm.plan("lower",iv.REVISIONS)] == ["baseline","candidate"]
    assert [j["variant"] for j in bm.plan("upper",iv.REVISIONS)] == ["candidate","baseline"]
    assert bm.plan("short",iv.REVISIONS)[0]["roles"] == ["cold","warm-1","warm-2","warm-3"]
    assert bm.plan("lower-parity",iv.REVISIONS)[0]["roles"] == ["captured"]
    assert bm.warm_case(dict(bm.WORKLOADS["lower"]))["duration"] == 2
    assert bm.expected_steps(1993) == 248


def test_manifest_and_prefix(tmp_path):
    source = tmp_path/"synthetic.bin"
    source.write_bytes(b"local")
    entry = dict(path=str(source),sha256=iv.sha_file(source),start=0,duration=0)
    path = tmp_path/"manifest.json"
    data = {"upper":entry,"upper-prefix":dict(entry,duration=898/30)}
    path.write_text(json.dumps(data),encoding="utf-8")
    assert bm.load_case("upper-prefix",path)["frames"] == 898
    data["upper-prefix"]["sha256"] = "f"*64
    path.write_text(json.dumps(data),encoding="utf-8")
    with pytest.raises(RuntimeError,match="same upper source"):
        bm.load_case("upper-prefix",path)


def test_stop(tmp_path):
    bm.check_stop(tmp_path)
    (tmp_path/"stop.request").touch()
    with pytest.raises(RuntimeError,match="stop requested"):
        bm.check_stop(tmp_path)


def trace():
    return [dict(t=i/2, temperature_c=60+i/10, gpu_used_mib=100+i,
                 working_set_bytes=1000+i*2, private_bytes=2000+i*4,
                 available_ram_bytes=5000-i*4, gpu_util_pct=99, encoder_util_pct=None,
                 power_w=300, sm_mhz=2000, memory_mhz=13000, fan_pct=40) for i in range(42)]


def test_sample_summary():
    result = bm.summarize_samples(trace(),1,20)
    assert result["samples"] == 39 and result["start_temperature_c"] == 60.2
    assert result["metrics"]["gpu_used_mib"]["max"] == 140
    assert result["metrics"]["private_bytes"]["late_slope_per_second"] == pytest.approx(8)
    assert result["metrics"]["encoder_util_pct"] is None


@pytest.mark.parametrize("change",["missing","gap","start"])
def test_incomplete_telemetry(change):
    rows = trace()
    if change == "missing":
        rows[15]["private_bytes"] = None
    elif change == "gap":
        rows = rows[:10]+rows[25:]
    else:
        rows = rows[3:]
    with pytest.raises(RuntimeError):
        bm.summarize_samples(rows,1,20)


def record(role,c,seconds=10,temp=60,digest="a"):
    n = 60 if role == "warmup" else c["frames"]
    events = dict(zip(("first_step_enter","first_step_return","first_post_step_sync","first_submit_enter",
                       "first_submit_return","last_submit_return","finalize_enter","finalize_return"),[1,2,2.5,3,4,5,6,7]))
    result = dict(role=role,start=0,end=seconds,seconds=seconds,frames=n,events=events,
                  activity=dict(encoder=["hevc_nvenc"],prepared=n,submitted=n,steps=bm.expected_steps(n)),
                  media=dict(frames=n,width=c["width"]*4,height=c["height"]*4,fps=c["fps"],codec="hevc"),
                  telemetry=dict(samples=20,start_temperature_c=temp))
    if role == "captured":
        result["capture"] = dict(width=c["width"]*4,height=c["height"]*4,frames=n,
                                 frame_sha256=[digest*64]*n,stream_sha256=digest*64,raw_path=None)
    return result


def children(c,*,slower=False,hot=False,mismatch=False):
    jobs = bm.plan(c["name"],iv.REVISIONS)
    out = []
    for j in jobs:
        candidate = j["variant"] == "candidate"
        runs = [record(role,c,12 if candidate and slower else 10,67 if candidate and hot else 60,
                       "b" if candidate and mismatch else "a") for role in j["roles"]]
        out.append(dict(status="passed",variant=j["variant"],revision=j["revision"],
                        benchmark=dict(input={"identity":"same"},warm_input=None,runs=runs)))
    return jobs,out


@pytest.mark.parametrize("slower,hot,expected",[(False,False,[]),(True,False,["throughput_regression"]),
                                               (False,True,["starting_temperature_difference"])])
def test_aggregate_gate(slower,hot,expected):
    c = dict(bm.WORKLOADS["short"],name="short")
    jobs,reports = children(c,slower=slower,hot=hot)
    result = bm.aggregate(cap,c,jobs,reports)
    assert result["flags"] == expected
    assert result["status"] == ("review_required" if expected else "measured")
    assert result["memory_review_required"]


@pytest.mark.parametrize("mismatch",[False,True])
def test_separate_parity(mismatch):
    c = dict(bm.WORKLOADS["lower"],name="lower-parity")
    jobs,reports = children(c,mismatch=mismatch)
    assert bm.aggregate(cap,c,jobs,reports)["status"] == ("mismatch" if mismatch else "exact")


def test_no_capture_in_timed_run():
    c = dict(bm.WORKLOADS["short"],name="short")
    jobs,reports = children(c)
    reports[0]["benchmark"]["runs"][0]["capture"] = {}
    with pytest.raises(RuntimeError,match="capture configuration"):
        bm.aggregate(cap,c,jobs,reports)


def test_bad_timing():
    c = dict(bm.WORKLOADS["short"],name="short")
    run = record("cold",c)
    run["events"]["first_step_return"] = 0
    with pytest.raises(RuntimeError,match="timing boundaries"):
        bm.validate_timing(run)


def test_post_step_sync_must_precede_submission():
    run = record("cold", dict(bm.WORKLOADS["short"]))
    run["events"]["first_post_step_sync"] = 4
    with pytest.raises(RuntimeError, match="timing boundaries"):
        bm.validate_timing(run)

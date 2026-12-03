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


@pytest.mark.parametrize("case_name,variant", [
    ("short", "baseline"), ("lower", "candidate"), ("lower-parity", "candidate"),
])
def test_run_case_capture_selection(tmp_path, monkeypatch, case_name, variant):
    """Exercise the real adapter and capture proxy, not just fabricated reports."""
    from contextlib import contextmanager, nullcontext
    import hashlib
    import sys
    from types import ModuleType, SimpleNamespace as NS

    import numpy as np

    key = "lower" if case_name == "lower-parity" else case_name
    source = tmp_path/"synthetic.bin"
    source.write_bytes(b"synthetic benchmark source")
    # Keep the real frame counts/role plans, but tiny controlled RGB8 geometry.
    c = dict(bm.WORKLOADS[key], name=case_name, width=2, height=2,
             path=str(source), sha256=iv.sha_file(source), start=0,
             duration=1 if case_name == "short" else 0)
    job = next(j for j in bm.plan(case_name, iv.REVISIONS) if j["variant"] == variant)
    expected_roles = job["roles"]
    root = tmp_path/"temp"/"recavsr"
    root.mkdir(parents=True)
    audio = (np.zeros((2, 48000), dtype=np.float32), 48000) if c["audio"] else None
    identity = dict(audio=dict(rate=48000, channels=2, samples=48000) if audio is not None else None)
    lifecycle, constructed, attached, encodes, syncs, loads = [], [], [], [], [], []

    api = ModuleType("comfy_api")
    api.__path__ = []
    latest = ModuleType("comfy_api.latest")
    latest.InputImpl = NS(VideoFromFile=lambda path, **kwargs: NS(path=path, **kwargs))
    api.latest = latest
    monkeypatch.setitem(sys.modules, "comfy_api", api)
    monkeypatch.setitem(sys.modules, "comfy_api.latest", latest)
    comfy = ModuleType("comfy")
    comfy.__path__ = []
    management = ModuleType("comfy.model_management")
    original_cancel = lambda: None
    management.throw_exception_if_processing_interrupted = original_cancel
    comfy.model_management = management
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    monkeypatch.setitem(sys.modules, "comfy.model_management", management)

    def encode(array, *, format):
        assert format == "rgb24"
        encodes.append(array.shape)
        return array

    av = NS(VideoFrame=NS(from_ndarray=encode))
    vio = NS(av=av)
    monkeypatch.setitem(sys.modules, "benchmark_fake.recavsr.video_io", vio)
    original_capture, original_observe = cap.RGB8Capture, cap.observe_writer

    def capture_factory(*args, **kwargs):
        constructed.append(args)
        return original_capture(*args, **kwargs)

    @contextmanager
    def observe(module, capture):
        attached.append(capture)
        with original_observe(module, capture):
            yield

    capture_api = NS(RGB8Capture=capture_factory, observe_writer=observe)
    dynamic = NS(is_dynamic=lambda: True)
    model = NS(transformer=dynamic, decoder=dynamic, precision="int8")
    nodes = NS(__package__="benchmark_fake")

    class Writer:
        def __init__(self, path):
            self.path = path
            self.audio = audio
            self.stream = NS(codec_context=NS(name="hevc_nvenc"))

        def put(self, frames):
            for frame in frames:
                assert vio.av.VideoFrame.from_ndarray(frame, format="rgb24") is frame

        def finish(self):
            self.path.write_bytes(b"controlled output")

        def close(self):
            self.path.write_bytes(b"controlled output")

    class Stream:
        def step(self, lq):
            return lq

    class Decoder:
        pass

    def prepare(frames, start, valid, block, size, device):
        return valid

    def synchronize(*args, **kwargs):
        syncs.append(1)

    cuda = NS(synchronize=synchronize, reset_peak_memory_stats=lambda: None,
              memory_allocated=lambda: 1, memory_reserved=lambda: 2,
              max_memory_allocated=lambda: 3, max_memory_reserved=lambda: 4)
    torch = NS(cuda=cuda, inference_mode=nullcontext)
    nodes.Writer, nodes.VideoStream, nodes.DecoderStream = Writer, Stream, Decoder
    nodes.prepare_block = prepare

    def loader(*args):
        loads.append(args)
        return NS(result=[model])

    def execute(loaded_model, **kwargs):
        assert loaded_model is model
        assert kwargs["seed"] == 42 and kwargs["decoder"] == "flashdecoder"
        assert kwargs["color_fix"] == "none" and kwargs["encoder"] == "auto"
        role = expected_roles[len(lifecycle)]
        lifecycle.append(("execute", role))
        assert (vio.av is not av) == (role == "captured")
        count = 60 if role == "warmup" else c["frames"]
        assert kwargs["video"].duration == (bm.warm_case(c)["duration"] if role == "warmup" else c["duration"])
        path = root/f"{role}.mp4"
        writer, stream = nodes.Writer(path), nodes.VideoStream()
        nodes.DecoderStream()
        cuda.synchronize()
        remaining = count
        while remaining:
            block = 21 if remaining == count else 8
            valid = min(remaining, block)
            batch = np.zeros((valid, 8, 8, 3), dtype=np.uint8)
            lq = nodes.prepare_block(batch, 0, valid, block, (8, 8), None)
            stream.step(lq)
            cuda.synchronize()
            writer.put(batch)
            cuda.synchronize()
            remaining -= valid
        if variant == "baseline":
            writer.close()
        else:
            writer.finish()
        return NS(result=[NS(get_stream_source=lambda: str(path))])

    nodes.ReCaVSRLoader = NS(execute=loader)
    nodes.ReCaVSRUpscale = NS(execute=execute)

    def inspect(av_module, np_module, path, config, source_identity):
        assert vio.av is av and cuda.synchronize is synchronize
        assert source_identity == identity
        lifecycle.append(("inspect", Path(path).stem))
        return dict(frames=config["frames"])

    matrix = NS(read_source=lambda *a: (identity, [], audio), inspect_media=inspect)
    result = bm.run_case(iv, matrix, capture_api, nodes, torch, av, np,
                         NS(get_temp_directory=lambda: str(root.parent)),
                         dict(case=c, job=job), tmp_path)
    captured = case_name == "lower-parity"
    assert constructed == ([(8, 8, c["frames"])] if captured else [])
    assert len(attached) == int(captured)
    assert [run["role"] for run in result["runs"]] == expected_roles
    assert ["capture" in run for run in result["runs"]] == [captured]*len(expected_roles)
    assert lifecycle == ([("execute", role) for role in expected_roles]
                         + [("inspect", role) for role in expected_roles])
    counts = [60 if role == "warmup" else c["frames"] for role in expected_roles]
    assert len(encodes) == sum(counts)
    assert len(syncs) == sum(1+2*bm.expected_steps(n) for n in counts)
    assert len(loads) == 1
    if captured:
        expected_frame = hashlib.sha256(
            np.zeros((8, 8, 3), dtype=np.uint8).tobytes()).hexdigest()
        assert result["runs"][0]["capture"]["frame_sha256"] == [expected_frame]*c["frames"]
    assert (nodes.Writer, nodes.VideoStream, nodes.DecoderStream, nodes.prepare_block) == (
        Writer, Stream, Decoder, prepare)
    assert vio.av is av and cuda.synchronize is synchronize
    assert management.throw_exception_if_processing_interrupted is original_cancel


@pytest.mark.parametrize("outcome", ["success", "failed", "thermal_stop",
                                     "matched", "unmatched", "too_hot", "warm_mismatch"])
def test_controller_persists_child_gate(tmp_path, monkeypatch, outcome):
    """Real controller, telemetry aggregation and JSON; stub external execution only."""
    from types import SimpleNamespace as NS

    source = tmp_path/"synthetic.bin"
    source.write_bytes(b"synthetic benchmark source")
    media = tmp_path/"media.json"
    media.write_text(json.dumps({"short": dict(path=str(source), sha256=iv.sha_file(source),
                                               start=0, duration=1)}), encoding="utf-8")
    c = bm.load_case("short", media)
    jobs, reports = children(c)
    config = dict(comfyui=str(tmp_path), comfyui_revision="a"*40, scratch=str(tmp_path/"scratch"),
                  python="stub", timeout_seconds=120, gpu_uuid="stub")
    monkeypatch.setattr(bm, "sys", NS(platform="win32"))
    monkeypatch.setattr(iv, "load_manifest", lambda _: config)
    monkeypatch.setattr(iv, "verify_revision", lambda *a: None)
    monkeypatch.setattr(bm.shutil, "disk_usage", lambda _: NS(free=12*1024**3))
    snapshots, calls, policies = [], [], []
    strict = outcome in ("matched", "unmatched", "too_hot", "warm_mismatch")

    def snapshot(revision, directory):
        snapshots.append(revision)
        directory.mkdir()
        return {}

    monkeypatch.setattr(iv, "snapshot", snapshot)

    def supervise(command, *, cwd, **kwargs):
        spec = json.loads(Path(command[-1]).read_text(encoding="utf-8"))
        variant = spec["variant"]
        calls.append(variant)
        policies.append((kwargs["start_temperature_c"], kwargs["reference_temperature_c"]))
        report = reports[0 if variant == "baseline" else 1]
        initial = 49 if variant == "baseline" else {"unmatched": 46, "too_hot": 51}.get(outcome, 50)
        report["supervision"] = dict(initial_gpu=dict(temperature_c=initial),
                                     start_temperature_c=kwargs["start_temperature_c"],
                                     reference_temperature_c=kwargs["reference_temperature_c"],
                                     stop_reason=None, returncode=0, forced=False)
        report["hashes"] = {key: spec[key] for key in (
            "benchmark_sha256", "telemetry_sha256", "matrix_sha256", "capture_sha256", "runner_sha256")}
        for i, run in enumerate(report["benchmark"]["runs"]):
            run.update(start=1+12*i, end=11+12*i)
        # Even with otherwise complete evidence, an unsuccessful supervisor
        # status must stop the controller before launching the next revision.
        if variant == "baseline" and outcome in ("failed", "thermal_stop"):
            report["status"] = "failed"
            report["supervision"].update(
                stop_reason="immediate_temperature" if outcome == "thermal_stop" else None,
                returncode=0 if outcome == "thermal_stop" else 1, forced=False)
            if outcome == "thermal_stop":
                report["child"] = {"status": "passed"}
        template = trace()[0]
        rows = [dict(template, t=i/2) for i in range(100)]
        if variant == "candidate" and outcome == "warm_mismatch":
            for row in rows:
                row["temperature_c"] += 6
        (Path(cwd)/"telemetry.jsonl").write_text(
            "".join(json.dumps(row)+"\n" for row in rows), encoding="utf-8")
        return report

    telemetry = iv.load_helper(iv.TELEMETRY_PATH, iv.sha_file(iv.TELEMETRY_PATH), "_telemetry_control")
    monkeypatch.setattr(telemetry, "GpuSampler", lambda uuid: object())
    monkeypatch.setattr(telemetry, "supervise", supervise)
    original_load = iv.load_helper
    monkeypatch.setattr(iv, "load_helper", lambda path, *args:
                        telemetry if path == iv.TELEMETRY_PATH else original_load(path, *args))
    args = NS(manifest="stub", benchmark_media=media, case="short", dry_run=False,
              start_temperature_c=50 if strict else None)
    code = bm.controller(iv, args)
    path, = Path(config["scratch"]).glob("stage1d-benchmark-*/summary.json")
    result = json.loads(path.read_text(encoding="utf-8"))
    success = outcome in ("success", "matched")
    early_failure = outcome in ("failed", "thermal_stop")
    assert code == (0 if success else 1)
    assert result["status"] == ("passed" if success else "failed")
    assert calls == (["baseline"] if early_failure else ["baseline", "candidate"])
    assert policies == ([(50, None), (50, 49)] if strict else [(65, None)]*len(calls))
    expected_policy = dict(target_c=50, match_delta_c=2, reference_c=49) if strict else dict(target_c=65, match_delta_c=None)
    assert result["temperature_policy"] == expected_policy
    assert snapshots == [job["revision"] for job in jobs[:len(calls)]]
    assert len(result["children"]) == len(calls)
    if success:
        assert result["comparison"]["status"] == "measured"
        assert "error" not in result
        assert all(run["telemetry"]["samples"] > 1 for child in result["children"]
                   for run in child["benchmark"]["runs"])
    elif early_failure:
        assert "benchmark child stopped/failed" in result["error"]
        assert "comparison" not in result
        child = result["children"][0]
        assert child["status"] == "failed"
        assert child["supervision"]["stop_reason"] == (
            "immediate_temperature" if outcome == "thermal_stop" else None)
        if outcome == "thermal_stop":
            assert child["child"]["status"] == "passed"

    elif outcome == "warm_mismatch":
        assert result["comparison"]["flags"] == ["starting_temperature_difference"]
        assert result["comparison"]["status"] == "review_required"
    else:
        assert "unmatched child starting temperature" in result["error"]
        assert "comparison" not in result

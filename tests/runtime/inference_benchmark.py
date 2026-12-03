"""Stage 1D.3 controlled file-backed FlashDecoder benchmark (Windows, local only)."""
from contextlib import ExitStack, nullcontext
from fractions import Fraction
import json
import math
from pathlib import Path
import re
import shutil
import statistics
import sys
import tempfile
import time
import traceback
from unittest.mock import patch

WORKLOADS = {
    "short": dict(frames=60, width=640, height=480, fps="60", audio=True),
    "lower": dict(frames=898, width=720, height=480, fps="30", audio=False),
    "upper": dict(frames=1993, width=720, height=480, fps="30", audio=False),
    "upper-prefix": dict(frames=898, width=720, height=480, fps="30", audio=False),
}
SHA = re.compile(r"[0-9a-f]{64}")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def load_case(name, manifest):
    key = "lower" if name == "lower-parity" else name
    require(key in WORKLOADS, "unknown benchmark case")
    data = json.loads(Path(manifest).read_text(encoding="utf-8-sig"))
    require(isinstance(data, dict) and key in data, "missing local workload")
    item = data[key]
    require(isinstance(item, dict) and set(item) == {"path", "sha256", "start", "duration"},
            "invalid benchmark media entry")
    require(isinstance(item["path"], str) and Path(item["path"]).is_absolute(), "absolute media path required")
    path = Path(item["path"]).resolve()
    require(path.is_file() and isinstance(item["sha256"], str) and SHA.fullmatch(item["sha256"]), "invalid local source pin")
    require(type(item["start"]) in (int, float) and item["start"] == 0, "initial source window required")
    require(type(item["duration"]) in (int, float) and math.isfinite(item["duration"]), "invalid trim")
    expected = 1 if key == "short" else float(Fraction(898, 30)) if key == "upper-prefix" else 0
    require(item["duration"] == expected, "wrong workload trim")
    if key == "upper-prefix":
        require("upper" in data and data["upper"]["sha256"] == item["sha256"], "prefix must pin same upper source")
    return dict(WORKLOADS[key], **dict(item, path=str(path)), name=name, local=True)


def plan(name, revisions):
    order = ("candidate", "baseline") if name == "upper" else ("baseline", "candidate")
    roles = ["cold", "warm-1", "warm-2", "warm-3"] if name == "short" else (
        ["captured"] if name == "lower-parity" else ["warmup", "measured"])
    return [dict(variant=v, revision=revisions[v], roles=roles) for v in order]


def expected_steps(frames):
    return 1+(max(0, frames-21)+7)//8


def warm_case(c):
    return dict(c, frames=60, duration=float(Fraction(60, 1)/Fraction(c["fps"])))


def check_stop(directory):
    require(not (Path(directory)/"stop.request").exists(), "benchmark stop requested")


def allocator(torch):
    # cudaMallocAsync backend: these values are supplemental, not device-wide VRAM.
    return dict(allocated_bytes=torch.cuda.memory_allocated(), reserved_bytes=torch.cuda.memory_reserved(),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved())


def run_case(iv, matrix, cap, nodes, torch, av, np, folders, spec, directory):
    from comfy_api.latest import InputImpl
    import comfy.model_management as management

    directory = Path(directory)
    c, job = spec["case"], spec["job"]
    path = Path(c["path"])
    require(iv.sha_file(path) == c["sha256"], "source hash mismatch")
    identity, _, _ = matrix.read_source(av, np, c, path, c["start"], c["duration"])
    warm = warm_case(c)
    warm_identity = matrix.read_source(av, np, warm, path, 0, warm["duration"])[0] if "warmup" in job["roles"] else None
    check_stop(directory)
    trace = directory/"events.jsonl"
    events = []
    def mark(name, role=None, **details):
        event = dict(t=time.perf_counter(), event=name, role=role, **details)
        events.append(event)
        with trace.open("a", encoding="utf-8") as out:
            out.write(json.dumps(event, allow_nan=False)+"\n")
        return event["t"]

    original_writer, original_stream, original_decoder = nodes.Writer, nodes.VideoStream, nodes.DecoderStream
    original_prepare = nodes.prepare_block
    original_sync = torch.cuda.synchronize
    original_cancel = management.throw_exception_if_processing_interrupted
    vio = sys.modules[nodes.__package__+".recavsr.video_io"]
    def cancel():
        check_stop(directory)
        return original_cancel()

    results, paths = [], set()
    root = Path(folders.get_temp_directory()).resolve()/"recavsr"
    with torch.inference_mode(), patch.object(management, "throw_exception_if_processing_interrupted", cancel):
        mark("loader_start")
        model = nodes.ReCaVSRLoader.execute(Path(iv.MODEL_FILES[0]).name).result[0]
        loader_end = mark("loader_end")
        require(model.transformer.is_dynamic() and model.decoder.is_dynamic()
                and "int8" in str(model.precision).lower(), "wrong loaded model")
        loader_seconds = loader_end-events[0]["t"]
        for role in job["roles"]:
            cancel()
            config = warm if role == "warmup" else c
            capture = cap.RGB8Capture(config["width"]*4, config["height"]*4, config["frames"]) if role == "captured" else None
            source = warm_identity if role == "warmup" else identity
            activity = dict(encoder=[], streams=0, decoders=0, steps=0, prepared=0, submitted=0)
            times = {}
            stats = []
            def once(name):
                if name not in times:
                    times[name] = time.perf_counter()

            class Writer(original_writer):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    activity["encoder"].append(self.stream.codec_context.name)
                    expected = source["audio"]
                    require((self.audio is None) == (expected is None), "Writer audio inventory mismatch")
                    if expected is not None:
                        samples, rate = self.audio
                        require(rate == expected["rate"] and samples.shape == (expected["channels"], expected["samples"]),
                                "Writer audio geometry mismatch")

                def put(self, frames):
                    cancel()
                    once("first_submit_enter")
                    result = super().put(frames)
                    activity["submitted"] += int(frames.shape[0])
                    once("first_submit_return")
                    times["last_submit_return"] = time.perf_counter()
                    return result

                def finish(self, *args, **kwargs):
                    once("finalize_enter")
                    result = super().finish(*args, **kwargs)
                    times["finalize_return"] = time.perf_counter()
                    return result

                def close(self, *args, **kwargs):
                    once("finalize_enter")
                    result = super().close(*args, **kwargs)
                    times["finalize_return"] = time.perf_counter()
                    return result

            class Stream(original_stream):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    activity["streams"] += 1

                def step(self, *args, **kwargs):
                    cancel()
                    once("first_step_enter")
                    result = super().step(*args, **kwargs)
                    activity["steps"] += 1
                    once("first_step_return")
                    # No added sync, no frame hashing. Sparse allocator observations.
                    if activity["steps"] == 1 or activity["steps"] % 8 == 0:
                        stats.append(dict(t=time.perf_counter(), step=activity["steps"], **allocator(torch)))
                    return result

            class Decoder(original_decoder):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    activity["decoders"] += 1

            def prepare(frames, start, valid, block, size, device):
                cancel()
                activity["prepared"] += valid
                return original_prepare(frames, start, valid, block, size, device)

            def observed_sync(*args, **kwargs):
                result = original_sync(*args, **kwargs)
                if "first_step_return" in times:
                    once("first_post_step_sync")
                return result

            video = InputImpl.VideoFromFile(str(path), start_time=config["start"], duration=config["duration"])
            torch.cuda.reset_peak_memory_stats()
            before = allocator(torch)
            with ExitStack() as stack:
                for attr, obj in (("Writer", Writer), ("VideoStream", Stream), ("DecoderStream", Decoder), ("prepare_block", prepare)):
                    stack.enter_context(patch.object(nodes, attr, obj))
                stack.enter_context(patch.object(torch.cuda, "synchronize", observed_sync))
                stack.enter_context(cap.observe_writer(vio, capture) if capture else nullcontext())
                mark("upscale_start", role)
                start = time.perf_counter()
                output = nodes.ReCaVSRUpscale.execute(model, scale=4, color_fix="none", seed=42,
                    decoder="flashdecoder", kernels="fast", kv_offload=False, encoder="auto", video=video).result[0]
                end = time.perf_counter()
                mark("upscale_end", role)
            after = allocator(torch)
            cancel()
            n = config["frames"]
            require(activity == dict(encoder=["hevc_nvenc"], streams=1, decoders=1,
                                     steps=expected_steps(n), prepared=n, submitted=n), "wrong benchmark activity")
            out = Path(output.get_stream_source()).resolve()
            require(out.parent == root and out.is_file() and out not in paths, "wrong/reused output path")
            paths.add(out)
            require(set(root.glob("*.mp4")) == paths, "unexpected extra output")
            record = dict(role=role, start=start, end=end, seconds=end-start, frames=n, fps=n/(end-start),
                          events={k:v-start for k,v in times.items()}, activity=activity,
                          allocator_before=before, allocator_after=after, allocator_steps=stats,
                          output=str(out), output_bytes=out.stat().st_size)
            validate_timing(record)
            if capture:
                record["capture"] = capture.report()
            results.append(record)
        # Decode/verification deliberately after ALL timed repetitions (not between warm runs).
        for record in results:
            cancel()
            config = warm if record["role"] == "warmup" else c
            source = warm_identity if record["role"] == "warmup" else identity
            record["media"] = matrix.inspect_media(av, np, record["output"], config, source)
        require(iv.sha_file(path) == c["sha256"], "source changed")
    return dict(input=identity, warm_input=warm_identity, loader_seconds=loader_seconds, runs=results)


def validate_timing(run):
    sec = run["seconds"]
    require(math.isfinite(sec) and sec > 0 and abs((run["end"]-run["start"])-sec) < 1e-6,
            "invalid upscale duration")
    names = ("first_step_enter", "first_step_return", "first_post_step_sync", "first_submit_enter", "first_submit_return",
             "last_submit_return", "finalize_enter", "finalize_return")
    values = [run["events"][n] for n in names]
    require(all(math.isfinite(x) for x in values) and 0 <= values[0] and values == sorted(values)
            and values[-1] <= sec, "invalid timing boundaries")


def read_trace(path):
    with Path(path).open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    require(all(math.isfinite(x["t"]) for x in rows) and
            all(a["t"] < b["t"] for a,b in zip(rows, rows[1:])), "invalid telemetry timeline")
    return rows


MEMORY_KEYS = ("gpu_used_mib", "working_set_bytes", "private_bytes", "available_ram_bytes")
METRIC_KEYS = MEMORY_KEYS+("temperature_c", "gpu_util_pct", "encoder_util_pct", "power_w",
                           "sm_mhz", "memory_mhz", "fan_pct")


def summarize_samples(rows, start, end):
    selected = [r for r in rows if start <= r["t"] <= end]
    require(len(selected) >= 2, "insufficient in-window telemetry")
    before = [r for r in rows if r["t"] <= start]
    require(before and start-before[-1]["t"] <= 5, "missing start telemetry")
    gaps = [b["t"]-a["t"] for a,b in zip(selected, selected[1:])]
    require(max([selected[0]["t"]-start, end-selected[-1]["t"], *gaps]) <= 5,
            "incomplete in-window telemetry")
    stats = dict(samples=len(selected), start_temperature_c=before[-1]["temperature_c"],
                 max_gap_seconds=max(gaps), metrics={})
    for key in METRIC_KEYS:
        valid = [r[key] for r in selected if r.get(key) is not None]
        require(key not in MEMORY_KEYS+("temperature_c",) or len(valid) == len(selected),
                "missing required resource telemetry: "+key)
        require(all(math.isfinite(v) and v >= 0 for v in valid), "invalid resource measurement")
        stats["metrics"][key] = dict(samples=len(valid), min=min(valid), max=max(valid),
                                     median=statistics.median(valid)) if valid else None
    # Compare two late windows and fit a descriptive least-squares slope;
    # no automated claim of boundedness or statistical significance.
    for key in MEMORY_KEYS:
        span = end-start
        early = [r[key] for r in selected if start+.5*span <= r["t"] < start+.75*span]
        late = [r[key] for r in selected if r["t"] >= start+.75*span]
        points = [(r["t"]-start, r[key]) for r in selected if r["t"] >= start+.5*span]
        m = stats["metrics"][key]
        m["late_quarter_delta"] = statistics.median(late)-statistics.median(early) if early and late else None
        if len(points) >= 2:
            xbar = statistics.mean(x for x,y in points)
            ybar = statistics.mean(y for x,y in points)
            m["late_slope_per_second"] = sum((x-xbar)*(y-ybar) for x,y in points)/sum((x-xbar)**2 for x,y in points)
        else:
            m["late_slope_per_second"] = None
    return stats


def aggregate(cap, c, jobs, children):
    require(len(children) == len(jobs) == 2, "missing matched results")
    reports = {}
    for job, child in zip(jobs, children):
        require(child["status"] == "passed" and child["variant"] == job["variant"]
                and child["revision"] == job["revision"], "wrong child identity")
        report = child["benchmark"]
        require([r["role"] for r in report["runs"]] == job["roles"], "wrong repetition plan")
        for run in report["runs"]:
            validate_timing(run)
            count = 60 if run["role"] == "warmup" else c["frames"]
            require(run["frames"] == count and run["media"]["frames"] == count
                    and run["media"]["width"] == c["width"]*4 and run["media"]["height"] == c["height"]*4
                    and run["media"]["fps"] == c["fps"] and run["media"]["codec"] == "hevc",
                    "wrong benchmark output media")
            require(run["activity"]["encoder"] == ["hevc_nvenc"] and
                    run["activity"]["prepared"] == run["activity"]["submitted"] == count
                    and run["activity"]["steps"] == expected_steps(count), "wrong benchmark activity")
            require("capture" in run if c["name"] == "lower-parity" else "capture" not in run,
                    "capture configuration mismatch")
            require(run["telemetry"]["samples"] >= 2, "missing telemetry")
        reports[job["variant"]] = report
    a,b = reports["baseline"],reports["candidate"]
    require(a["input"] == b["input"] and a["warm_input"] == b["warm_input"], "unmatched source identity")
    if c["name"] == "lower-parity":
        comparison = cap.compare_captures(a["runs"][0]["capture"], b["runs"][0]["capture"])
        return dict(status="exact" if comparison["exact"] else "mismatch", comparison=comparison)
    paired = [(x,y) for x,y in zip(a["runs"],b["runs"]) if x["role"].startswith("warm-") or x["role"] == "measured"]
    require(paired, "missing measured runs")
    rates = [statistics.median(r["frames"]/r["seconds"] for r in group) for group in zip(*paired)]
    delta = 100*(rates[1]/rates[0]-1)
    starts = [abs(x["telemetry"]["start_temperature_c"]-y["telemetry"]["start_temperature_c"]) for x,y in paired]
    flags = []
    if delta < -5:
        flags.append("throughput_regression")
    if max(starts) > 5:
        flags.append("starting_temperature_difference")
    return dict(status="review_required" if flags else "measured", baseline_fps=rates[0],
                candidate_fps=rates[1], throughput_change_percent=delta,
                matched_start_temperature_deltas_c=starts, flags=flags,
                memory_review_required=True)


def controller(iv, args):
    config = iv.load_manifest(args.manifest)
    c = load_case(args.case, args.benchmark_media)
    jobs = plan(args.case, iv.REVISIONS)
    for job in jobs:
        iv.verify_revision(iv.ROOT, job["revision"])
    iv.verify_revision(config["comfyui"], config["comfyui_revision"])
    require(iv.sha_file(c["path"]) == c["sha256"], "source hash mismatch")
    hashes = {key:iv.sha_file(path) for key,path in (
        ("benchmark_sha256",iv.BENCHMARK_PATH),("telemetry_sha256",iv.TELEMETRY_PATH),
        ("matrix_sha256",iv.MATRIX_PATH),("capture_sha256",iv.CAPTURE_PATH),("runner_sha256",iv.RUNNER))}
    telemetry = iv.load_helper(iv.TELEMETRY_PATH, hashes["telemetry_sha256"], "_recavsr_telemetry")
    selected = getattr(args, "start_temperature_c", None)
    target = telemetry.COOL_TARGET if selected is None else selected
    telemetry.validate_start_policy(target)
    temperature_policy = dict(target_c=target, match_delta_c=(
        None if selected is None else telemetry.CHILD_START_DELTA))
    if args.dry_run:
        print(json.dumps(dict(case=args.case,jobs=jobs,hashes=hashes,
                              temperature_policy=temperature_policy),indent=2))
        return 0
    require(sys.platform == "win32", "native benchmark supervisor requires Windows")
    gpu = telemetry.GpuSampler(config["gpu_uuid"])
    scratch = Path(config["scratch"])
    scratch.mkdir(parents=True,exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="stage1d-benchmark-",dir=scratch))
    print("Local benchmark directory:",run,flush=True)
    summary = dict(status="failed",case=args.case,hashes=hashes,children=[],
                   temperature_policy=temperature_policy)
    reference = None
    try:
        require(shutil.disk_usage(run).free >= 10*1024**3, "less than 10 GiB scratch")
        for job in jobs:
            directory = run/job["variant"]
            directory.mkdir()
            source = directory/"source"
            source_hashes = iv.snapshot(job["revision"],source)
            spec = dict(mode="benchmark",variant=job["variant"],revision=job["revision"],config=config,
                        source=str(source),source_hashes=source_hashes,case=c,job=job,**hashes)
            spec_path = directory/"spec.json"
            iv.write_json(spec_path,spec)
            env = iv.child_env(config,directory)
            for key in ("TEMP","XDG_CACHE_HOME","HF_HOME","TORCH_HOME","CUDA_CACHE_PATH",
                        "TRITON_CACHE_DIR","TORCHINDUCTOR_CACHE_DIR"):
                Path(env[key]).mkdir(parents=True,exist_ok=True)
            child = telemetry.supervise(iv.build_child_command(config,spec_path),env=env,cwd=directory,
                                        timeout=config["timeout_seconds"],gpu=gpu,
                                        start_temperature_c=target, reference_temperature_c=reference)
            summary["children"].append(child)
            iv.write_json(run/"summary.json",summary)
            require(child["status"] == "passed", "benchmark child stopped/failed")
            require(child["hashes"] == hashes, "wrong benchmark helper identity")
            evidence = child["supervision"]
            require(evidence["start_temperature_c"] == target
                    and evidence["reference_temperature_c"] == reference, "wrong child cooldown policy")
            initial = evidence["initial_gpu"]
            require(telemetry.start_matches(initial, target, reference), "unmatched child starting temperature")
            if selected is not None and reference is None:
                reference = initial["temperature_c"]
                summary["temperature_policy"]["reference_c"] = reference
            rows = read_trace(directory/"telemetry.jsonl")
            for record in child["benchmark"]["runs"]:
                record["telemetry"] = summarize_samples(rows,record["start"],record["end"])
            iv.write_json(run/"summary.json",summary)
        cap = iv.load_capture_module(hashes["capture_sha256"])
        summary["comparison"] = aggregate(cap,c,jobs,summary["children"])
        require(summary["comparison"]["status"] in ("measured","exact"), "benchmark comparison requires review")
        summary["status"] = "passed"
    except Exception:
        summary["error"] = traceback.format_exc()
        traceback.print_exc()
    finally:
        iv.write_json(run/"summary.json",summary)
    return 0 if summary["status"] == "passed" else 1

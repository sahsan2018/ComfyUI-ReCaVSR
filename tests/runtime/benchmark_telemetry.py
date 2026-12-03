"""External Windows/NVIDIA benchmark sampling and supervised child stop policy.

No CUDA/Torch imports. Raw telemetry is local-only. Sampled peaks are not
allocator peaks. A stopped child is never a successful benchmark.
"""
import ctypes
from ctypes import wintypes
import json
import math
from pathlib import Path
import shutil
import subprocess
import time

INTERVAL = 0.5
COOL_TARGET = 65
COOL_TIMEOUT = 300
START_DELTA = 5
CHILD_START_DELTA = 2
HOT = 85
HOT_SECONDS = 30
STOP = 88
GRACE = 30
GPU_FIELDS = ("uuid", "temperature.gpu", "memory.used", "utilization.gpu",
              "utilization.encoder", "power.draw", "clocks.sm", "clocks.mem", "fan.speed")
OPTIONAL_FIELDS = ("clocks_event_reasons.hw_thermal_slowdown",
                   "clocks_event_reasons.sw_thermal_slowdown")
NAMES = ("uuid", "temperature_c", "gpu_used_mib", "gpu_util_pct", "encoder_util_pct",
         "power_w", "sm_mhz", "memory_mhz", "fan_pct")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def parse_gpu(line, uuid, fields=GPU_FIELDS):
    parts = [x.strip() for x in line.strip().split(",")]
    require(len(parts) == len(fields) and parts[0].lower() == uuid.lower(), "unexpected GPU sample")
    result = {"uuid": parts[0]}
    for field, name, value in zip(fields[1:], NAMES[1:], parts[1:]):
        if value in ("N/A", "[N/A]", "[Not Supported]", "Not Supported"):
            result[name] = None
        else:
            number = float(value)
            require(math.isfinite(number) and number >= 0, "invalid GPU metric " + field)
            result[name] = number
    require(result["temperature_c"] is not None and result["gpu_used_mib"] is not None,
            "required thermal/memory telemetry missing")
    for field, value in zip(fields[len(GPU_FIELDS):], parts[len(GPU_FIELDS):]):
        lower = value.lower()
        require(lower in ("active", "not active", "n/a", "[n/a]", "[not supported]", "not supported"),
                "unexpected thermal throttle status")
        result[field] = True if lower == "active" else False if lower == "not active" else None
    return result


class GpuSampler:
    def __init__(self, uuid):
        self.exe = shutil.which("nvidia-smi")
        require(self.exe, "nvidia-smi not found")
        self.uuid = uuid
        help_text = subprocess.run([self.exe, "--help-query-gpu"], check=True,
                                   capture_output=True, text=True, timeout=5).stdout
        self.fields = GPU_FIELDS + tuple(f for f in OPTIONAL_FIELDS if f in help_text)
        self.command = [self.exe, "-i", uuid, "--query-gpu="+",".join(self.fields),
                        "--format=csv,noheader,nounits"]

    def __call__(self):
        result = subprocess.run(self.command, check=True, capture_output=True, text=True, timeout=3)
        lines = result.stdout.strip().splitlines()
        require(len(lines) == 1, "expected exactly one physical GPU sample")
        return parse_gpu(lines[0], self.uuid, self.fields)


class WindowsMemory:
    """Query actual child PID via Win32; private commit is not resident memory."""
    def __init__(self, pid):
        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in (
                    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                    "PagefileUsage", "PeakPagefileUsage", "PrivateUsage")]

        class MemoryStatus(ctypes.Structure):
            _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD)] + [
                (name, ctypes.c_ulonglong) for name in (
                    "ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
                    "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual")]

        self.counters, self.status = Counters, MemoryStatus
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.psapi = ctypes.WinDLL("psapi", use_last_error=True)
        self.kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        self.kernel.OpenProcess.restype = wintypes.HANDLE
        self.kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        self.kernel.CloseHandle.restype = wintypes.BOOL
        self.psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        self.psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        self.kernel.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(MemoryStatus)]
        self.kernel.GlobalMemoryStatusEx.restype = wintypes.BOOL
        self.handle = self.kernel.OpenProcess(0x0400 | 0x0010, False, pid)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.kernel.CloseHandle(self.handle)

    def __call__(self):
        c, m = self.counters(), self.status()
        c.cb, m.dwLength = ctypes.sizeof(c), ctypes.sizeof(m)
        if not self.psapi.GetProcessMemoryInfo(self.handle, ctypes.byref(c), c.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        if not self.kernel.GlobalMemoryStatusEx(ctypes.byref(m)):
            raise ctypes.WinError(ctypes.get_last_error())
        return dict(working_set_bytes=c.WorkingSetSize, private_bytes=c.PrivateUsage,
                    available_ram_bytes=m.ullAvailPhys)


class ThermalPolicy:
    def __init__(self):
        self.hot_since = None
        self.last = None
        self.warned = False

    def observe(self, sample, now):
        require(self.last is None or now >= self.last, "nonmonotonic sample time")
        if self.last is not None and now-self.last > 5:
            return "monitoring_gap"
        self.last = now
        temp = sample["temperature_c"]
        require(temp is not None and math.isfinite(temp), "temperature unavailable")
        if temp >= STOP:
            return "immediate_temperature"
        if any(sample.get(k) is True for k in OPTIONAL_FIELDS):
            return "thermal_throttling"
        if temp >= HOT:
            if self.hot_since is None:
                self.hot_since = now
            if not self.warned:
                print("Benchmark thermal warning: >=85 C", flush=True)
                self.warned = True
            if now-self.hot_since >= HOT_SECONDS:
                return "sustained_temperature"
        else:
            self.hot_since = None
        return None


def validate_start_policy(target, reference=None):
    require(type(target) in (int, float) and math.isfinite(target)
            and 0 < target <= COOL_TARGET, "start temperature must be above 0 and at most 65 C")
    if reference is not None:
        require(type(reference) in (int, float) and math.isfinite(reference)
                and 0 <= reference <= target, "invalid reference start temperature")


def start_matches(sample, target, reference=None):
    validate_start_policy(target, reference)
    temp = sample["temperature_c"]
    require(type(temp) in (int, float) and math.isfinite(temp) and temp >= 0,
            "temperature unavailable")
    require(temp < STOP, "GPU already at stop temperature")
    require(not any(sample.get(k) is True for k in OPTIONAL_FIELDS), "GPU thermal throttling")
    return temp <= target and (reference is None or abs(temp-reference) <= CHILD_START_DELTA)


def cool_start(gpu, *, target=COOL_TARGET, reference=None):
    """Passive cooldown only, with an optional two-sided match to the first child."""
    validate_start_policy(target, reference)
    deadline = time.perf_counter()+COOL_TIMEOUT
    while True:
        require(time.perf_counter() < deadline, "cooldown deadline exceeded")
        sample = gpu()
        matched = start_matches(sample, target, reference)
        remaining = deadline-time.perf_counter()
        require(remaining > 0, "cooldown deadline exceeded")
        if matched:
            return sample
        time.sleep(min(2, remaining))


def request_stop(path, reason):
    # Child polls existence; contents are only diagnostic. Directory is invocation-owned.
    Path(path).write_text(reason+"\n", encoding="utf-8")


def read_report(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def supervise(command, *, env, cwd, timeout, gpu, memory_factory=WindowsMemory,
              start_temperature_c=COOL_TARGET, reference_temperature_c=None):
    """Sample external process; always reap child, retain failure reason and logs."""
    directory = Path(cwd)
    initial = cool_start(gpu, target=start_temperature_c, reference=reference_temperature_c)
    stop_path = directory/"stop.request"
    report_path = directory/"report.json"
    policy = ThermalPolicy()
    started = time.perf_counter()
    reason = None
    requested = None
    forced = False
    samples = 0
    with (directory/"child.log").open("wb") as log, (directory/"telemetry.jsonl").open("w", encoding="utf-8") as trace:
        proc = subprocess.Popen(command, env=env, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
        try:
            with memory_factory(proc.pid) as memory:
                while proc.poll() is None:
                    tick = time.perf_counter()
                    if reason is None:
                        try:
                            g = gpu()
                            m = memory()
                            now = time.perf_counter()
                            row = dict(t=now, sample_start=tick, **g, **m)
                            trace.write(json.dumps(row, allow_nan=False)+"\n")
                            trace.flush()
                            samples += 1
                            reason = policy.observe(g, now)
                        except Exception as exc:
                            if proc.poll() is not None:
                                break
                            reason = "monitoring_failure: "+repr(exc)
                        if reason is None and time.perf_counter()-started >= timeout:
                            reason = "deadline"
                        if reason is not None:
                            requested = time.perf_counter()
                            request_stop(stop_path, reason)
                            print("Benchmark stop requested:", reason, flush=True)
                    elif time.perf_counter()-requested >= GRACE:
                        proc.kill()
                        forced = True
                        break
                    time.sleep(max(0, INTERVAL-(time.perf_counter()-tick)))
        except BaseException:
            if proc.poll() is None:
                request_stop(stop_path, "supervisor_failure")
                try:
                    proc.wait(timeout=GRACE)
                except subprocess.TimeoutExpired:
                    proc.kill()
            raise
        finally:
            proc.wait()
    # A child that exits between polls after the deadline is still a failure.
    if reason is None and time.perf_counter()-started >= timeout:
        reason = "deadline"
    child = read_report(report_path)
    evidence = dict(initial_gpu=initial, samples=samples, stop_reason=reason, forced=forced,
                    returncode=proc.returncode, start_temperature_c=start_temperature_c,
                    reference_temperature_c=reference_temperature_c)
    if reason is not None or proc.returncode or child.get("status") != "passed" or not samples:
        return dict(status="failed", supervision=evidence, child=child)
    return dict(child, supervision=evidence)

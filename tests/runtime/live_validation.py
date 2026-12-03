"""Stage 1D.4 isolated live server validation. Run with the existing embedded Python.

Uses actual ComfyUI start_comfyui, prompt queue, websocket and targeted interrupt.
No normal installation edits or private media. Reports and synthetic outputs local.
"""
import argparse
import asyncio
from contextlib import ExitStack
from fractions import Fraction
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import traceback
import uuid

HERE = Path(__file__).resolve().parent
PORT = 8191
HOST = "127.0.0.1"
BASE_URL = f"http://{HOST}:{PORT}"
PACKAGE = "recavsr_candidate"
EMPTY_REGISTRY = dict(active=0, quarantined=0, unacknowledged=0)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


iv = load(HERE/"inference_validation.py", "_live_inference_validation")


def cli(config, base):
    return [str(Path(config["comfyui"])/"main.py"), "--base-directory", str(base),
            "--models-directory", config["models"], "--listen", HOST, "--port", str(PORT),
            "--disable-all-custom-nodes", "--whitelist-custom-nodes", PACKAGE,
            "--offline", "--disable-assets", "--disable-auto-launch", "--cache-none",
            "--use-ck-attention", "--cuda-device", "0", "--cuda-malloc"]


def helper_hashes():
    return {name: iv.sha_file(HERE/name) for name in (
        "live_validation.py", "live_observer.py", "inference_validation.py",
        "inference_matrix.py", "benchmark_telemetry.py")}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def observer_rows(directory, prompt_id):
    path = Path(directory)/"observer.jsonl"
    if not path.exists():
        return []
    # Writer's append may be in flight; ignore only an incomplete final line.
    data = path.read_text(encoding="utf-8")
    return [row for row in (json.loads(line) for line in data.splitlines()[:-1]
            if line) if row["prompt_id"] == prompt_id] if not data.endswith("\n") else [
                row for row in (json.loads(line) for line in data.splitlines() if line)
                if row["prompt_id"] == prompt_id]


def prompt_graph(filename, role, *, transcode=False):
    graph = {
        "1": dict(class_type="LoadVideo", inputs=dict(file=filename)),
        "2": dict(class_type="ReCaVSRLoader", inputs=dict(transformer=Path(iv.MODEL_FILES[0]).name)),
        "3": dict(class_type="ReCaVSRUpscale", inputs=dict(
            model=["2",0], video=["1",0], scale=4.0, seed=42, color_fix="none",
            decoder="flashdecoder", kernels="fast", kv_offload=False, encoder="auto", fps=30.0)),
        "4": dict(class_type="SaveVideo", inputs=dict(video=["3",0], filename_prefix=role+"-auto",
                                                      format="auto", **{"format.codec":"auto"})),
    }
    if transcode:
        graph["5"] = dict(class_type="SaveVideo", inputs=dict(
            video=["3",0], filename_prefix=role+"-h264", format="mp4", **{"format.codec":"h264"}))
    return graph


def terminal(history, messages, prompt_id, interrupted=False):
    """Require both real websocket and persisted history terminal evidence."""
    item = history.get(prompt_id)
    if item is None:
        return False
    status = item["status"]
    relevant = [m for m in messages if m.get("data",{}).get("prompt_id") == prompt_id]
    kinds = [m["type"] for m in relevant]
    recorded = [x[0] for x in status["messages"] if x[1].get("prompt_id") == prompt_id]
    wanted = "execution_interrupted" if interrupted else "execution_success"
    require("execution_error" not in recorded and "execution_error" not in kinds, "execution error")
    require(wanted in recorded and status["completed"] is (not interrupted)
            and status["status_str"] == ("error" if interrupted else "success"), "wrong terminal history")
    other = "execution_success" if interrupted else "execution_interrupted"
    require(other not in kinds and other not in recorded, "contradictory terminal status")
    if wanted not in kinds or not any(m["type"] == "executing" and m["data"].get("node") is None
                                       for m in relevant):
        return False
    if interrupted:
        event = next(m["data"] for m in relevant if m["type"] == wanted)
        require(event["node_id"] == "3" and event["node_type"] == "ReCaVSRUpscale", "wrong interrupted node")
        require(not ({"4","5"} & set(item.get("outputs",{}))), "interrupted prompt published saved output")
    progress = [m["data"] for m in relevant if m["type"] == "progress" and str(m["data"].get("node")) == "3"]
    require((not progress) if interrupted else
            bool(progress) and all(x["max"] == 1 and x["value"] == 1 for x in progress),
            "unexpected file-backed progress")
    return item


def owned_path(root, value):
    p = Path(value).resolve()
    require(p.is_relative_to(Path(root).resolve()) and p.is_file(), "unexpected output path")
    return p


def saved_path(root, item, node, prefix):
    values = item["outputs"][node]["images"]
    require(len(values) == 1, "wrong saved output inventory")
    value = values[0]
    require(value["type"] == "output" and not value["subfolder"], "wrong saved output folder")
    name = value["filename"]
    require(Path(name).name == name and name.startswith(prefix+"_") and name.endswith(".mp4"),
            "wrong saved filename")
    return owned_path(root, Path(root)/name)


def require_settled(row, state):
    require(row["state"] == state and row["acknowledged"] and not row["worker_alive"]
            and row["device_safe"] and row["ledger"] == 0 and not row["transfer"]
            and not row["handle"] and not row["container"] and row["registry"] == EMPTY_REGISTRY
            and row["exists"] is (state == "FINISHED"), "Writer ownership not settled")


def validate_observation(rows, count, *, interrupted=False, transcode=False):
    opens = [r for r in rows if r["event"] == "writer_open"]
    require(len(opens) == 1 and opens[0]["encoder"] == "hevc_nvenc", "wrong actual Writer")
    path = opens[0]["path"]
    finishes = [r for r in rows if r["event"] == "writer_finish"]
    aborts = [r for r in rows if r["event"] == "writer_abort"]
    gates = [r for r in rows if r["event"] == "interrupt_gate"]
    completions = [r for r in rows if r["event"] == "progress_complete"]
    saves = [r for r in rows if r["event"] == "save_return"]
    enters = [r for r in rows if r["event"] == "save_enter"]
    transcodes = [r for r in rows if r["event"] == "transcode"]
    if interrupted:
        require(len(gates) == 1 and gates[0]["path"] == path
                and 0 < gates[0]["encoded"] <= gates[0]["submitted"] < count,
                "interrupt did not reach actual partial output")
        require(not finishes and not completions and not saves and not enters and not transcodes
                and len(aborts) >= 1, "unexpected interrupted completion")
        for row in aborts:
            require(row["path"] == path, "wrong aborted path")
            require_settled(row, "ABORTED")
        require(not Path(path).exists(), "partial file survived cancellation")
    else:
        require(not aborts and not gates and len(finishes) == len(completions) == 1,
                "wrong successful lifecycle")
        row = finishes[0]
        require_settled(row, "FINISHED")
        require(row["path"] == path and row["submitted"] == row["encoded"] == count
                and completions[0]["frames"] == count, "wrong committed count")
        require(len(enters) == len(saves) == (2 if transcode else 1), "wrong save invocation count")
        require(all(r["source"] == path for r in enters), "Save Video did not use committed VIDEO")
        require(sorted(r["path"] for r in enters) == sorted(r["path"] for r in saves), "missing save return")
        require(len(transcodes) == int(transcode), "wrong actual transcode count")
        if transcode:
            require("h264" in Path(transcodes[0]["path"]).name, "auto output was transcoded")
    return path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def hevc_payload(data, length_size):
    """MP4 HEVC packet: normalize length fields and parameter set placement only.

    All non-VPS/SPS/PPS NAL bytes, including VCL and SEI, remain exact.
    Require at least one coded-picture NAL in the stream, not every packet.
    """
    require(length_size in (1,2,3,4), "invalid HEVC length size")
    pos, hashes, vcl = 0, [], 0
    while pos < len(data):
        require(pos+length_size <= len(data), "truncated HEVC length")
        size = int.from_bytes(data[pos:pos+length_size], "big")
        pos += length_size
        require(size >= 2 and pos+size <= len(data), "truncated HEVC NAL")
        nal = data[pos:pos+size]
        pos += size
        kind = (nal[0] >> 1) & 63
        if kind <= 31:
            vcl += 1
        if kind not in (32,33,34):
            hashes.append(digest(nal))
    return hashes, vcl


def packet_signature(av, path):
    signature = {"video":[], "audio":[]}
    vcl = 0
    with av.open(str(path)) as c:
        video = c.streams.video[0]
        extra = bytes(video.codec_context.extradata or b"")
        require(video.codec_context.name == "hevc" and len(extra) >= 23 and extra[0] == 1,
                "expected MP4 HEVC decoder configuration")
        length_size = (extra[21]&3)+1
        for packet in c.demux():
            kind = packet.stream.type
            if kind not in signature or not packet.size:
                continue
            require(packet.pts is not None and packet.dts is not None and packet.time_base is not None,
                    "missing packet timing")
            if kind == "video":
                payload, coded = hevc_payload(bytes(packet), length_size)
                vcl += coded
                require(payload, "unexpected parameter-only HEVC packet")
            else:
                payload = [digest(bytes(packet))]
            signature[kind].append(dict(payload=payload, pts=str(packet.pts*packet.time_base),
                                        dts=str(packet.dts*packet.time_base),
                                        duration=str(packet.duration*packet.time_base)))
    require(vcl > 0 and signature["video"], "no coded video packets")
    return signature


def decoded_signature(av, np, path, case, codec):
    count, fps = case["frames"], Fraction(case["fps"])
    width, height = case["width"]*4, case["height"]*4
    frames = []
    with av.open(str(path)) as c:
        require(len(c.streams.video) == 1 and len(c.streams.audio) == int(case["audio"]),
                "wrong decoded stream inventory")
        stream = c.streams.video[0]
        require(stream.codec_context.name == codec and stream.average_rate == fps
                and (stream.width,stream.height) == (width,height), "wrong decoded video configuration")
        for i, frame in enumerate(c.decode(stream)):
            require(frame.pts is not None and frame.time_base is not None and
                    frame.pts*frame.time_base == Fraction(i,1)/fps, "wrong decoded video PTS")
            rgb = frame.to_ndarray(format="rgb24")
            require(rgb.shape == (height,width,3), "wrong decoded geometry")
            frames.append(digest(rgb.tobytes(order="C")))
    require(len(frames) == count, "wrong decoded count")
    return frames


def verify_saved(av, np, matrix, source, case, intermediate, auto, explicit=None):
    original = matrix.inspect_media(av,np,intermediate,case,source)
    saved = matrix.inspect_media(av,np,auto,case,source)
    require(original == saved, "auto save changed decoded media/audio")
    require(decoded_signature(av,np,intermediate,case,"hevc") == decoded_signature(av,np,auto,case,"hevc"),
            "auto save changed decoded pixels")
    require(packet_signature(av,intermediate) == packet_signature(av,auto), "auto save changed encoded packets")
    if explicit is not None:
        decoded_signature(av,np,explicit,case,"h264")
        if case["audio"]:
            with av.open(str(explicit)) as c:
                a = c.streams.audio[0]
                expected = original["audio"]
                require(int(a.rate) == expected["rate"] and a.codec_context.channels == expected["channels"],
                        "transcode audio geometry changed")
                require(a.start_time is not None and a.duration is not None, "transcode audio timing missing")
                # Transcode is a lossy positive control, not a PCM parity oracle.
                require(abs(a.start_time*a.time_base) <= Fraction(1024,int(a.rate))+a.time_base,
                        "transcode audio start mismatch")
                require(abs(a.duration*a.time_base-Fraction(expected["duration"])) <=
                        Fraction(2048,int(a.rate))+a.time_base, "transcode audio duration mismatch")
                require(sum(f.samples for f in c.decode(a)) > 0, "transcode audio empty")
    return dict(media=original, packet_equivalent=True, decoded_equivalent=True,
                explicit_h264=explicit is not None)


def verify_server_runtime(config, base, main, torch, folders):
    import comfy.memory_management as memory
    import comfy.model_management as management
    import comfy.model_patcher as patcher
    from comfy.ldm.modules import attention
    require(Path(main.__file__).resolve() == Path(config["comfyui"])/"main.py", "wrong main")
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "wrong CUDA count")
    device = management.get_torch_device()
    require(device.type == "cuda" and device.index == 0, "wrong CUDA device")
    gpu = torch.cuda.get_device_properties(device)
    require(str(gpu.uuid).lower().removeprefix("gpu-") == config["gpu_uuid"].lower().removeprefix("gpu-"), "wrong GPU")
    require(torch.cuda.memory.get_allocator_backend() == "cudaMallocAsync" and memory.aimdo_enabled
            and patcher.CoreModelPatcher is patcher.ModelPatcherDynamic
            and attention.optimized_attention is attention.attention_comfy_kitchen_int8, "wrong native runtime")
    require(Path(folders.models_dir).resolve() == Path(config["models"]), "wrong model root")
    for name in ("input","output","temp","user"):
        require(Path(getattr(folders,"get_"+name+"_directory")()).resolve() == base/name,
                "wrong isolated "+name+" directory")
    require([Path(x).resolve() for x in folders.get_folder_paths("custom_nodes")] == [base/"custom_nodes"],
            "unexpected external custom node directory")


def verify_loaded(nodes, snapshot, hashes):
    package = nodes.__package__
    require(Path(nodes.__file__).resolve() == snapshot/"nodes.py", "wrong registered node module")
    for name,module in tuple(sys.modules.items()):
        if name == package or name.startswith(package+"."):
            path = Path(module.__file__).resolve()
            require(path.is_relative_to(snapshot) and path.relative_to(snapshot).as_posix() in hashes
                    and iv.sha_file(path) == hashes[path.relative_to(snapshot).as_posix()],
                    "unverified live package import")
    iv.verify_snapshot(snapshot,hashes)


def bootstrap_main(config, base):
    """Initialize the pinned imported-server path before any Torch import.

    The normal launcher binds cuda_malloc in main only under __main__.
    Reuse the initialized allocator module for main.cuda_malloc_warning;
    do not reload it or run the launcher branch that remaps our GPU UUID.
    """
    sys.path.insert(0,config["comfyui"])
    sys.argv = cli(config,base)
    require("torch" not in sys.modules, "Torch imported too early")
    options = importlib.import_module("comfy.options")
    options.enable_args_parsing()
    require("torch" not in sys.modules, "Torch imported too early")
    cuda_malloc = importlib.import_module("cuda_malloc")
    require("torch" not in sys.modules, "Torch imported too early")
    main = importlib.import_module("main")
    main.cuda_malloc = cuda_malloc
    return main


def server_main(spec_path):
    spec = read_json(spec_path)
    directory = Path(spec_path).resolve().parent
    config = spec["config"]
    base = directory/"base"
    snapshot = base/"custom_nodes"/PACKAGE
    require(spec["helpers"] == helper_hashes(), "live helper changed")
    iv.verify_snapshot(snapshot,spec["source_hashes"])
    main = bootstrap_main(config,base)
    import torch
    import nodes as core
    import folder_paths as folders
    import comfy.model_management as management
    from comfy_api.latest import InputImpl

    verify_server_runtime(config,base,main,torch,folders)
    loop,server,start = main.start_comfyui()
    node = core.NODE_CLASS_MAPPINGS["ReCaVSRUpscale"]
    nodes = sys.modules[node.__module__]
    require(core.NODE_CLASS_MAPPINGS["ReCaVSRLoader"] is nodes.ReCaVSRLoader
            and node is nodes.ReCaVSRUpscale, "wrong node registration")
    verify_loaded(nodes,snapshot,spec["source_hashes"])
    iv.verify_models(config,folders)
    observer = load(HERE/"live_observer.py","_live_observer")
    try:
        with ExitStack() as stack:
            registry = observer.install(nodes,InputImpl.VideoFromFile,management,server,directory,stack)
            iv.write_json(directory/"ready.json",dict(pid=os.getpid(),registry=registry(),helpers=helper_hashes()))
            async def serve():
                task = asyncio.create_task(start())
                try:
                    while not (directory/"shutdown.request").exists():
                        if task.done():
                            await task
                            raise RuntimeError("server exited before shutdown")
                        await asyncio.sleep(.1)
                    require(server.prompt_queue.get_tasks_remaining() == 0, "shutdown with active prompt")
                    require(registry() == EMPTY_REGISTRY, "unsettled ownership at shutdown")
                finally:
                    task.cancel()
                    await asyncio.gather(task,return_exceptions=True)
                    await server.app.shutdown()
                    await server.app.cleanup()
            loop.run_until_complete(serve())
            verify_loaded(nodes,snapshot,spec["source_hashes"])
            require(helper_hashes() == spec["helpers"], "live helper changed")
            iv.verify_models(config,folders)
            iv.write_json(directory/"server-result.json",dict(status="passed",pid=os.getpid(),registry=registry()))
    finally:
        main.app.agent_host.stop()
        server.asset_manager.shutdown()
        pending = asyncio.all_tasks(loop)
        for task in pending:
            task.cancel()
        if pending:
            loop.run_until_complete(asyncio.gather(*pending,return_exceptions=True))
        loop.close()


async def request(session, method, endpoint, payload=None):
    async with session.request(method,BASE_URL+endpoint,json=payload) as response:
        require(response.status == 200, f"HTTP {response.status}: {endpoint}")
        if endpoint == "/interrupt":
            return None
        return await response.json()


async def idle(session):
    q = await request(session,"GET","/queue")
    return not q["queue_running"] and not q["queue_pending"]


async def run_prompt(session, ws, directory, graph, state, *, interrupted=False):
    require(await idle(session), "queue not empty")
    if interrupted:
        (directory/"arm-interrupt").touch(exist_ok=False)
    response = await request(session,"POST","/prompt",dict(prompt=graph,client_id=state["client_id"]))
    require(not response.get("node_errors") and response.get("prompt_id"), "prompt rejected")
    prompt_id = state["active"] = response["prompt_id"]
    messages, sent = [], False
    try:
        while True:
            try:
                message = await ws.receive(timeout=.15)
            except asyncio.TimeoutError:
                message = None
            if message is not None:
                import aiohttp
                require(message.type in (aiohttp.WSMsgType.TEXT,aiohttp.WSMsgType.BINARY),
                        "live websocket disconnected")
                if message.type == aiohttp.WSMsgType.TEXT:
                    messages.append(json.loads(message.data))
            if interrupted and not sent and any(r["event"] == "interrupt_gate"
                                                 for r in observer_rows(directory,prompt_id)):
                q = await request(session,"GET","/queue")
                require(any(x[1] == prompt_id for x in q["queue_running"]), "target prompt not running")
                await request(session,"POST","/interrupt",dict(prompt_id=prompt_id))
                sent = True
            history = await request(session,"GET","/history/"+prompt_id)
            item = terminal(history,messages,prompt_id,interrupted)
            if item is not False:
                require(not interrupted or sent, "no real targeted interrupt")
                require(await idle(session), "queue not idle after terminal event")
                iv.write_json(directory/(prompt_id+".json"),dict(history=history,messages=messages,
                                                                  targeted_interrupt=sent))
                state["active"] = None
                return prompt_id,item
    finally:
        if interrupted:
            (directory/"arm-interrupt").unlink(missing_ok=True)


async def suite(session, proc, directory, config, fixtures, state, summary):
    base = directory/"base"
    while True:
        require(proc.poll() is None, "server exited during startup")
        ready = directory/"ready.json"
        if ready.is_file():
            require(read_json(ready)["pid"] == proc.pid and read_json(ready)["helpers"] == helper_hashes(),
                    "wrong ready identity")
            try:
                await request(session,"GET","/system_stats")
                break
            except (OSError,asyncio.TimeoutError):
                pass
        await asyncio.sleep(.25)
    info = await request(session,"GET","/object_info")
    require({"LoadVideo","ReCaVSRLoader","ReCaVSRUpscale","SaveVideo"} <= set(info),
            "node discovery failed")
    require(await idle(session), "server started with pending prompts")
    import av
    import numpy as np
    matrix = iv.load_matrix_module(iv.sha_file(iv.MATRIX_PATH))
    async with session.ws_connect(BASE_URL+"/ws",params={"clientId":state["client_id"]}) as ws:
        for role,transcode,interrupted in (("success",True,False),("cancel",False,True),("recovery",False,False)):
            case,source,filename = fixtures[role]
            before_temp = set((base/"temp"/"recavsr").glob("*.mp4"))
            before_saved = set((base/"output").rglob("*.mp4"))
            prompt_id,item = await run_prompt(session,ws,directory,prompt_graph(filename,role,transcode=transcode),
                                              state,interrupted=interrupted)
            rows = observer_rows(directory,prompt_id)
            raw = validate_observation(rows,case["frames"],interrupted=interrupted,transcode=transcode)
            if interrupted:
                require(set((base/"temp"/"recavsr").glob("*.mp4")) == before_temp
                        and set((base/"output").rglob("*.mp4")) == before_saved, "interrupted output inventory changed")
                result = dict(interrupted=True,partial_removed=True)
            else:
                intermediate = owned_path(base/"temp"/"recavsr",raw)
                auto = saved_path(base/"output",item,"4",role+"-auto")
                explicit = saved_path(base/"output",item,"5",role+"-h264") if transcode else None
                require(set((base/"temp"/"recavsr").glob("*.mp4"))-before_temp == {intermediate},
                        "unexpected intermediate inventory")
                require(set((base/"output").rglob("*.mp4"))-before_saved ==
                        ({auto,explicit} if transcode else {auto}), "unexpected saved inventory")
                result = await asyncio.to_thread(verify_saved,av,np,matrix,source,case,intermediate,auto,explicit)
            summary["cases"].append(dict(role=role,prompt_id=prompt_id,result=result))
            iv.write_json(directory/"summary.json",summary)
            require(proc.poll() is None, "server exited between prompts")


async def monitor(proc, directory, gpu, telemetry):
    policy = telemetry.ThermalPolicy()
    with telemetry.WindowsMemory(proc.pid) as memory, (directory/"telemetry.jsonl").open("w",encoding="utf-8") as trace:
        while proc.poll() is None:
            start = time.perf_counter()
            try:
                g = await asyncio.to_thread(gpu)
                m = memory()
            except Exception:
                if proc.poll() is not None:
                    return
                raise
            now = time.perf_counter()
            trace.write(json.dumps(dict(t=now,sample_start=start,**g,**m),allow_nan=False)+"\n")
            trace.flush()
            reason = policy.observe(g,now)
            require(reason is None, "live monitoring stop: "+str(reason))
            await asyncio.sleep(max(0,telemetry.INTERVAL-(time.perf_counter()-start)))


async def stop_server(session, proc, directory, state, grace):
    """Only targeted cancellation of our own active prompt. No global reset."""
    deadline = time.perf_counter()+grace
    if proc.poll() is None and state["active"] is not None:
        try:
            await request(session,"POST","/interrupt",dict(prompt_id=state["active"]))
        except Exception:
            pass
    while proc.poll() is None and time.perf_counter() < deadline:
        try:
            if await idle(session):
                (directory/"shutdown.request").touch(exist_ok=True)
                break
        except Exception:
            pass
        await asyncio.sleep(.2)
    while proc.poll() is None and time.perf_counter() < deadline:
        await asyncio.sleep(.2)
    if proc.poll() is None:
        proc.kill()
        await asyncio.to_thread(proc.wait)
        return False
    return proc.returncode == 0 and (directory/"server-result.json").is_file()


async def supervise(config,directory,fixtures,summary,telemetry,command,env,gpu):
    import aiohttp
    state = dict(client_id=uuid.uuid4().hex,active=None)
    with (directory/"server.log").open("wb") as log:
        proc = subprocess.Popen(command,env=env,cwd=directory,stdout=log,stderr=subprocess.STDOUT)
        summary["server_pid"] = proc.pid
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5),trust_env=False) as session:
                work = asyncio.create_task(suite(session,proc,directory,config,fixtures,state,summary))
                watch = asyncio.create_task(monitor(proc,directory,gpu,telemetry))
                try:
                    done,_ = await asyncio.wait((work,watch),timeout=config["timeout_seconds"],
                                                return_when=asyncio.FIRST_COMPLETED)
                    require(done,"live validation deadline")
                    if watch in done:
                        await watch
                        raise RuntimeError("monitor exited before suite")
                    await work
                finally:
                    work.cancel()
                    await asyncio.gather(work,return_exceptions=True)
                    clean = await stop_server(session,proc,directory,state,telemetry.GRACE)
                    if not watch.done():
                        watch.cancel()
                    monitor_result, = await asyncio.gather(watch,return_exceptions=True)
                    summary["clean_shutdown"] = clean
                    if isinstance(monitor_result,Exception):
                        summary["monitor_error"] = repr(monitor_result)
                    require(clean,"server did not shut down cleanly")
                    require("monitor_error" not in summary,"monitoring failed")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        require(read_json(directory/"server-result.json") ==
                dict(status="passed",pid=proc.pid,registry=EMPTY_REGISTRY),"wrong server shutdown evidence")
    require(not await asyncio.to_thread(port_open),"live port still listening")


def port_open():
    with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as s:
        s.settimeout(.5)
        return s.connect_ex((HOST,PORT)) == 0


def controller(args):
    config = iv.load_manifest(args.manifest)
    require(iv.git(config["comfyui"],"rev-parse","HEAD") == config["comfyui_revision"],"wrong installed revision")
    iv.verify_revision(iv.ROOT,iv.REVISIONS["candidate"])
    for name in iv.MODEL_FILES:
        require(iv.sha_file(Path(config["models"])/name) == config["model_hashes"][name],"model hash mismatch")
    if args.dry_run:
        print(json.dumps(dict(revision=iv.REVISIONS["candidate"],host=HOST,port=PORT,
                              roles=["success","cancel","recovery"],helpers=helper_hashes()),indent=2))
        return 0
    require(sys.platform == "win32" and Path(sys.executable).resolve() == Path(config["python"]),
            "run with pinned Windows embedded interpreter")
    require(args.server_stopped,"explicit regular-server-stopped confirmation required")
    require(not port_open(),"live port occupied")
    telemetry = iv.load_helper(iv.TELEMETRY_PATH,iv.sha_file(iv.TELEMETRY_PATH),"_live_telemetry")
    gpu = telemetry.GpuSampler(config["gpu_uuid"])
    scratch = Path(config["scratch"])
    scratch.mkdir(parents=True,exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="stage1d-live-",dir=scratch))
    print("Local live validation directory:",directory,flush=True)
    summary = dict(status="failed",revision=iv.REVISIONS["candidate"],helpers=helper_hashes(),cases=[])
    try:
        require(shutil.disk_usage(directory).free >= 10*1024**3,"insufficient scratch space")
        base = directory/"base"
        for name in ("input","output","temp","user","custom_nodes","previews"):
            (base/name).mkdir(parents=True)
        snapshot = base/"custom_nodes"/PACKAGE
        hashes = iv.snapshot(iv.REVISIONS["candidate"],snapshot)
        import av
        import numpy as np
        matrix = iv.load_matrix_module(iv.sha_file(iv.MATRIX_PATH))
        fixtures = {}
        for role,count,audio in (("success",30,True),("cancel",60,False),("recovery",1,False)):
            case = matrix.case("live",count,audio=audio)
            filename = role+".mkv"
            path = base/"input"/filename
            start,duration = matrix.write_fixture(av,np,case,path)
            source,_,_ = matrix.read_source(av,np,case,path,start,duration)
            fixtures[role] = (case,source,filename)
        env = iv.child_env(config,directory)
        for key in ("TEMP","XDG_CACHE_HOME","HF_HOME","TORCH_HOME","CUDA_CACHE_PATH","TRITON_CACHE_DIR","TORCHINDUCTOR_CACHE_DIR"):
            Path(env[key]).mkdir(parents=True,exist_ok=True)
        spec = directory/"spec.json"
        iv.write_json(spec,dict(config=config,source_hashes=hashes,helpers=helper_hashes()))
        summary["initial_gpu"] = telemetry.cool_start(gpu,target=50)
        command = [config["python"],"-I","-B",str(Path(__file__).resolve()),"_server",str(spec)]
        asyncio.run(supervise(config,directory,fixtures,summary,telemetry,command,env,gpu))
        iv.verify_snapshot(snapshot,hashes)
        require(helper_hashes() == summary["helpers"],"live helper changed")
        require([r["role"] for r in summary["cases"]] == ["success","cancel","recovery"],"incomplete live cases")
        summary["status"] = "passed"
    except Exception:
        summary["error"] = traceback.format_exc()
        traceback.print_exc()
    finally:
        iv.write_json(directory/"summary.json",summary)
    return 0 if summary["status"] == "passed" else 1


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode",required=True)
    live = sub.add_parser("live")
    live.add_argument("--manifest",type=Path,required=True)
    live.add_argument("--dry-run",action="store_true")
    live.add_argument("--server-stopped",action="store_true")
    server = sub.add_parser("_server")
    server.add_argument("spec",type=Path)
    args = parser.parse_args()
    if args.mode == "_server":
        server_main(args.spec)
        return 0
    return controller(args)


if __name__ == "__main__":
    raise SystemExit(main())

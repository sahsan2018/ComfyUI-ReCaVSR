"""CPU-only live validation gates and actual media-signature regression."""
import importlib.util
from pathlib import Path

import av
import numpy as np
import pytest

PATH = Path(__file__).resolve().parents[1]/"runtime/live_validation.py"
spec = importlib.util.spec_from_file_location("live_test",PATH)
lv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lv)


def test_launch_and_prompt_plan(tmp_path):
    args = lv.cli(dict(comfyui=str(tmp_path),models=str(tmp_path/"models")),tmp_path/"isolated")
    assert args[args.index("--listen")+1] == "127.0.0.1"
    assert args[args.index("--port")+1] == "8191"
    assert args[args.index("--whitelist-custom-nodes")+1] == lv.PACKAGE
    assert "--offline" in args and "--disable-assets" in args and "--cache-none" in args
    graph = lv.prompt_graph("synthetic.mkv","success",transcode=True)
    assert graph["3"]["inputs"]["video"] == ["1",0]
    assert graph["4"]["inputs"]["video"] == graph["5"]["inputs"]["video"] == ["3",0]
    assert graph["4"]["inputs"]["format.codec"] == "auto"
    assert graph["5"]["inputs"]["format.codec"] == "h264"


def evidence(interrupted):
    pid = "target"
    event = "execution_interrupted" if interrupted else "execution_success"
    data = dict(prompt_id=pid,node_id="3",node_type="ReCaVSRUpscale")
    messages = [dict(type=event,data=data),dict(type="executing",data=dict(prompt_id=pid,node=None))]
    if not interrupted:
        messages.insert(0,dict(type="progress",data=dict(prompt_id=pid,node="3",value=1,max=1)))
    history = {pid:dict(status=dict(status_str="error" if interrupted else "success",
                                   completed=not interrupted,messages=[[event,data]]),outputs={})}
    return pid,history,messages


@pytest.mark.parametrize("interrupted",[False,True])
def test_terminal_requires_target_history_and_ws(interrupted):
    pid,h,m = evidence(interrupted)
    assert lv.terminal(h,m,pid,interrupted) == h[pid]
    assert lv.terminal({},m,pid,interrupted) is False
    other = [dict(x,data=dict(x["data"],prompt_id="other")) for x in m]
    assert lv.terminal(h,other,pid,interrupted) is False
    assert lv.terminal(h,m[:-1],pid,interrupted) is False


@pytest.mark.parametrize("fault",["wrong_node","saved","success","progress"])
def test_reject_bad_cancel(fault):
    pid,h,m = evidence(True)
    if fault == "wrong_node":
        m[0]["data"]["node_id"] = "4"
    elif fault == "saved":
        h[pid]["outputs"]["4"] = {}
    elif fault == "success":
        h[pid]["status"]["messages"].append(["execution_success",{"prompt_id":pid}])
    else:
        m.append(dict(type="progress",data=dict(prompt_id=pid,node="3",value=1,max=1)))
    with pytest.raises(RuntimeError):
        lv.terminal(h,m,pid,True)


def ownership(state,path,count):
    return dict(event="writer_finish" if state == "FINISHED" else "writer_abort",path=str(path),
                state=state,submitted=count,encoded=count,acknowledged=True,worker_alive=False,
                device_safe=True,ledger=0,transfer=False,handle=False,container=False,
                registry=dict(lv.EMPTY_REGISTRY),exists=state=="FINISHED")


def cancel_rows(path):
    return [dict(event="writer_open",path=str(path),encoder="hevc_nvenc"),
            dict(event="interrupt_gate",path=str(path),submitted=21,encoded=8),
            ownership("ABORTED",path,21)]


def test_cancel_observation(tmp_path):
    path = tmp_path/"partial.mp4"
    rows = cancel_rows(path)
    assert lv.validate_observation(rows,60,interrupted=True) == str(path)


@pytest.mark.parametrize("fault",["quarantine","worker","ledger","partial","no_gate","completion"])
def test_reject_unsettled_cancel(tmp_path,fault):
    path = tmp_path/"partial.mp4"
    rows = cancel_rows(path)
    if fault == "quarantine":
        rows[-1]["registry"]["quarantined"] = 1
    elif fault == "worker":
        rows[-1]["worker_alive"] = True
    elif fault == "ledger":
        rows[-1]["ledger"] = 1
    elif fault == "partial":
        path.touch()
    elif fault == "no_gate":
        del rows[1]
    else:
        rows.append(dict(event="progress_complete",frames=60))
    with pytest.raises(RuntimeError):
        lv.validate_observation(rows,60,interrupted=True)


def test_success_observation_and_actual_transcode_route(tmp_path):
    p = tmp_path/"intermediate.mp4"
    auto,explicit = [str(tmp_path/n) for n in ("success-auto_00001_.mp4","success-h264_00001_.mp4")]
    rows = [dict(event="writer_open",path=str(p),encoder="hevc_nvenc"),
            ownership("FINISHED",p,30),dict(event="progress_complete",frames=30)]
    for path in (auto,explicit):
        rows.extend([dict(event="save_enter",source=str(p),path=path),dict(event="save_return",path=path)])
    rows.append(dict(event="transcode",path=explicit))
    assert lv.validate_observation(rows,30,transcode=True) == str(p)
    rows[-1]["path"] = auto
    with pytest.raises(RuntimeError,match="auto output"):
        lv.validate_observation(rows,30,transcode=True)


def packet(nals,length=4):
    return b"".join(len(n).to_bytes(length,"big")+n for n in nals)


def test_hevc_normalization():
    vps,sps,pps = [bytes((kind*2,1,2,3)) for kind in (32,33,34)]
    coded,sei = b"\x02\x01abc",b"\x4e\x01xyz"
    a = lv.hevc_payload(packet([vps,sps,pps,sei,coded]),4)
    b = lv.hevc_payload(packet([sei,coded],2),2)
    assert a == b and a[1] == 1
    assert lv.hevc_payload(packet([sei,coded+b"x"]),4) != a
    with pytest.raises(RuntimeError,match="truncated"):
        lv.hevc_payload(packet([coded])[:-1],4)


def test_actual_hevc_packet_remux_and_decode(tmp_path):
    source = tmp_path/"source.mp4"
    saved = tmp_path/"remux.mp4"
    c = dict(frames=5,width=16,height=16,fps="30",audio=False)
    with av.open(str(source),"w") as out:
        stream = out.add_stream("libx265",rate=30,
                                options={"preset":"ultrafast","x265-params":"pools=none:frame-threads=1:log-level=error"})
        stream.width,stream.height,stream.pix_fmt = 64,64,"yuv420p"
        for i in range(5):
            frame = av.VideoFrame.from_ndarray(np.full((64,64,3),i*20,dtype=np.uint8),format="rgb24")
            frame.pts,frame.time_base = i,lv.Fraction(1,30)
            out.mux(stream.encode(frame))
        out.mux(stream.encode())
    with av.open(str(source)) as inp,av.open(str(saved),"w") as out:
        stream = out.add_stream_from_template(inp.streams.video[0],opaque=True)
        for p in inp.demux(video=0):
            if p.dts is not None:
                p.stream = stream
                out.mux(p)
    assert lv.packet_signature(av,source) == lv.packet_signature(av,saved)
    assert lv.decoded_signature(av,np,source,c,"hevc") == lv.decoded_signature(av,np,saved,c,"hevc")
    with pytest.raises(RuntimeError,match="video configuration"):
        lv.decoded_signature(av,np,saved,c,"h264")


def test_saved_path_rejects_wrong_inventory(tmp_path):
    path = tmp_path/"success-auto_00001_.mp4"
    path.touch()
    item = dict(outputs={"4":dict(images=[dict(filename=path.name,subfolder="",type="output")])})
    assert lv.saved_path(tmp_path,item,"4","success-auto") == path
    item["outputs"]["4"]["images"][0]["type"] = "temp"
    with pytest.raises(RuntimeError,match="folder"):
        lv.saved_path(tmp_path,item,"4","success-auto")


@pytest.mark.parametrize("outcome",["interrupted","wrong_target","http_only"])
def test_run_prompt_targets_actual_running_id(tmp_path,monkeypatch,outcome):
    """Exercise real prompt orchestration with controlled transport, not just reports."""
    import asyncio
    import json
    import sys
    from types import SimpleNamespace as NS

    pid,h,m = evidence(True)
    if outcome == "http_only":
        _,h,m = evidence(False)
    queue_calls, interrupts = [], []
    state = dict(client_id="client",active=None)
    monkeypatch.setitem(sys.modules,"aiohttp",NS(WSMsgType=NS(TEXT=1,BINARY=2)))

    async def request(session,method,endpoint,payload=None):
        if endpoint == "/queue":
            queue_calls.append(1)
            running = [[0,"other" if outcome == "wrong_target" else pid]] if len(queue_calls)==2 else []
            return dict(queue_running=running,queue_pending=[])
        if endpoint == "/prompt":
            assert method == "POST" and payload["client_id"] == "client"
            assert (tmp_path/"arm-interrupt").is_file()
            return dict(prompt_id=pid,node_errors={})
        if endpoint == "/interrupt":
            assert method == "POST" and payload == {"prompt_id":pid}
            interrupts.append(payload)
            return None
        assert endpoint == "/history/"+pid
        return h

    async def receive(timeout):
        row = m.pop(0)
        return NS(type=1,data=json.dumps(row))

    def observed(directory,prompt_id):
        assert prompt_id == pid
        return [dict(event="interrupt_gate")]

    monkeypatch.setattr(lv,"request",request)
    monkeypatch.setattr(lv,"observer_rows",observed)
    operation = lv.run_prompt(object(),NS(receive=receive),tmp_path,
                              lv.prompt_graph("cancel.mkv","cancel"),state,interrupted=True)
    if outcome == "interrupted":
        result,item = asyncio.run(operation)
        assert result == pid and item == h[pid] and state["active"] is None
        assert interrupts == [{"prompt_id":pid}]
        assert lv.read_json(tmp_path/(pid+".json"))["targeted_interrupt"]
    else:
        with pytest.raises(RuntimeError,match="target prompt not running" if outcome=="wrong_target"
                           else "wrong terminal history"):
            asyncio.run(operation)
        assert interrupts == ([] if outcome=="wrong_target" else [{"prompt_id":pid}])
        assert not (tmp_path/(pid+".json")).exists()
        assert state["active"] == pid
    assert not (tmp_path/"arm-interrupt").exists()


@pytest.mark.parametrize("can_settle",[True,False])
def test_stop_server_requires_idle_and_classifies_forced_exit(tmp_path,monkeypatch,can_settle):
    import asyncio
    from types import SimpleNamespace as NS

    clock = [0.]
    monkeypatch.setattr(lv,"time",NS(perf_counter=lambda:clock[0]))
    async def sleep(seconds):
        clock[0] += seconds
    monkeypatch.setattr(lv.asyncio,"sleep",sleep)
    interrupts = []

    async def request(session,method,endpoint,payload=None):
        assert method == "POST" and endpoint == "/interrupt"
        interrupts.append(payload)

    async def idle(session):
        return can_settle

    class Process:
        returncode = None
        killed = False
        def poll(self):
            if (tmp_path/"shutdown.request").exists() and can_settle:
                self.returncode = 0
                (tmp_path/"server-result.json").write_text("{}")
            return self.returncode
        def kill(self):
            self.killed = True
            self.returncode = 1
        def wait(self):
            return self.returncode

    proc = Process()
    monkeypatch.setattr(lv,"request",request)
    monkeypatch.setattr(lv,"idle",idle)
    result = asyncio.run(lv.stop_server(object(),proc,tmp_path,dict(active="target"),.5))
    assert result is can_settle
    assert interrupts == [{"prompt_id":"target"}]
    assert (tmp_path/"shutdown.request").exists() is can_settle
    assert proc.killed is (not can_settle)


@pytest.mark.parametrize("early_torch", [None, "before", "options", "allocator"])
def test_server_main_bootstrap_boundary(tmp_path, monkeypatch, early_torch):
    """Real runner entry/bootstrap; controlled installed modules, no GPU/server."""
    import sys
    from types import ModuleType, SimpleNamespace as NS

    config = dict(comfyui=str(tmp_path/"comfy"), models=str(tmp_path/"models"))
    spec_path = tmp_path/"spec.json"
    lv.iv.write_json(spec_path, dict(config=config, helpers=lv.helper_hashes(),
                                    source_hashes={}))
    monkeypatch.setattr(lv.iv, "verify_snapshot", lambda *a: None)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    torch = ModuleType("torch")
    calls = []

    class StartupReached(Exception):
        pass

    allocator = ModuleType("cuda_malloc")
    allocator.blacklist = {"controlled GPU"}
    main = ModuleType("main")
    # A function defined in the imported module has its own globals. Merely
    # importing the allocator in the runner cannot satisfy this lookup.
    main.__dict__.update(expected_allocator=allocator, reached=StartupReached, calls=calls)
    exec(
        "def start_comfyui():\n"
        "    calls.append('start')\n"
        "    assert cuda_malloc is expected_allocator\n"
        "    assert 'controlled GPU' in cuda_malloc.blacklist\n"
        "    raise reached()\n",
        main.__dict__,
    )
    assert "cuda_malloc" not in main.__dict__

    def enable_args():
        calls.append("enable_args")
        assert sys.argv == lv.cli(config, tmp_path/"base")
        assert sys.path[0] == config["comfyui"]
        if early_torch == "options":
            monkeypatch.setitem(sys.modules, "torch", torch)

    options = NS(enable_args_parsing=enable_args)

    def import_module(name):
        calls.append(name)
        assert "torch" not in sys.modules, "unexpected Torch import before main"
        if name == "comfy.options":
            return options
        if name == "cuda_malloc":
            if early_torch == "allocator":
                monkeypatch.setitem(sys.modules, "torch", torch)
            return allocator
        assert name == "main"
        # The real main imports Torch after allocator configuration.
        monkeypatch.setitem(sys.modules, "torch", torch)
        return main

    monkeypatch.setattr(lv, "importlib", NS(import_module=import_module))
    comfy = ModuleType("comfy")
    comfy.__path__ = []
    management = ModuleType("comfy.model_management")
    comfy.model_management = management
    api = ModuleType("comfy_api")
    api.__path__ = []
    latest = ModuleType("comfy_api.latest")
    latest.InputImpl = NS()
    api.latest = latest
    folders = ModuleType("folder_paths")
    for name, module in (
        ("comfy", comfy), ("comfy.model_management", management),
        ("comfy_api", api), ("comfy_api.latest", latest),
        ("nodes", ModuleType("nodes")), ("folder_paths", folders),
    ):
        monkeypatch.setitem(sys.modules, name, module)

    def verify_runtime(actual_config, base, actual_main, actual_torch, actual_folders):
        calls.append("verify_runtime")
        assert actual_config == config and base == tmp_path/"base"
        assert actual_main is main and actual_torch is torch and actual_folders is folders

    monkeypatch.setattr(lv, "verify_server_runtime", verify_runtime)
    if early_torch == "before":
        monkeypatch.setitem(sys.modules, "torch", torch)

    if early_torch is None:
        with pytest.raises(StartupReached):
            lv.server_main(spec_path)
        assert calls == ["comfy.options", "enable_args", "cuda_malloc",
                         "main", "verify_runtime", "start"]
        assert main.cuda_malloc is allocator
    else:
        with pytest.raises(RuntimeError, match="Torch imported too early"):
            lv.server_main(spec_path)
        assert calls == {
            "before": [],
            "options": ["comfy.options", "enable_args"],
            "allocator": ["comfy.options", "enable_args", "cuda_malloc"],
        }[early_torch]
        assert "cuda_malloc" not in main.__dict__
    assert not (tmp_path/"ready.json").exists()

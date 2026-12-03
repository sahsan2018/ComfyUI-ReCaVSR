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

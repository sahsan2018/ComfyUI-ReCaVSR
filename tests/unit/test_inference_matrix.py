"""CPU checks of Stage 1D.2B case planning, source/media and oracle enforcement."""
from contextlib import ExitStack
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pytest

PATH = Path(__file__).resolve().parents[1]/"runtime/inference_validation.py"
spec = importlib.util.spec_from_file_location("matrix_runner_test", PATH)
iv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(iv)
mx = iv.load_matrix_module(iv.sha_file(iv.MATRIX_PATH))
cap = iv.load_capture_module(iv.sha_file(iv.CAPTURE_PATH))


def test_case_plan():
    assert len(mx.CASES) == 22
    for n, expected in [(20, 1), (21, 1), (22, 2), (29, 2), (30, 3), (601, 74)]:
        assert mx.steps_for(n) == expected
    for name, c in mx.CASES.items():
        jobs = mx.jobs_for(c, iv.REVISIONS)
        if name.startswith("vae-replay"):
            assert [(j["variant"], j["representation"]) for j in jobs] == [
                ("candidate", "image"), ("candidate", "file")]
        elif name == "local-eof":
            assert len(jobs) == 1 and jobs[0]["variant"] == "candidate"
        else:
            assert [j["variant"] for j in jobs] == ["baseline", "candidate"]


@pytest.mark.parametrize("name,local,vae", [
    ("unknown", None, None), ("local-pair", None, None), ("vae-tiled", None, None),
    ("boundary-20", None, "a"*64), ("vae-tiled", None, "bad"),
])
def test_case_rejections(name, local, vae):
    with pytest.raises(RuntimeError):
        mx.load_case(name, local, vae)


def test_local_manifest_and_untrimmed_eof(tmp_path):
    source = tmp_path/"synthetic.bin"
    source.write_bytes(b"not real media")
    entry = dict(path=str(source), sha256=iv.sha_file(source), width=320, height=240, fps="30",
                 start=0, duration=0, audio=False)
    path = tmp_path/"local.json"
    path.write_text(json.dumps({"local-eof": entry}), encoding="utf-8")
    c = mx.load_case("local-eof", path)
    assert c["frames"] == 601 and c["path"] == str(source)
    entry["duration"] = 1
    path.write_text(json.dumps({"local-eof": entry}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="untrimmed"):
        mx.load_case("local-eof", path)


@pytest.mark.parametrize("name", ["boundary-22", "components-30", "trim-adain", "vae-short-wavelet"])
def test_fixture_pixels_pts_and_audio(tmp_path, name):
    c = dict(mx.CASES[name], width=16, height=16)
    path = tmp_path/"fixture.mkv"
    start, duration = mx.write_fixture(av, np, c, path)
    identity, frames, audio = mx.read_source(av, np, c, path, start, duration, retain=True)
    first = 6 if c["trim"] else 0
    assert [tuple(f[0, 0]) for f in frames] == [
        (7*i%256, 13*i%256, 19*i%256) for i in range(first, first+c["frames"])]
    assert len(set(identity["frame_sha256"])) == c["frames"]
    if c["audio"]:
        expected_samples = 60000 if c["trim"] else 48048
        expected = mx.waveform(np, int(start*48000)+expected_samples)[:, int(start*48000):]
        assert audio[1] == 48000 and np.array_equal(audio[0], expected)
        assert identity["audio"]["samples"] == expected_samples
    else:
        assert audio is None
    assert mx.read_source(av, np, c, path, start, duration)[1] == []


def activity(c):
    shape = [1, 48, mx.steps_for(c["frames"])*2+4, 32, 40]
    tiles = [[1, 48, shape[2], 16, 16]]*6 if c["tiled"] else [shape]
    return dict(encoder=["hevc_nvenc"], streams=1, steps=mx.steps_for(c["frames"]),
                decoders=int(c["decoder"] == "flashdecoder"),
                colors=[] if c["color"] == "none" else [c["color"]],
                vae_inputs=[shape] if c["decoder"] == "vae" else [],
                vae_tiles=tiles if c["decoder"] == "vae" else [])


def report(c, job, digest="a"):
    count, w, h = c["frames"], c["width"], c["height"]
    hashes = [f"{i:064x}" for i in range(count)]
    audio = dict(rate=48000, channels=2, samples=48048, sha256="d"*64) if c["audio"] else None
    return dict(input=dict(frames=count, width=w, height=h, fps=c["fps"], frame_sha256=hashes,
                           pts=[str(i) for i in range(count)], audio=audio),
                representation=job["representation"], writer_audio=audio, inference=list(hashes),
                references=list(hashes) if c["color"] != "none" else [], activity=activity(c),
                media=dict(frames=count, width=w*4, height=h*4, fps=c["fps"], codec="hevc",
                           audio=dict(pcm_sha256="e"*64) if c["audio"] else None),
                capture=dict(width=w*4, height=h*4, frames=count, frame_sha256=[digest*64]*count,
                             stream_sha256=digest*64, raw_path=None), output=job["name"]+".mp4")


@pytest.mark.parametrize("name", ["boundary-20", "components-30", "vae-replay-wavelet", "vae-tiled", "local-eof"])
def test_oracle(name):
    c = mx.CASES[name]
    jobs = mx.jobs_for(c, iv.REVISIONS)
    result = mx.evaluate_case(cap, c, jobs, [report(c, j) for j in jobs])
    assert result["status"] == ("candidate_complete" if name == "local-eof" else "exact")
    if len(jobs) == 2:
        assert mx.evaluate_case(cap, c, jobs, [report(c, jobs[0]), report(c, jobs[1], "b")])["status"] == "mismatch"


@pytest.mark.parametrize("key,error", [
    ("inference", "inference identity"), ("references", "reference identity"),
    ("representation", "representation"), ("steps", "inference activity"),
    ("color", "color route"), ("capture", "output capture"), ("output", "reused output"),
])
def test_invalid_case_evidence(key, error):
    c = mx.CASES["vae-replay-adain"]
    jobs = mx.jobs_for(c, iv.REVISIONS)
    a, b = [report(c, j) for j in jobs]
    if key in ("inference", "references"):
        b[key].reverse()
    elif key == "representation":
        b[key] = "image"
    elif key == "steps":
        b["activity"]["steps"] += 1
    elif key == "color":
        b["activity"]["colors"] = ["wavelet"]
    elif key == "capture":
        b["capture"]["width"] -= 1
    else:
        b["output"] = a["output"]
    with pytest.raises(RuntimeError, match=error):
        mx.evaluate_case(cap, c, jobs, [a, b])


def test_audio_mismatch():
    c = mx.CASES["components-30"]
    jobs = mx.jobs_for(c, iv.REVISIONS)
    a, b = [report(c, j) for j in jobs]
    b["media"]["audio"]["pcm_sha256"] = "f"*64
    with pytest.raises(RuntimeError, match="audio mismatch"):
        mx.evaluate_case(cap, c, jobs, [a, b])
    b = report(c, jobs[1])
    b["writer_audio"] = None
    with pytest.raises(RuntimeError, match="Writer audio"):
        mx.evaluate_case(cap, c, jobs, [a, b])


def test_tiled_evidence_and_dense_fallback():
    c = mx.CASES["vae-tiled"]
    events = activity(c)
    events["vae_tiles"] = events["vae_inputs"]
    with pytest.raises(RuntimeError, match="multiple spatial tiles"):
        mx.validate_activity(c, events)
    c = mx.CASES["vae-short-none"]
    events = activity(c)
    events["vae_tiles"] *= 2
    with pytest.raises(RuntimeError, match="dense VAE"):
        mx.validate_activity(c, events)


def test_vae_adapter_forwards_actual_calls():
    c = mx.CASES["vae-tiled"]
    events = dict(vae_tiles=[], vae_inputs=[])
    sample = SimpleNamespace(shape=(1, 48, 6, 32, 40))
    tile = SimpleNamespace(shape=(1, 48, 6, 16, 16))
    calls = []
    inner = lambda x: calls.append(x) or x
    model = SimpleNamespace(decode=inner)
    def tiled(samples, **kwargs):
        assert samples is sample
        assert kwargs == dict(tile_x=16, tile_y=16, overlap=4, tile_t=6, overlap_t=1)
        return [model.decode(tile), model.decode(tile)]
    dense = lambda x: model.decode(x)
    vae = SimpleNamespace(first_stage_model=model, decode=dense, decode_tiled=tiled)
    with ExitStack() as stack:
        mx.vae_observer(vae, c, events, stack)
        assert vae.decode(sample) == [tile, tile]
    assert calls == [tile, tile] and vae.decode is dense and model.decode is inner
    assert len(events["vae_tiles"]) == 2


@pytest.mark.parametrize("mismatch", [False, True])
def test_matrix_controller_enforces_gate(tmp_path, monkeypatch, mismatch):
    c = mx.CASES["boundary-20"]
    config = dict(comfyui=str(tmp_path), comfyui_revision="a"*40, scratch=str(tmp_path/"scratch"),
                  python="stub", timeout_seconds=10, gpu_uuid="stub")
    monkeypatch.setattr(iv, "load_manifest", lambda _: config)
    monkeypatch.setattr(iv, "verify_revision", lambda *a: None)
    monkeypatch.setattr(mx.shutil, "disk_usage", lambda _: SimpleNamespace(free=3*1024**3))
    def snapshot(revision, directory):
        directory.mkdir()
        return {}
    monkeypatch.setattr(iv, "snapshot", snapshot)
    def child(command, **kwargs):
        s = json.loads(Path(command[-1]).read_text(encoding="utf-8"))
        j = s["job"]
        return dict(status="passed", variant=j["variant"], revision=j["revision"], job=j,
                    hashes={k: s[k] for k in ("matrix_sha256", "capture_sha256", "runner_sha256")},
                    matrix=report(c, j, "b" if mismatch and j["variant"] == "candidate" else "a"))
    monkeypatch.setattr(iv, "run_child", child)
    args = SimpleNamespace(manifest="stub", case="boundary-20", local_media=None,
                           vae_sha256=None, raw=False, dry_run=False)
    assert mx.controller(iv, args) == int(mismatch)
    path, = Path(config["scratch"]).glob("*/summary.json")
    result = json.loads(path.read_text(encoding="utf-8"))
    assert result["status"] == ("failed" if mismatch else "passed")
    assert result["comparison"]["status"] == ("mismatch" if mismatch else "exact")


def test_encoded_media_fractional_fps_and_aac(tmp_path):
    """Actual CPU HEVC/AAC mux/decode, mirroring the Writer's audio submission."""
    c = dict(mx.CASES["components-30"], width=16, height=16)
    fps = mx.Fraction(c["fps"])
    path = tmp_path/"encoded.mp4"
    audio = mx.waveform(np, 48048)
    with av.open(str(path), "w") as out:
        video = out.add_stream("libx265", rate=fps,
                               options={"preset": "ultrafast", "x265-params": "pools=none:frame-threads=1:log-level=error"})
        video.width, video.height, video.pix_fmt = 64, 64, "yuv420p"
        audio_stream = out.add_stream("aac", rate=48000, layout="stereo")
        for i in range(c["frames"]):
            rgb = np.full((64, 64, 3), i*3, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts, frame.time_base = i, 1/fps
            out.mux(video.encode(frame))
        out.mux(video.encode())
        frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(audio), format="fltp", layout="stereo")
        frame.sample_rate = 48000
        out.mux(audio_stream.encode(frame))
        out.mux(audio_stream.encode())
    source = dict(audio=mx.audio_identity(np, (audio, 48000)))
    # Independently observed on both pinned hosted PyAV 16.0.1 platforms:
    # Writer-style PCM submission without PTS retains 1024 priming samples;
    # MP4 shortens the final packet to 944, but decoder emits all 1024.
    with av.open(str(path)) as inp:
        stream = inp.streams.audio[0]
        packets = [(p.pts, p.duration) for p in inp.demux(stream) if p.size]
        assert stream.start_time == 0 and stream.duration*stream.time_base*48000 == 49072
        assert packets == [(i*1024, 1024 if i < 47 else 944) for i in range(48)]
    with av.open(str(path)) as inp:
        frames = [(f.pts, f.samples) for f in inp.decode(audio=0)]
        assert frames == [(i*1024, 1024) for i in range(48)]
    result = mx.inspect_media(av, np, path, c, source)
    assert result["frames"] == 30 and result["fps"] == "30000/1001"
    assert result["audio"]["codec"] == "aac"
    assert result["audio"]["rate"] == 48000 and result["audio"]["channels"] == 2
    assert result["audio"]["samples"] == 49152
    assert result["audio"]["presentation_samples"] == "49072"
    assert result["audio"]["presentation_excess_samples"] == "1024"
    assert result["audio"]["decoded_tail_samples"] == "80"
    assert abs(mx.Fraction(result["audio"]["av_skew"])) <= mx.Fraction(1025, 48000)
    assert result["audio"]["start"] == "0"
    bad_audio = dict(audio=dict(source["audio"], samples=24000))
    with pytest.raises(RuntimeError, match="audio duration"):
        mx.inspect_media(av, np, path, c, bad_audio)
    with pytest.raises(RuntimeError, match="stream inventory"):
        mx.inspect_media(av, np, path, dict(c, audio=False), source)
    with pytest.raises(RuntimeError, match="codec/FPS"):
        mx.inspect_media(av, np, path, dict(c, fps="30"), source)

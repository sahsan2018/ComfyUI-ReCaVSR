"""Stage 1D.2B native matrix. No GPU imports at module load; all reports local."""
from contextlib import ExitStack
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
import traceback
from unittest.mock import patch

VAE_FILE = "vae/wan2.2_vae.safetensors"
SEED, SCALE = 42, 4
SHA = re.compile(r"[0-9a-f]{64}")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def case(group, frames, *, representation="file", color="none", decoder="flashdecoder",
         tiled=False, trim=False, audio=False, oracle="baseline", local=False, fps="30"):
    width, height = (160, 120) if decoder == "vae" else (320, 240)
    return dict(group=group, frames=frames, representation=representation, color=color,
                decoder=decoder, tiled=tiled, trim=trim, audio=audio, oracle=oracle,
                local=local, fps=fps, width=width, height=height)


CASES = {
    **{f"boundary-{n}": case("A", n) for n in (20, 21, 22, 29)},
    "image-30": case("A", 30, representation="image"),
    "components-30": case("A", 30, representation="components", audio=True, fps="30000/1001"),
    **{f"trim-{color}": case("A", 30, color=color, trim=True, audio=True, fps="24")
       for color in ("adain", "wavelet")},
    **{f"vae-short-{color}": case("B", 5, decoder="vae", color=color)
       for color in ("none", "adain", "wavelet")},
    **{f"vae-image-{color}": case("B", 30, representation="image", decoder="vae", color=color)
       for color in ("none", "adain", "wavelet")},
    **{f"vae-replay-{color}": case("B", 30, decoder="vae", color=color, oracle="candidate-image")
       for color in ("none", "adain", "wavelet")},
    "vae-tiled": case("B", 5, decoder="vae", color="adain", tiled=True),
    "local-pair": case("C", 60, local=True),
    "local-eof": case("C", 601, local=True, oracle="candidate-only"),
    **{f"local-trim-{color}": case("C", 30, local=True, trim=True, audio=True, color=color)
       for color in ("adain", "wavelet")},
}


def jobs_for(c, revisions):
    if c["oracle"] == "candidate-image":
        return [dict(name="reference", variant="candidate", revision=revisions["candidate"], representation="image"),
                dict(name="candidate", variant="candidate", revision=revisions["candidate"], representation="file")]
    variants = ("candidate",) if c["oracle"] == "candidate-only" else ("baseline", "candidate")
    return [dict(name=v, variant=v, revision=revisions[v], representation=c["representation"]) for v in variants]


def load_case(name, local_media=None, vae_hash=None):
    require(name in CASES, "unknown case")
    c = dict(CASES[name], name=name)
    require((local_media is not None) == c["local"], "local manifest required only for local cases")
    require((vae_hash is not None) == (c["decoder"] == "vae"), "VAE hash required only for VAE cases")
    if vae_hash is not None:
        require(isinstance(vae_hash, str) and SHA.fullmatch(vae_hash), "invalid VAE hash")
        c["vae_sha256"] = vae_hash
    if local_media is not None:
        data = json.loads(Path(local_media).read_text(encoding="utf-8-sig"))
        require(isinstance(data, dict) and name in data, "missing selected local case")
        item = data[name]
        require(isinstance(item, dict) and set(item) ==
                {"path", "sha256", "width", "height", "fps", "start", "duration", "audio"},
                "invalid local media entry")
        require(isinstance(item["path"], str) and Path(item["path"]).is_absolute(), "absolute local path required")
        source = Path(item["path"]).resolve()
        require(source.is_file(), "local media missing")
        require(isinstance(item["sha256"], str) and SHA.fullmatch(item["sha256"]), "invalid local source hash")
        require(all(type(item[k]) is int and item[k] > 0 for k in ("width", "height")), "invalid input dimensions")
        require(isinstance(item["fps"], str) and Fraction(item["fps"]) > 0, "invalid local FPS")
        require(all(type(item[k]) in (float, int) and math.isfinite(item[k]) and item[k] >= 0
                    for k in ("start", "duration")), "invalid local trim")
        require(type(item["audio"]) is bool and (not c["audio"] or item["audio"]), "audio inventory mismatch")
        if name == "local-eof":
            require(item["start"] == item["duration"] == 0, "EOF case must be untrimmed")
        elif name == "local-pair":
            require(item["start"] == 0 and item["duration"] > 0, "pair requires initial segment")
        else:
            require(item["start"] > 0 and item["duration"] > 0, "nonzero trim required")
        c.update(item, path=str(source), fps=str(Fraction(item["fps"])))
    return c


def hash_pixels(pixels):
    return hashlib.sha256(pixels.tobytes(order="C")).hexdigest()


def pixels_at(np, c, i):
    y, x = np.indices((c["height"], c["width"]))
    return np.stack(((x+y+7*i)%256, (2*x+y+13*i)%256, (x+3*y+19*i)%256), axis=-1).astype(np.uint8)


def waveform(np, samples, rate=48000):
    t = np.arange(samples, dtype=np.float64)/rate
    return np.stack((0.3*np.sin(2*np.pi*440*t), 0.2*np.sin(2*np.pi*731*t+0.4))).astype(np.float32)


def audio_identity(np, audio):
    if audio is None:
        return None
    samples, rate = audio
    samples = np.asarray(samples, dtype="<f4", order="C")
    require(samples.ndim == 2 and samples.shape[0] in (1, 2) and samples.shape[1] > 0, "invalid audio shape")
    require(np.isfinite(samples).all() and type(rate) is int and rate > 0, "invalid audio data")
    return dict(rate=rate, channels=samples.shape[0], samples=samples.shape[1], sha256=hash_pixels(samples))


def write_fixture(av, np, c, path):
    """Lossless pixels and optional PCM. 24 fps trim endpoints exactly 0.25, 1.50 s."""
    count = c["frames"] + 12 if c["trim"] else c["frames"]
    fps = Fraction(c["fps"])
    audio = waveform(np, int(Fraction(count, 1)/fps*48000)) if c["audio"] else None
    with av.open(str(path), "w", format="matroska") as out:
        v = out.add_stream("ffv1", rate=fps)
        v.width, v.height, v.pix_fmt = c["width"], c["height"], "bgr0"
        v.codec_context.gop_size = 1
        a = out.add_stream("pcm_f32le", rate=48000, layout="stereo") if audio is not None else None
        for i in range(count):
            frame = av.VideoFrame.from_ndarray(pixels_at(np, c, i), format="rgb24")
            frame.pts, frame.time_base = i, 1/fps
            out.mux(v.encode(frame))
        out.mux(v.encode())
        if a is not None:
            for start in range(0, audio.shape[1], 1024):
                frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(audio[:, start:start+1024]),
                                                   format="fltp", layout="stereo")
                frame.sample_rate, frame.pts, frame.time_base = 48000, start, Fraction(1, 48000)
                out.mux(a.encode(frame))
            out.mux(a.encode())
    return (0.25, 1.25) if c["trim"] else (0, 0)


def source_audio(av, np, path, start, duration):
    """Independent linear PCM decode; legacy sample-index trim convention."""
    with av.open(str(path)) as container:
        if not container.streams.audio:
            return None, None
        stream = container.streams.audio[0]
        rate = int(stream.rate)
        chunks, first_pts = [], None
        for frame in container.decode(stream):
            if first_pts is None and frame.pts is not None:
                first_pts = str(frame.pts*frame.time_base)
            if frame.format.name == "fltp":
                converted = [frame]
            else:
                converted = av.AudioResampler(format="fltp", layout=frame.layout.name, rate=rate).resample(frame)
            chunks.extend(f.to_ndarray() for f in converted)
        require(chunks, "empty source audio")
        samples = np.concatenate(chunks, axis=1)
        begin = int(start*rate)
        end = begin+int(duration*rate) if duration else samples.shape[1]
        return (samples[:, begin:end], rate), first_pts


def read_source(av, np, c, path, start, duration, *, retain=False):
    """Independent linear decode without seeking; retain pixels only for array inputs."""
    hashes, stamps, frames = [], [], []
    fps = Fraction(c["fps"])
    with av.open(str(path)) as container:
        require(len(container.streams.video) == 1, "expected one source video")
        stream = container.streams.video[0]
        require(stream.average_rate == fps or stream.guessed_rate == fps, "source FPS mismatch")
        require((stream.width, stream.height) == (c["width"], c["height"]), "source geometry mismatch")
        lo = int(start/stream.time_base)
        hi = int((start+duration)/stream.time_base) if duration else None
        for index, frame in enumerate(container.decode(stream)):
            require(frame.pts is not None and frame.time_base == stream.time_base, "missing source PTS")
            if frame.pts < lo or (hi is not None and frame.pts >= hi):
                continue
            rgb = frame.to_ndarray(format="rgb24")
            require(rgb.shape == (c["height"], c["width"], 3), "decoded source geometry mismatch")
            if not c["local"]:
                require(np.array_equal(rgb, pixels_at(np, c, index)), "synthetic input pixel/order mismatch")
                require(abs(frame.pts*frame.time_base-Fraction(index, 1)/fps) <= frame.time_base,
                        "synthetic input timestamp mismatch")
            stamp = frame.pts*frame.time_base
            require(not stamps or stamp > Fraction(stamps[-1]), "non-increasing source PTS")
            stamps.append(str(stamp))
            hashes.append(hash_pixels(rgb))
            if retain:
                frames.append(rgb)
    require(len(hashes) == c["frames"], "independent source frame count mismatch")
    if not c["local"]:
        require(len(set(hashes)) == len(hashes), "synthetic frames not unique")
    audio, first_pts = source_audio(av, np, path, start, duration)
    require((audio is not None) == c["audio"], "source audio inventory mismatch")
    if audio is not None and not c["local"]:
        begin = int(start*48000)
        count = c["frames"]+12 if c["trim"] else c["frames"]
        expected = waveform(np, int(Fraction(count, 1)/fps*48000))
        end = begin+int(duration*48000) if duration else expected.shape[1]
        require(np.array_equal(audio[0], expected[:, begin:end]), "synthetic PCM source mismatch")
    return dict(frames=c["frames"], width=c["width"], height=c["height"], fps=str(fps),
                frame_sha256=hashes, pts=stamps, audio=audio_identity(np, audio),
                source_audio_first_pts=first_pts), frames, audio


def inspect_media(av, np, path, c, source):
    fps = Fraction(c["fps"])
    width, height = c["width"]*SCALE, c["height"]*SCALE
    with av.open(str(path)) as container:
        require(len(container.streams.video) == 1 and len(container.streams.audio) == int(c["audio"]),
                "wrong output stream inventory")
        v = container.streams.video[0]
        require(v.codec_context.name == "hevc" and v.average_rate == fps, "wrong output codec/FPS")
        require((v.width, v.height) == (width, height), "wrong output geometry")
        count = 0
        for frame in container.decode(v):
            require((frame.width, frame.height) == (width, height), "wrong decoded geometry")
            require(frame.pts is not None and frame.time_base is not None
                    and frame.pts*frame.time_base == Fraction(count, 1)/fps, "wrong output PTS")
            count += 1
        require(count == c["frames"], "wrong output frame count")
    info = dict(frames=count, width=width, height=height, fps=str(fps), codec="hevc", audio=None)
    if c["audio"]:
        with av.open(str(path)) as container:
            a = container.streams.audio[0]
            expected = source["audio"]
            rate, channels = int(a.rate), a.codec_context.channels
            require(a.codec_context.name == "aac" and rate == expected["rate"]
                    and channels == expected["channels"], "wrong encoded audio configuration")
            require(a.start_time is not None and a.duration is not None, "missing audio timing")
            duration = a.duration*a.time_base
            nominal = Fraction(expected["samples"], rate)
            tolerance = Fraction(1024, rate)+a.time_base
            require(abs(a.start_time*a.time_base) <= a.time_base, "wrong audio start")
            # The existing Writer submits PCM without explicit PTS. AAC may expose
            # one priming frame in the MP4 presentation timeline. Do not permit
            # losing a full frame of source audio under that allowance.
            require(-a.time_base <= duration-nominal <= tolerance, "wrong audio duration")
            digest = hashlib.sha256()
            samples = 0
            for frame in container.decode(a):
                require(frame.pts is not None and frame.time_base is not None, "missing decoded audio PTS")
                require(abs(frame.pts*frame.time_base-Fraction(samples, rate)) <= frame.time_base,
                        "audio timestamp discontinuity")
                array = frame.to_ndarray()
                require(frame.samples > 0 and np.isfinite(array).all(), "invalid decoded PCM")
                digest.update(np.asarray(array, dtype="<f4", order="C").tobytes())
                samples += frame.samples
            # Decoders can emit a complete final AAC frame even when the MP4
            # final packet has a shorter presentation duration. Bound this tail
            # separately from encoder priming in the presentation timeline.
            decoded_tail = Fraction(samples, rate)-duration
            require(-a.time_base <= decoded_tail < tolerance, "wrong decoded audio count")
            skew = duration-Fraction(count, 1)/fps
            if not c["local"]:
                require(abs(skew) <= tolerance+Fraction(1, rate), "synthetic A/V skew")
            info["audio"] = dict(codec="aac", rate=rate, channels=channels, samples=samples,
                                 duration=str(duration), start=str(a.start_time*a.time_base),
                                 av_skew=str(skew), source_skew=str(nominal-Fraction(count, 1)/fps),
                                 presentation_samples=str(duration*rate),
                                 presentation_excess_samples=str((duration-nominal)*rate),
                                 decoded_tail_samples=str(decoded_tail*rate),
                                 pcm_sha256=digest.hexdigest())
    return info


def load_vae(iv, c, config, folders):
    expected = (Path(config["models"])/VAE_FILE).resolve()
    path = Path(folders.get_full_path_or_raise("vae", Path(VAE_FILE).name)).resolve()
    require(path == expected and iv.sha_file(path) == c["vae_sha256"], "VAE identity mismatch")
    builtin = sys.modules["nodes"]
    require(Path(builtin.__file__).resolve() == Path(config["comfyui"])/"nodes.py", "wrong installed VAELoader")
    vae = builtin.VAELoader().load_vae(Path(VAE_FILE).name)[0]
    require(vae.latent_dim == 3 and vae.latent_channels == 48, "expected Wan2.2 video VAE")
    return vae


def vae_observer(vae, c, events, stack):
    """Observe actual model decode calls; use public tiled API only for deliberate tiled case."""
    original = vae.first_stage_model.decode

    def inner(samples, *args, **kwargs):
        result = original(samples, *args, **kwargs)
        events["vae_tiles"].append(list(samples.shape))
        return result

    stack.enter_context(patch.object(vae.first_stage_model, "decode", inner))
    decode = vae.decode

    def outer(samples, *args, **kwargs):
        events["vae_inputs"].append(list(samples.shape))
        if c["tiled"]:
            require(not args and not kwargs, "unexpected VAE decode arguments")
            return vae.decode_tiled(samples, tile_x=16, tile_y=16, overlap=4,
                                    tile_t=samples.shape[2], overlap_t=1)
        return decode(samples, *args, **kwargs)

    stack.enter_context(patch.object(vae, "decode", outer))


def steps_for(count):
    return 1+(max(0, count-21)+7)//8


def validate_activity(c, events):
    count = c["frames"]
    require(events["encoder"] == ["hevc_nvenc"] and events["streams"] == 1
            and events["steps"] == steps_for(count), "wrong inference activity")
    require(events["decoders"] == int(c["decoder"] == "flashdecoder"), "wrong decoder session count")
    require(events["colors"] == ([] if c["color"] == "none" else [c["color"]]), "wrong color route")
    if c["decoder"] == "vae":
        require(len(events["vae_inputs"]) == 1, "wrong VAE decode count")
        shape = events["vae_inputs"][0]
        require(len(shape) == 5 and shape[:2] == [1, 48], "wrong VAE input shape")
        require(shape[2] == steps_for(count)*2+4, "wrong VAE latent timeline")
        tiles = events["vae_tiles"]
        if c["tiled"]:
            require(len(tiles) > 1 and all(len(t) == 5 and t[2] == shape[2]
                    and t[3] <= 16 and t[4] <= 16 for t in tiles)
                    and any(t[3:5] != shape[3:5] for t in tiles), "actual multiple spatial tiles not observed")
        else:
            require(tiles == [shape], "dense VAE did not execute as requested (possible fallback)")
    else:
        require(not events["vae_inputs"] and not events["vae_tiles"], "unexpected VAE decode")


def execute_case(iv, cap, nodes, torch, av, np, folders, config, c, job, directory, raw):
    from comfy_api.latest import InputImpl
    from comfy_api.latest._util import VideoComponents

    directory = Path(directory)
    representation = job["representation"]
    if c["local"]:
        source = Path(c["path"])
        require(iv.sha_file(source) == c["sha256"], "local media hash mismatch")
        start, duration = c["start"], c["duration"]
    else:
        source = directory/"synthetic.mkv"
        start, duration = write_fixture(av, np, c, source)
    source_hash = iv.sha_file(source)
    identity, frames, audio = read_source(av, np, c, source, start, duration, retain=representation != "file")
    fps = Fraction(c["fps"])
    inputs = {}
    if representation == "file":
        inputs["video"] = InputImpl.VideoFromFile(str(source), start_time=start, duration=duration)
    else:
        array = np.stack(frames)
        images = torch.from_numpy(array).float().div(255)
        require(np.array_equal(images.mul(255).round().to(torch.uint8).numpy(), array), "IMAGE conversion changed pixels")
        del frames, array
        if representation == "image":
            require(audio is None, "IMAGE cannot carry audio")
            inputs.update(images=images, fps=float(fps))
        else:
            payload = None if audio is None else dict(waveform=torch.from_numpy(audio[0]).unsqueeze(0),
                                                     sample_rate=audio[1])
            inputs["video"] = InputImpl.VideoFromComponents(VideoComponents(images=images, frame_rate=fps, audio=payload))

    events = dict(encoder=[], streams=0, steps=0, decoders=0, colors=[], vae_inputs=[], vae_tiles=[])
    references, inference, writer_audio = [], [], []
    capture = cap.RGB8Capture(c["width"]*SCALE, c["height"]*SCALE, c["frames"],
                              directory/"output.rgb8" if raw else None)
    vio = sys.modules[nodes.__package__+".recavsr.video_io"]
    original_writer, original_stream, original_decoder = nodes.Writer, nodes.VideoStream, nodes.DecoderStream

    class Writer(original_writer):
        def __init__(self, path, width, height, fps, encoder, device, audio=None, *args, **kwargs):
            writer_audio.append(audio_identity(np, audio))
            super().__init__(path, width, height, fps, encoder, device, audio, *args, **kwargs)
            events["encoder"].append(self.stream.codec_context.name)

    class Stream(original_stream):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            events["streams"] += 1

        def step(self, *args, **kwargs):
            result = super().step(*args, **kwargs)
            events["steps"] += 1
            return result

    class Decoder(original_decoder):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            events["decoders"] += 1

    prepare, finish = nodes.prepare_block, nodes.finish

    def observed_prepare(frames, start, valid, block, size, device):
        inference.extend(hash_pixels(frame) for frame in frames[start:start+valid])
        return prepare(frames, start, valid, block, size, device)

    def observed_finish(rgb, frames, color):
        if color != "none":
            require(frames is not None, "missing color references")
            references.extend(hash_pixels(frame) for frame in frames)
        return finish(rgb, frames, color)

    def observe_color(name, original):
        def call(*args, **kwargs):
            if name not in events["colors"]:
                events["colors"].append(name)
            return original(*args, **kwargs)
        return call

    with torch.inference_mode(), ExitStack() as stack:
        model = nodes.ReCaVSRLoader.execute(Path(iv.MODEL_FILES[0]).name).result[0]
        require(model.transformer.is_dynamic() and model.decoder.is_dynamic()
                and "int8" in str(model.precision).lower(), "wrong loaded model")
        if c["decoder"] == "vae":
            vae = load_vae(iv, c, config, folders)
            vae_observer(vae, c, events, stack)
            inputs["vae"] = vae
        for name, replacement in (("Writer", Writer), ("VideoStream", Stream), ("DecoderStream", Decoder),
                                  ("prepare_block", observed_prepare), ("finish", observed_finish)):
            stack.enter_context(patch.object(nodes, name, replacement))
        for name in ("adain", "wavelet"):
            attr = name+"_color_fix"
            stack.enter_context(patch.object(nodes, attr, observe_color(name, getattr(nodes, attr))))
        stack.enter_context(cap.observe_writer(vio, capture))
        t0 = time.perf_counter()
        output = nodes.ReCaVSRUpscale.execute(model, scale=SCALE, color_fix=c["color"], seed=SEED,
                                             decoder=c["decoder"], kernels="fast", kv_offload=False,
                                             encoder="auto", **inputs).result[0]
        elapsed = time.perf_counter()-t0
    validate_activity(c, events)
    require(writer_audio == [identity["audio"]], "Writer source audio identity mismatch")
    require(inference == identity["frame_sha256"], "inference input order/identity mismatch")
    require(references == (identity["frame_sha256"] if c["color"] != "none" else []),
            "color reference order/identity mismatch")
    path = Path(output.get_stream_source()).resolve()
    root = Path(folders.get_temp_directory()).resolve()/"recavsr"
    require(path.parent == root and path.is_file() and list(root.glob("*.mp4")) == [path], "wrong output ownership")
    require(iv.sha_file(source) == source_hash, "input source changed")
    if c["decoder"] == "vae":
        require(iv.sha_file(Path(config["models"])/VAE_FILE) == c["vae_sha256"], "VAE file changed")
    return dict(input=identity, source_sha256=source_hash, representation=representation,
                writer_audio=writer_audio[0], inference=inference, references=references, activity=events,
                media=inspect_media(av, np, path, c, identity), capture=capture.report(),
                output=str(path), elapsed_seconds=elapsed)


def evaluate_case(cap, c, jobs, reports, *, raw=False):
    require(len(reports) == len(jobs), "incomplete case reports")
    for job, report in zip(jobs, reports):
        require(report["representation"] == job["representation"], "wrong report representation")
        identity = report["input"]
        require(all(identity[k] == c[k] for k in ("frames", "width", "height", "fps")), "wrong input identity")
        require(len(identity["frame_sha256"]) == len(identity["pts"]) == c["frames"], "wrong source count")
        require(report["writer_audio"] == identity["audio"], "wrong Writer audio")
        require(report["inference"] == identity["frame_sha256"], "wrong inference identity")
        require(report["references"] == (identity["frame_sha256"] if c["color"] != "none" else []),
                "wrong reference identity")
        validate_activity(c, report["activity"])
        media = report["media"]
        require(media["frames"] == c["frames"] and media["width"] == c["width"]*SCALE
                and media["height"] == c["height"]*SCALE and media["fps"] == c["fps"]
                and media["codec"] == "hevc" and bool(media["audio"]) == c["audio"], "wrong output media")
        capture = report["capture"]
        cap.validate_report(capture)
        require(capture["frames"] == c["frames"] and capture["width"] == media["width"]
                and capture["height"] == media["height"] and bool(capture["raw_path"]) == raw, "wrong output capture")
    if len(reports) == 1:
        require(c["oracle"] == "candidate-only", "missing comparison oracle")
        if raw:
            cap.compare_captures(reports[0]["capture"], reports[0]["capture"])
        return dict(status="candidate_complete", comparison=None)
    left, right = reports
    require(left["input"] == right["input"], "unmatched source identity")
    require(left["output"] != right["output"], "reused output")
    require(left["media"] == right["media"], "encoded media/audio mismatch")
    comparison = cap.compare_captures(left["capture"], right["capture"])
    return dict(status="exact" if comparison["exact"] else "mismatch", comparison=comparison)


def controller(iv, args):
    """One named case per invocation; reuse accepted child/bootstrap helpers."""
    config = iv.load_manifest(args.manifest)
    c = load_case(args.case, args.local_media, args.vae_sha256)
    jobs = jobs_for(c, iv.REVISIONS)
    for job in jobs:
        iv.verify_revision(iv.ROOT, job["revision"])
    iv.verify_revision(config["comfyui"], config["comfyui_revision"])
    if c["decoder"] == "vae":
        require(iv.sha_file(Path(config["models"])/VAE_FILE) == c["vae_sha256"], "VAE hash mismatch")
    if c["local"]:
        require(iv.sha_file(c["path"]) == c["sha256"], "local source hash mismatch")
    hashes = dict(matrix_sha256=iv.sha_file(iv.MATRIX_PATH), capture_sha256=iv.sha_file(iv.CAPTURE_PATH),
                  runner_sha256=iv.sha_file(iv.RUNNER))
    if args.dry_run:
        print(json.dumps(dict(case=args.case, jobs=jobs, raw=args.raw, hashes=hashes), indent=2))
        return 0
    scratch = Path(config["scratch"])
    scratch.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="stage1d-matrix-", dir=scratch))
    print("Local run directory:", run, flush=True)
    summary = dict(status="failed", case=args.case, oracle=c["oracle"], hashes=hashes, children=[])
    try:
        raw_bytes = c["frames"]*c["width"]*c["height"]*SCALE**2*3*len(jobs) if args.raw else 0
        require(shutil.disk_usage(run).free >= 2*1024**3+raw_bytes, "insufficient scratch space")
        cap = iv.load_capture_module(hashes["capture_sha256"])
        reports = []
        for job in jobs:
            directory = run/job["name"]
            directory.mkdir()
            source = directory/"source"
            source_hashes = iv.snapshot(job["revision"], source)
            spec = dict(mode="matrix", variant=job["variant"], revision=job["revision"], config=config,
                        source=str(source), source_hashes=source_hashes, case=c, job=job, raw=args.raw, **hashes)
            spec_path = directory/"spec.json"
            iv.write_json(spec_path, spec)
            env = iv.child_env(config, directory)
            for key in ("TEMP", "XDG_CACHE_HOME", "HF_HOME", "TORCH_HOME", "CUDA_CACHE_PATH",
                        "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"):
                Path(env[key]).mkdir(parents=True, exist_ok=True)
            report = iv.run_child(iv.build_child_command(config, spec_path), env=env, cwd=directory,
                                  timeout=config["timeout_seconds"], log_path=directory/"child.log",
                                  report_path=directory/"report.json")
            summary["children"].append(dict(job=job, result=report))
            iv.write_json(run/"summary.json", summary)
            require(report["status"] == "passed", "matrix child failed; inspect local report/log")
            require(report["variant"] == job["variant"] and report["revision"] == job["revision"]
                    and report["job"] == job and report["hashes"] == hashes, "wrong matrix child identity")
            reports.append(report["matrix"])
        summary["comparison"] = evaluate_case(cap, c, jobs, reports, raw=args.raw)
        require(summary["comparison"]["status"] ==
                ("candidate_complete" if c["oracle"] == "candidate-only" else "exact"),
                "matrix comparison requires review")
        summary["status"] = "passed"
    except Exception:
        summary["error"] = traceback.format_exc()
        traceback.print_exc()
    finally:
        iv.write_json(run/"summary.json", summary)
    print(args.case, summary["status"], flush=True)
    return 0 if summary["status"] == "passed" else 1

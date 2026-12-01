"""Execute the actual node and pipeline with isolated API/tensor substitutes.

Real file input, array conversion dispatch, scheduling and ownership are
exercised. Model operations, ComfyUI services and Writer encoding are faked;
the independent real-Writer/PyAV child suite covers actual encoding.
"""
from contextlib import contextmanager
from fractions import Fraction
from io import BytesIO
import importlib.util
import inspect
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from recavsr import frame_reader, input_source, pipeline, video_io


class Cancelled(BaseException):
    pass


class Tensor:
    """Small NumPy-backed substitute for the operations the node binds."""

    def __init__(self, array, device=None):
        self.array = np.asarray(array)
        self.device = device or SimpleNamespace(type="cpu")

    @property
    def shape(self):
        return self.array.shape

    @property
    def dtype(self):
        return self.array.dtype

    def __getitem__(self, key):
        return Tensor(self.array[key], self.device)

    def transpose(self, a, b):
        return Tensor(self.array.swapaxes(a, b), self.device)

    def permute(self, *axes):
        return Tensor(self.array.transpose(axes), self.device)

    def to(self, arg):
        if hasattr(arg, "type") and not isinstance(arg, np.dtype):
            return Tensor(self.array, arg)
        return Tensor(self.array.astype(arg), self.device)

    def cpu(self):
        return Tensor(self.array.copy())

    def float(self):
        return Tensor(self.array.astype(np.float32), self.device)

    def clamp(self, lo, hi):
        return Tensor(np.clip(self.array, lo, hi), self.device)

    def mul(self, value):
        return self * value

    def round(self):
        return Tensor(np.rint(self.array), self.device)

    def contiguous(self):
        return Tensor(np.ascontiguousarray(self.array), self.device)

    def numpy(self):
        assert self.device.type == "cpu"
        return self.array

    def __add__(self, value):
        return Tensor(self.array + value, self.device)

    def __sub__(self, value):
        return Tensor(self.array - value, self.device)

    def __mul__(self, value):
        return Tensor(self.array * value, self.device)


class Activation:
    def __init__(self, tmp_path, monkeypatch):
        self.tmp_path = tmp_path
        self.mp = monkeypatch
        self.events = []
        self.pending = None
        self.cancel_at = None
        self.error = Cancelled("test interruption")
        self.device = SimpleNamespace(type="cuda", index=0)
        self.in_device = False
        self.budget = 10**11
        self.loads = []
        self.encoders = []
        self.writers = []
        self.streams = []
        self.decoders = []
        self.prepares = []
        self.references = []
        self.timeline = []
        self.ui = []
        self.console = []
        self.syncs = []
        self.fps = Fraction(25)
        self.mode = "flashdecoder"
        self.latent_format = SimpleNamespace(process_out=self.process_out)
        self.transformer = SimpleNamespace(load_device=self.device,
                                           model=SimpleNamespace(in_channels=2, lq_proj=SimpleNamespace(chunk=-1)))
        self.decoder = SimpleNamespace(model=object())
        self.model = SimpleNamespace(transformer=self.transformer, decoder=self.decoder,
                                     precision="int8", prompt=object(), latent_format=self.latent_format,
                                     patchers=lambda: [self.transformer, self.decoder])
        self.vae = SimpleNamespace(decode=self.vae_decode)
        self.nodes = self.load_nodes()

    def event(self, name):
        self.events.append(name)
        if self.cancel_at == name:
            self.pending = self.error

    def cancel(self):
        if self.pending is not None:
            error, self.pending = self.pending, None
            raise error

    @contextmanager
    def device_context(self, device):
        assert device is self.device and not self.in_device
        self.event("device.enter")
        self.in_device = True
        try:
            yield
        finally:
            self.in_device = False
            self.event("device.exit")

    def load_models(self, patchers, *, memory_required):
        assert not self.in_device
        self.event("load")
        self.loads.append((patchers, memory_required))

    def pick_encoder(self, choice, width, height, fps):
        self.event("pick")
        self.encoders.append((choice, width, height, fps))
        return "h264" if choice == "auto" else choice

    def sync(self, device):
        assert self.in_device and device is self.device
        self.syncs.append(device)
        self.event("sync")

    def cat(self, values, dim):
        assert self.in_device and dim == 2
        assert all(value.device.type == "cpu" for value in values)
        self.event("cat")
        return Tensor(np.concatenate([value.array for value in values], axis=dim))

    def process_out(self, latent):
        assert self.in_device
        self.event("process_out")
        return latent

    def vae_decode(self, latent):
        assert self.in_device
        self.event("vae")
        raw = np.concatenate(self.timeline, axis=0)
        assert len(raw) == 4 * latent.shape[2] - 3
        return Tensor((raw[None] + 1) * np.float32(0.5))

    @staticmethod
    def resized(frames, size):
        # Test geometry uses integral scaling; this is not a model resize oracle.
        h, w = frames.shape[1:3]
        assert size[0] % h == size[1] % w == 0
        return np.repeat(np.repeat(frames, size[0] // h, axis=1), size[1] // w, axis=2)

    def prepare(self, frames, start, valid, length, size, device):
        assert self.in_device and device is self.device
        assert start == 0 and valid == len(frames)
        self.event("prepare")
        self.prepares.append((valid, length, size))
        pixels = self.resized(frames, size)
        # Pad temporal tail with last actual frame and spatial tail with edge
        # pixels. The test checks crop/forwarding, not native padding math.
        pixels = np.concatenate((pixels, np.repeat(pixels[-1:], length - valid, axis=0)))
        h, w = size
        pixels = np.pad(pixels, ((0, 0), (0, (-h) % 32), (0, (-w) % 32), (0, 0)), mode="edge")
        lq = pixels.astype(np.float32) / np.float32(127.5) - 1
        if self.mode == "vae":
            self.timeline.append(lq.copy())
        return Tensor(lq.transpose(3, 0, 1, 2)[None], device)

    def make_stream(self, model, prompt, h, w, seed, device, kernels, kv_storage):
        assert self.in_device and self.writers and model is self.transformer.model
        assert prompt is self.model.prompt and device is self.device
        self.event("stream")
        self.streams.append((seed, kernels, kv_storage, h, w))
        steps = 0

        def step(lq):
            nonlocal steps
            self.event("transform")
            steps += 1
            assert lq.shape[2] == (21 if steps == 1 else 8)
            return Tensor(np.zeros((1, 2, 6 if steps == 1 else 2, h // 16, w // 16),
                                   dtype=np.float32), device)
        return SimpleNamespace(step=step)

    def make_decoder(self, model, latent_format, device, dtype, kernels):
        assert self.in_device and model is self.decoder.model
        assert latent_format is self.latent_format and device is self.device and dtype == "bfloat16"
        self.event("decoder")
        self.decoders.append(kernels)
        steps = 0

        def step(latent, lq):
            nonlocal steps
            cadence = (1, 4, 4, 4, 4, 4) if steps == 0 else (4, 4)
            steps += 1
            offset = 0
            for n in cadence:
                self.event("decode")
                yield lq[:, :, offset:offset + n]
                offset += n
            self.event("drained")
        return SimpleNamespace(step=step)

    def writer(self, path, width, height, fps, encoder, device, audio, *, check_cancel):
        assert self.in_device and device is self.device and check_cancel == self.cancel
        self.event("writer")
        h = self

        class Output:
            def __init__(self):
                self.path = Path(path)
                assert not self.path.exists()
                self.path.write_bytes(b"test MP4")
                stat = self.path.stat()
                self.identity = (stat.st_dev, stat.st_ino)
                self.submitted_count = self.encoded_count = 0
                self.committed = False
                self.abort_calls = 0
                self.frames = []
                self.fps, self.encoder, self.audio = fps, encoder, audio

            @property
            def committed_output(self):
                return video_io.CommittedOutput(str(self.path), self.identity) if self.committed else None

            def put(self, tensor):
                assert h.in_device and tensor.shape[1:] == (height, width, 3)
                assert tensor.dtype == np.dtype("uint8")
                self.frames.extend(tensor.array.copy())
                self.submitted_count += len(tensor.array)
                h.event("put")
                check_cancel()

            def finish(self):
                assert h.in_device
                h.event("finish")
                self.encoded_count = self.submitted_count
                self.committed = True
                h.event("committed")

            def abort(self):
                assert h.in_device and not self.committed
                self.abort_calls += 1
                self.path.unlink()
                h.event("abort")

        result = Output()
        self.writers.append(result)
        return result

    def progress_bar(self, total):
        h = self
        record = SimpleNamespace(total=total, updates=[])
        h.ui.append(record)

        def update(n):
            record.updates.append(n)
            h.event("ui.update")
            if sum(record.updates) == record.total:
                assert "wrapped" in h.events and "console.close" in h.events
                assert not h.in_device
                h.event("ui.complete")
        return SimpleNamespace(update=update)

    def tqdm(self, *, total, **kwargs):
        h = self
        record = SimpleNamespace(total=total, updates=[], postfix=[], closed=0)
        h.console.append(record)

        def update(n):
            record.updates.append(n)
            h.event("console.update")

        def close():
            record.closed += 1
            assert record.closed == 1
            h.event("console.close")

        return SimpleNamespace(update=update, close=close, set_postfix_str=record.postfix.append)

    def load_nodes(self):
        """Isolate imports without executing ComfyUI or the repository entrypoint."""
        h = self
        mp = self.mp

        def module(name, **attrs):
            value = ModuleType(name)
            value.__dict__.update(attrs)
            mp.setitem(sys.modules, name, value)
            return value

        class VideoFromFile:
            def __init__(self, source, start=0, duration=0, rate=Fraction(25)):
                self.source, self.start, self.duration, self.rate = source, start, duration, rate
                self.trim_calls = self.rate_calls = self.source_calls = 0
                if isinstance(source, str) and source.endswith(".mp4"):
                    assert not h.in_device and h.writers[-1].committed
                    assert h.console[-1].closed == 1
                    h.event("video.wrap")

            def get_active_trim_window(self):
                self.trim_calls += 1
                return self.start, self.duration

            def get_frame_rate(self):
                self.rate_calls += 1
                h.event("rate")
                return self.rate

            def get_stream_source(self):
                self.source_calls += 1
                if isinstance(self.source, BytesIO):
                    self.source.seek(0)
                return self.source

            def get_frame_count(self):
                pytest.fail("metadata frame count requested")

            def get_components(self):
                pytest.fail("file input materialized components")

        class NodeOutput:
            def __init__(self, *args):
                assert len(args) == 1
                self.result = args
                h.event("wrapped")

        class Port:
            @staticmethod
            def Input(name, **kwargs):
                return dict(name=name, **kwargs)

            @staticmethod
            def Output(**kwargs):
                return kwargs

        io = SimpleNamespace(ComfyNode=object, NodeOutput=NodeOutput, Schema=lambda **kw: kw,
                             Custom=lambda *args: Port, Video=Port, Image=Port, Float=Port,
                             Combo=Port, Int=Port, Vae=Port, Boolean=Port)
        module("comfy_api", __path__=[])
        module("comfy_api.latest", InputImpl=SimpleNamespace(VideoFromFile=VideoFromFile), io=io)
        comfy = module("comfy", __path__=[])
        comfy.model_management = module(
            "comfy.model_management", get_total_memory=lambda device: h.budget / 0.85,
            load_models_gpu=self.load_models, cuda_device_context=self.device_context,
            throw_exception_if_processing_interrupted=self.cancel)
        comfy.utils = module("comfy.utils", ProgressBar=self.progress_bar)
        module("folder_paths", models_dir=str(self.tmp_path), add_model_folder_path=lambda *a: None,
               get_temp_directory=lambda: str(self.tmp_path))
        module("torch", uint8=np.dtype("uint8"), bfloat16="bfloat16",
               device=lambda name: SimpleNamespace(type=name), cuda=SimpleNamespace(synchronize=self.sync),
               cat=self.cat)
        module("tqdm", tqdm=self.tqdm)
        prefix = "_recavsr_activation_test"
        root = Path(__file__).resolve().parents[2]
        module(prefix, __path__=[str(root)])
        package = module(prefix + ".recavsr", __path__=[str(root / "recavsr")])
        for name, value in (("input_source", input_source), ("pipeline", pipeline), ("video_io", video_io)):
            mp.setitem(sys.modules, package.__name__ + "." + name, value)
            setattr(package, name, value)
        package.loader = module(package.__name__ + ".loader")
        package.session = module(
            package.__name__ + ".session", DecoderStream=self.make_decoder, VideoStream=self.make_stream,
            prepare_block=self.prepare, adain_color_fix=lambda decoded, reference: decoded,
            upscale_frames=lambda frames, size: Tensor(
                self.resized(frames, size).transpose(0, 3, 1, 2).astype(np.float32) / 127.5 - 1),
            wavelet_color_fix=lambda rgb, frames: (rgb.float().clamp(-1, 1) + 1) * 0.5,
            # Keep import compatibility while the old path is retired.
            block_schedule=lambda *args: pytest.fail("legacy schedule requested"),
            padded_size=lambda *args: pytest.fail("legacy sizing called"),
            scaled_size=lambda *args: pytest.fail("legacy sizing called"))
        spec = importlib.util.spec_from_file_location(prefix + ".nodes", root / "nodes.py")
        nodes = importlib.util.module_from_spec(spec)
        mp.setitem(sys.modules, spec.name, nodes)
        spec.loader.exec_module(nodes)
        mp.setattr(nodes, "Writer", self.writer)
        mp.setattr(nodes, "pick_encoder", self.pick_encoder)
        original_finish = nodes.finish

        def finish(rgb, references, color):
            h.event("postprocess")
            assert h.in_device
            if color == "none":
                assert references is None
            else:
                assert len(references) == rgb.shape[0]
                h.references.extend(references.copy())
            return original_finish(rgb, references, color)

        mp.setattr(nodes, "finish", finish)
        self.VideoFromFile = VideoFromFile
        # Spy on the actual boundaries, then call the real implementation.
        for name in ("prepare_file_input", "prepare_array_input"):
            original = getattr(nodes, name)
            def checked(source, cancel, _original=original, _name=name):
                assert cancel == h.cancel
                h.event(_name)
                return _original(source, cancel)
            mp.setattr(nodes, name, checked)

        def run(prepared, **kwargs):
            assert kwargs["check_cancel"] == h.cancel
            h.event("delegate")
            return pipeline.run_upscale(prepared, **kwargs)

        mp.setattr(nodes, "run_upscale", run)
        return nodes

    def execute(self, *, decoder="flashdecoder", color_fix="none", scale=2, **kwargs):
        self.mode = decoder
        return self.nodes.ReCaVSRUpscale.execute(
            self.model, scale, color_fix, 314159, decoder,
            kernels="exact", vae=self.vae if decoder == "vae" else None, **kwargs)


@pytest.fixture
def activation(tmp_path, monkeypatch):
    return Activation(tmp_path, monkeypatch)


def assert_success(h, output, expected, *, color, fps, known, decoder):
    writer, = h.writers
    assert output.result[0].source == str(writer.path)
    assert writer.path.exists() and writer.committed and writer.abort_calls == 0
    assert writer.fps == fps and writer.submitted_count == writer.encoded_count == len(expected)
    np.testing.assert_array_equal(np.stack(writer.frames), h.resized(expected, (expected.shape[1] * 2, expected.shape[2] * 2)))
    if color == "none":
        assert not h.references
    else:
        np.testing.assert_array_equal(np.stack(h.references), expected)
    assert h.streams[0][:2] == (314159, "exact") and len(h.streams) == 1
    assert h.decoders == (["exact"] if decoder == "flashdecoder" else [])
    blocks = 1 + (max(0, len(expected) - 21) + 7) // 8
    assert len(h.prepares) == blocks
    assert h.prepares[0][:2] == (min(21, len(expected)), 21)
    assert h.prepares[-1][0] == len(expected) - sum(x[0] for x in h.prepares[:-1])
    assert h.console[0].total == (len(expected) if known else None)
    assert sum(h.console[0].updates) == len(expected) and h.console[0].closed == 1
    assert h.ui[0].total == (blocks + 1 if known else 1)
    assert h.ui[0].updates == [1] * h.ui[0].total
    order = ["delegate", "pick", "load", "device.enter", "writer", "stream", "sync",
             "prepare", "transform", "finish", "committed", "device.exit", "console.close",
             "video.wrap", "wrapped", "ui.complete"]
    assert [h.events.index(event) for event in order] == sorted(h.events.index(event) for event in order)
    assert h.events[-1] == "ui.complete"
    if decoder == "vae":
        assert h.loads[0][0] == [h.transformer]
        assert h.events.index("cat") < h.events.index("process_out") < h.events.index("vae") < h.events.index("postprocess")
    else:
        assert h.loads[0][0] == [h.transformer, h.decoder]


@pytest.mark.parametrize("decoder,color", [("flashdecoder", "none"), ("flashdecoder", "adain"),
                                          ("flashdecoder", "wavelet"), ("vae", "none"), ("vae", "adain"),
                                          ("vae", "wavelet")])
def test_activated_file_dispatch_and_exact_reference_order(activation, make_video, monkeypatch, decoder, color):
    h = activation
    fixture, pixels = make_video(190, start=Fraction(3, 25), duration=Fraction(181, 25),
                                 metadata_count=1, unique_ids=True)
    real_open = frame_reader.av.open
    calls = []
    active = []
    class Container:
        def __init__(self, inner):
            self.inner = inner
        def __getattr__(self, name):
            return getattr(self.inner, name)
        def decode(self, stream):
            calls.append(stream.type)
            yield from self.inner.decode(stream)
        def close(self):
            assert active == [self]
            self.inner.close()
            active.pop()
    def tracked_open(*args, **kwargs):
        assert not active
        container = Container(real_open(*args, **kwargs))
        active.append(container)
        calls.append("open")
        return container
    monkeypatch.setattr(frame_reader.av, "open", tracked_open)
    # Use an actual borrowed buffer to exercise serial audio/inference/replay.
    with BytesIO(fixture.path.read_bytes()) as source:
        video = h.VideoFromFile(source, fixture.start, fixture.duration)
        output = h.execute(video=video, decoder=decoder, color_fix=color, encoder="auto", fps=99)
        assert not source.closed
    assert_success(h, output, pixels[3:184], color=color, fps=Fraction(25), known=False, decoder=decoder)
    assert video.trim_calls == video.rate_calls == 1
    assert video.source_calls == (3 if decoder == "vae" and color != "none" else 2)
    # Silent media: one audio probe (no decode), exactly one inference
    # traversal and only corrected VAE replays. No count-first traversal.
    assert calls == ["open", "open", "video"] + (["open", "video"] if decoder == "vae" and color != "none" else [])
    assert not active
    assert h.encoders == [("auto", 32, 32, Fraction(25))]
    assert h.writers[0].encoder == "h264" and h.writers[0].audio is None


@pytest.mark.parametrize("component", [False, True])
@pytest.mark.parametrize("decoder,color", [("flashdecoder", "none"), ("vae", "wavelet")])
def test_activated_array_and_component_input(activation, component, decoder, color):
    h = activation
    pixels = np.arange(30 * 2 * 3 * 3, dtype=np.int64).astype(np.uint8).reshape(30, 2, 3, 3)
    images = Tensor(pixels.astype(np.float32) / 255)
    samples = np.arange(16, dtype=np.float64).reshape(1, 2, 8)
    fps = Fraction(24000, 1001)
    if component:
        parts = SimpleNamespace(images=images, frame_rate=fps,
                                audio={"waveform": Tensor(samples), "sample_rate": 48000})
        video = SimpleNamespace(get_components=lambda: (h.event("components") or parts))
        output = h.execute(video=video, fps=99, decoder=decoder, color_fix=color)
    else:
        output = h.execute(images=images, fps=float(fps), decoder=decoder, color_fix=color)
    assert_success(h, output, pixels, color=color, fps=fps, known=True, decoder=decoder)
    assert h.encoders == [("h264", 6, 4, fps)]
    if component:
        audio, rate = h.writers[0].audio
        assert rate == 48000 and audio.dtype == np.float32
        np.testing.assert_array_equal(audio, samples[0].astype(np.float32))
        assert h.events.count("components") == 1
    else:
        assert h.writers[0].audio is None


@pytest.mark.parametrize("budget,requested,chunk,offload", [
    (3000000, False, 0, False),
    (2300000, False, 4, False),
    (1500000, False, 4, True),
    (2000000, True, 0, True),
    (1000000, False, None, None),
])
def test_activation_budget_and_kv_policy(activation, budget, requested, chunk, offload):
    h = activation
    h.budget = budget
    images = Tensor(np.zeros((1, 2, 3, 3), dtype=np.float32))
    if chunk is None:
        with pytest.raises(ValueError, match="needs about"):
            h.execute(images=images, kv_offload=requested)
        assert not h.loads and not h.writers and not h.streams
    else:
        h.execute(images=images, kv_offload=requested)
        assert h.transformer.model.lq_proj.chunk == chunk
        expected = int(2.6 * 1024 * 1024) - (66 * 2 * 3072 * 2 if offload else 0) - (
            int(0.66 * 1024 * 1024) if chunk else 0)
        assert h.loads == [([h.transformer, h.decoder], expected)]
        storage = h.streams[0][2]
        assert (storage.type if storage is not None else None) == ("cpu" if offload else None)


@pytest.mark.parametrize("phase", ["rate", "transform", "put", "committed", "wrapped"])
def test_activated_cancellation_and_cleanup(activation, make_video, phase):
    h = activation
    fixture, _ = make_video(30)
    video = h.VideoFromFile(str(fixture.path))
    h.cancel_at = phase
    with pytest.raises(Cancelled) as caught:
        h.execute(video=video, color_fix="adain")
    assert caught.value is h.error and "ui.complete" not in h.events
    assert not h.in_device
    if phase == "rate":
        assert not h.loads and not h.writers and video.source_calls == 0
    else:
        writer, = h.writers
        assert not writer.path.exists()
        assert writer.abort_calls == (0 if writer.committed else 1)
        assert h.console[0].closed == 1
    fixture.path.unlink()


def test_node_validations_and_schema_defaults(activation):
    h = activation
    execute = h.nodes.ReCaVSRUpscale.execute
    images = Tensor(np.zeros((1, 2, 3, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="one of the two"):
        execute(h.model, 2, "none", 42, "flashdecoder")
    with pytest.raises(ValueError, match="one of the two"):
        execute(h.model, 2, "none", 42, "flashdecoder", video=object(), images=images)
    with pytest.raises(ValueError, match="needs the Wan"):
        execute(h.model, 2, "none", 42, "vae", images=images)
    assert not h.loads and not h.writers
    schema = h.nodes.ReCaVSRUpscale.define_schema()
    assert schema["node_id"] == "ReCaVSRUpscale"
    defaults = {entry["name"]: entry.get("default") for entry in schema["inputs"]}
    assert defaults["encoder"] == "auto" and defaults["seed"] == 42
    assert defaults["scale"] == 4.0 and defaults["decoder"] == "flashdecoder"
    assert defaults["color_fix"] == "none" and defaults["kernels"] == "fast"
    assert defaults["kv_offload"] is False and defaults["fps"] == 30.0
    assert inspect.signature(execute).parameters["encoder"].default == "h264"


def test_activated_empty_array_never_configures_runtime(activation):
    h = activation
    images = Tensor(np.zeros((0, 2, 3, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="No decodable video frames"):
        h.execute(images=images)
    assert not h.loads and not h.writers and not h.ui

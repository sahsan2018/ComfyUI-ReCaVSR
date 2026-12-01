"""Exercise production orchestration with small deterministic tensor substitutes.

Only model/tensor operations, progress/UI, and the encoder boundary are faked.
Real DecodedBlock, array cursor, digest and replay implementations are used.
"""
from contextlib import contextmanager
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace
import weakref

import numpy as np
import pytest

from recavsr import pipeline
from recavsr.input_source import PreparedInput, prepare_array_input, prepare_file_input
from recavsr.video_io import CommittedOutput


def source_pixels(start, count):
    ids = np.arange(start, start + count, dtype=np.uint32)
    frames = np.zeros((count, 2, 3, 3), dtype=np.uint8)
    for channel in range(3):
        frames[..., channel] = ((ids >> (8 * channel)) & 255)[:, None, None]
    return frames


def frame_ids(frames):
    pixels = frames[:, 0, 0].astype(np.uint32)
    return (pixels[:, 0] + (pixels[:, 1] << 8) + (pixels[:, 2] << 16)).tolist()


class Cancelled(BaseException):
    pass


class Cursor:
    """Fresh bounded RGB8 blocks, no full backing array, track ownership."""

    def __init__(self, count, events, *, replay=False, mutation=None):
        self.total = count
        self.decoded_count = 0
        self.eof = self.failed = self.closed = False
        self.previous = None
        self.events = events
        self.label = "replay" if replay else "input"
        self.mutation = mutation if replay else None
        self.calls = []
        self.close_calls = 0

    def read(self, limit):
        assert not self.closed
        if self.previous is not None:
            assert self.previous() is None, "previous source/reference array still live"
        self.calls.append(limit)
        self.events.append(self.label + ".read")
        total = self.total + (1 if self.mutation == "extra" else -1 if self.mutation == "short" else 0)
        take = min(limit, total - self.decoded_count)
        if take <= 0:
            self.eof = True
            return None
        frames = source_pixels(self.decoded_count, take)
        if self.mutation == "pixel" and self.decoded_count <= 1 < self.decoded_count + take:
            frames[1 - self.decoded_count, 1, 1, 2] ^= 1
        if self.mutation == "geometry":
            frames = frames[:, :1].copy()
        self.previous = weakref.ref(frames)
        self.decoded_count += take
        self.eof = self.decoded_count == total
        return frames

    def close(self):
        self.close_calls += 1
        assert self.close_calls == 1
        self.closed = True
        self.events.append(self.label + ".close")


class Writer:
    def __init__(self, harness):
        self.h = harness
        self.path = harness.path
        self.path.write_bytes(b"partial")
        stat = self.path.stat()
        self.identity = (stat.st_dev, stat.st_ino)
        self.submitted_count = self.encoded_count = 0
        self.committed = False
        self.abort_calls = 0
        self.ids = []

    @property
    def committed_output(self):
        return CommittedOutput(str(self.path), self.identity) if self.committed else None

    def put(self, pixels):
        self.h.event("put")
        self.ids.extend(frame_ids(pixels))
        self.submitted_count += len(pixels)

    def finish(self):
        self.h.event("finish.before")
        self.encoded_count = self.submitted_count
        self.committed = True
        self.h.event("finish.after")

    def abort(self):
        assert self.h.in_device
        assert not self.committed
        self.abort_calls += 1
        self.h.event("abort")
        if self.path.exists():
            self.path.unlink()


class Harness:
    def __init__(self, path, count, decoder="flashdecoder", color="none", *,
                 known=False, mutation=None, scale=2):
        self.path = path
        self.count = count
        self.decoder, self.color, self.scale = decoder, color, scale
        self.events = []
        self.cursors = []
        self.writer = None
        self.in_device = False
        self.sessions = 0
        self.blocks = []
        self.decoded_chunks = []
        self.drained = 0
        self.refs = []
        self.progress_updates = []
        self.stats = None
        self.progress_closed = False
        self.progress_total = None
        self.fail = {}
        self.arm = None
        self.pending = None
        self.bad = None
        self.geometry = None
        self.mutation = mutation
        self.vae_start = 0
        self.primary = Cancelled("primary")
        self.prepared = PreparedInput(Fraction(25), (np.zeros((1, 8), dtype=np.float32), 48000),
                                      count if known else None, self.open, not known)

    def event(self, name):
        self.events.append(name)
        if name == self.arm:
            self.pending = self.primary
        if name in self.fail:
            raise self.fail[name]

    def cancel(self):
        if self.pending is not None:
            error, self.pending = self.pending, None
            raise error

    def open(self):
        self.event("open")
        if self.cursors:
            assert self.cursors[-1].closed
        cursor = Cursor(self.count, self.events, replay=bool(self.cursors), mutation=self.mutation)
        original_read, original_close = cursor.read, cursor.close

        def read(limit):
            self.event(cursor.label + ".before_read")
            result = original_read(limit)
            self.event(cursor.label + ".after_read")
            return result

        def close():
            original_close()
            self.event(cursor.label + ".close.after")

        cursor.read, cursor.close = read, close
        self.cursors.append(cursor)
        return cursor

    def track_prepared(self, prepared):
        def open_actual():
            cursor = prepared.open_reader()
            self.cursors.append(cursor)
            return cursor
        self.prepared = replace(prepared, open_reader=open_actual)

    @contextmanager
    def device(self):
        self.event("device.enter")
        self.in_device = True
        try:
            yield
        finally:
            self.in_device = False
            self.event("device.exit")

    def make_writer(self, fps, audio, check_cancel):
        assert self.in_device and fps == self.prepared.fps and audio is self.prepared.audio
        assert check_cancel == self.cancel
        self.event("writer")
        self.writer = Writer(self)
        return self.writer

    def make_sessions(self):
        assert self.in_device and self.writer is not None
        self.event("sessions")
        self.sessions += 1
        return SimpleNamespace(step=self.transform), (
            SimpleNamespace(step=self.decode) if self.decoder == "flashdecoder" else None)

    def make_runtime(self, geometry, prepared):
        assert prepared is self.prepared
        assert not self.in_device and len(self.cursors) == 1
        self.event("configure")
        self.geometry = geometry
        return pipeline.Runtime(2, np.dtype("uint8"), self.device, self.make_writer,
                                self.make_sessions, self.prepare, self.sync, self.cpu,
                                self.vae, self.finish_flash, self.finish_vae)

    def sync(self):
        self.event("sync")

    def prepare(self, frames, valid, length):
        self.event("prepare")
        ids = frame_ids(frames)
        self.blocks.append((ids, valid, length))
        h, w = self.geometry.padded
        # A small LQ surrogate carries exact frame IDs, padding repeats last.
        padded = ids + [ids[-1]] * (length - valid)
        result = np.broadcast_to(np.array(padded)[None, None, :, None, None], (1, 3, length, h, w))
        if self.bad == "lq":
            return result[:, :, :-1]
        return result

    def transform(self, lq):
        self.event("transform")
        length = 6 if len(self.blocks) == 1 else 2
        h, w = self.geometry.padded
        result = np.zeros((1, 2, length, h // 16, w // 16), dtype=np.float32)
        if self.bad == "latent":
            return result[:, :, :-1]
        return result

    def decode(self, latent, lq):
        cadence = [1, 4, 4, 4, 4, 4] if len(self.blocks) == 1 else [4, 4]
        if self.bad == "short":
            cadence = cadence[:-1]
        if self.bad == "excess":
            cadence.append(4)
        if self.bad == "cadence":
            cadence = [4, 1, 4, 4, 4, 4]
        if self.bad == "body_cadence" and len(self.blocks) > 1:
            cadence = [3, 5]
        h, w = self.geometry.padded
        offset = 0
        try:
            for count in cadence:
                self.event("decode.next")
                self.decoded_chunks.append(count)
                raw = np.broadcast_to(lq[:, :1, offset:offset + count, :1, :1],
                                      (1, 3, count, h, w)) if offset + count <= lq.shape[2] else np.zeros((1, 3, count, h, w))
                offset += count
                if self.bad == "flash_geometry":
                    raw = raw[..., :-1]
                if self.bad == "flash_batch":
                    raw = np.repeat(raw, 2, axis=0)
                yield raw
            self.event("decode.drained")
            self.drained += 1
        finally:
            self.event("decode.close")

    def cpu(self, latent):
        self.event("cpu")
        return latent.copy()

    def vae(self, latents):
        self.event("vae")
        assert self.cursors[0].closed
        n = 4 * sum(a.shape[2] for a in latents) - 3
        h, w = self.geometry.padded
        result = np.broadcast_to((self.vae_start + np.arange(n))[None, :, None, None, None], (1, n, h, w, 3))
        if self.bad == "vae_short":
            return result[:, :-1]
        if self.bad == "vae_excess":
            return np.concatenate((result, result[:, :1]), axis=1)
        if self.bad == "vae_geometry":
            return result[:, :, :-1]
        if self.bad == "vae_batch":
            return np.repeat(result, 2, axis=0)
        if self.bad == "vae_channels":
            return result[..., :2]
        return result

    def finish(self, ids, references, color):
        self.event("postprocess")
        if color == "none":
            assert references is None
        else:
            assert frame_ids(references) == ids
            self.refs.extend(frame_ids(references))
        height, width = self.geometry.size
        result = np.broadcast_to(source_pixels(ids[0], len(ids))[:, :1, :1], (len(ids), height, width, 3)).copy()
        if self.bad == "rgb8_dtype":
            return result.astype(np.float32)
        if self.bad == "rgb8_count":
            return result[:-1]
        return result

    def finish_flash(self, raw, take, references, color):
        return self.finish(raw[0, 0, :take, 0, 0].tolist(), references, color)

    def finish_vae(self, raw, start, take, references, color):
        return self.finish(raw[0, start:start + take, 0, 0, 0].tolist(), references, color)

    def make_progress(self, known, ui_total):
        self.event("progress.create")
        assert known == self.prepared.known_frames
        self.progress_total = ui_total
        return SimpleNamespace(block=self.progress, close=self.close_progress, complete=self.complete)

    def progress(self, number, valid, processed, t, d):
        self.event("progress.block")
        assert not self.progress_closed
        self.progress_updates.append((number, valid, processed))

    def close_progress(self):
        assert not self.progress_closed
        self.progress_closed = True
        self.event("progress.close")

    def wrap(self, path):
        self.event("wrap")
        assert not self.in_device and self.progress_closed and all(c.closed for c in self.cursors)
        assert path == str(self.path) and self.writer.committed and self.path.exists()
        return ("NodeOutput", path)

    def complete(self, stats):
        assert self.progress_closed and self.writer.committed and not self.in_device
        self.event("complete")
        self.stats = stats

    def run(self):
        return pipeline.run_upscale(
            self.prepared, scale=self.scale, decoder=self.decoder, color_fix=self.color,
            make_runtime=self.make_runtime, make_progress=self.make_progress,
            wrap_output=self.wrap, check_cancel=self.cancel)


@pytest.mark.parametrize("count", [1, 20, 21, 22, 28, 29, 30, 37, 601])
@pytest.mark.parametrize("color", ["none", "adain", "wavelet"])
def test_flash_exact_frames_sessions_drainage_and_ownership(tmp_path, count, color):
    h = Harness(tmp_path / "out.mp4", count, color=color)
    assert h.run() == ("NodeOutput", str(h.path))
    assert h.path.exists() and h.writer.ids == list(range(count))
    assert h.sessions == 1 and len(h.cursors) == 1
    assert h.cursors[0].close_calls == 1
    assert h.refs == ([] if color == "none" else list(range(count)))
    assert h.geometry == pipeline.Geometry((2, 3), (4, 6), (32, 32))
    expected_blocks = 1 + (max(0, count - 21) + 7) // 8
    assert h.drained == expected_blocks == h.stats.blocks
    assert h.decoded_chunks == [1, 4, 4, 4, 4, 4] + [4, 4] * (expected_blocks - 1)
    assert h.stats.frames == h.stats.submitted == h.stats.encoded == count
    assert h.stats.raw_frames == 21 + 8 * (expected_blocks - 1)
    assert h.stats.latent_frames == 6 + 2 * (expected_blocks - 1)
    assert h.progress_total == 1
    assert h.progress_updates[-1][-1] == count
    assert h.events.index("input.read") < h.events.index("configure") < h.events.index("device.enter")
    assert h.events.index("device.enter") < h.events.index("writer") < h.events.index("sessions")
    assert h.events.index("input.close") < h.events.index("finish.before")
    assert h.events.index("device.exit") < h.events.index("progress.close") < h.events.index("wrap") < h.events.index("complete")
    assert all(len(ids) == valid and 0 < valid <= length for ids, valid, length in h.blocks)


@pytest.mark.parametrize("count", [1, 21, 22, 30, 37])
@pytest.mark.parametrize("color", ["none", "adain", "wavelet"])
@pytest.mark.parametrize("known", [False, True])
def test_vae_replay_only_when_needed(tmp_path, monkeypatch, count, color, known):
    h = Harness(tmp_path / "out.mp4", count, decoder="vae", color=color, known=known)
    if color == "none" or known:
        monkeypatch.setattr(pipeline, "RGB8Digest", lambda: pytest.fail("unexpected inference digest"))
    h.run()
    assert h.writer.ids == list(range(count)) and h.sessions == 1
    assert h.stats.frames == h.stats.submitted == h.stats.encoded == count
    assert len(h.cursors) == (1 if color == "none" else 2)
    assert h.refs == ([] if color == "none" else list(range(count)))
    assert h.events.index("input.close") < h.events.index("vae")
    if color != "none":
        assert h.events.index("vae") < h.events.index("replay.read")
        assert h.events.index("replay.close") < h.events.index("finish.before")
    assert h.progress_total == (h.stats.blocks + 1 if known else 1)
    assert not h.decoded_chunks and h.stats.raw_frames == 4 * h.stats.latent_frames - 3


@pytest.mark.parametrize("decoder", ["flashdecoder", "vae"])
@pytest.mark.parametrize("color", ["none", "adain", "wavelet"])
def test_actual_array_preparation_and_replay(tmp_path, decoder, color):
    h = Harness(tmp_path / "out.mp4", 30, decoder=decoder, color=color, known=True)
    h.track_prepared(prepare_array_input(
        SimpleNamespace(frames=source_pixels(0, 30), fps=Fraction(25), audio=None), h.cancel))
    h.run()
    assert h.writer.ids == list(range(30)) and h.progress_total == 4
    assert h.refs == ([] if color == "none" else list(range(30)))
    assert len(h.cursors) == (2 if decoder == "vae" and color != "none" else 1)
    assert all(cursor.closed for cursor in h.cursors)


@pytest.mark.parametrize("mutation", ["short", "extra", "geometry", "pixel"])
def test_replay_mismatch_aborts_before_commit(tmp_path, mutation):
    h = Harness(tmp_path / "out.mp4", 30, decoder="vae", color="adain", mutation=mutation)
    with pytest.raises(ValueError):
        h.run()
    assert h.writer.abort_calls == 1 and not h.path.exists()
    assert "finish.before" not in h.events and "complete" not in h.events
    assert len(h.cursors) == 2 and all(c.close_calls == 1 for c in h.cursors)


@pytest.mark.parametrize("bad", ["lq", "latent", "short", "excess", "cadence", "flash_geometry",
                                "flash_batch", "rgb8_dtype", "rgb8_count"])
def test_invalid_flash_output_is_not_truncated_into_success(tmp_path, bad):
    # One real frame ensures that failures in the padded tail still matter.
    h = Harness(tmp_path / "out.mp4", 1)
    h.bad = bad
    with pytest.raises(ValueError):
        h.run()
    assert h.writer.abort_calls == 1 and not h.path.exists()
    assert not h.writer.committed and "complete" not in h.events
    if bad not in ("lq", "latent"):
        assert h.events.count("decode.close") == 1


@pytest.mark.parametrize("bad", ["vae_short", "vae_excess", "vae_geometry", "vae_batch",
                                "rgb8_dtype", "rgb8_count"])
def test_invalid_vae_output_aborts(tmp_path, bad):
    h = Harness(tmp_path / "out.mp4", 22, decoder="vae", color="wavelet")
    h.bad = bad
    with pytest.raises(ValueError):
        h.run()
    assert h.writer.abort_calls == 1 and not h.path.exists()
    assert not h.writer.committed
    if bad.startswith("vae_"):
        assert len(h.cursors) == 1 and not h.writer.ids


def test_empty_input_rejected_before_configuration(tmp_path):
    h = Harness(tmp_path / "out.mp4", 0)
    with pytest.raises(ValueError, match="No decodable video frames"):
        h.run()
    assert h.writer is None and "configure" not in h.events
    assert h.cursors[0].close_calls == 1


def test_long_flash_block_ownership(tmp_path):
    h = Harness(tmp_path / "out.mp4", 10001, color="wavelet")
    h.run()
    assert h.writer.ids == list(range(10001))
    assert h.cursors[0].previous() is None
    assert max(h.cursors[0].calls) == 21
    assert h.stats.blocks == 1249


@pytest.mark.parametrize("phase", ["open", "input.before_read", "input.after_read", "configure", "progress.create",
                                  "device.enter", "writer", "sessions", "sync", "prepare", "transform",
                                  "decode.next", "postprocess", "put", "decode.drained", "progress.block",
                                  "input.close.after", "finish.before", "finish.after",
                                  "device.exit", "progress.close", "wrap", "complete"])
def test_primary_failure_and_output_handoff(tmp_path, phase):
    h = Harness(tmp_path / "out.mp4", 30, color="adain")
    h.fail[phase] = h.primary
    with pytest.raises(Cancelled) as caught:
        h.run()
    assert caught.value is h.primary
    assert not h.path.exists()
    assert all(c.close_calls == 1 for c in h.cursors)
    assert not h.in_device
    if h.writer is not None:
        assert h.writer.abort_calls == (0 if h.writer.committed else 1)
    if phase not in ("complete",):
        assert "complete" not in h.events


@pytest.mark.parametrize("phase", ["input.after_read", "configure", "writer", "sessions", "sync",
                                  "transform", "decode.next", "put", "decode.drained", "progress.block",
                                  "input.close.after", "finish.after", "device.exit", "progress.close",
                                  "wrap", "complete"])
def test_cooperative_cancellation_preserves_primary_and_cleans(tmp_path, phase):
    h = Harness(tmp_path / "out.mp4", 30, color="wavelet")
    h.arm = phase
    with pytest.raises(Cancelled) as caught:
        h.run()
    assert caught.value is h.primary
    assert not h.path.exists() and all(c.close_calls == 1 for c in h.cursors)
    if h.writer is not None:
        assert h.writer.abort_calls == (0 if h.writer.committed else 1)
    if phase != "complete":
        assert "complete" not in h.events


@pytest.mark.parametrize("phase", ["cpu", "vae", "replay.before_read", "replay.after_read",
                                  "replay.close.after", "postprocess"])
def test_vae_failure_cleans_inference_and_replay(tmp_path, phase):
    h = Harness(tmp_path / "out.mp4", 30, decoder="vae", color="adain")
    h.fail[phase] = h.primary
    with pytest.raises(Cancelled) as caught:
        h.run()
    assert caught.value is h.primary and h.writer.abort_calls == 1
    assert not h.path.exists() and all(c.close_calls == 1 for c in h.cursors)


def test_secondary_cleanup_failures_preserve_primary_and_uncommitted_path(tmp_path, monkeypatch):
    h = Harness(tmp_path / "out.mp4", 30)
    h.fail.update({"transform": h.primary, "abort": OSError("unresolved Writer"),
                   "device.exit": OSError("context"), "progress.close": OSError("progress"),
                   "input.close.after": OSError("reader")})
    monkeypatch.setattr(pipeline.log, "error", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("logging")))
    with pytest.raises(Cancelled) as caught:
        h.run()
    assert caught.value is h.primary
    assert h.writer.abort_calls == 1 and h.path.exists()
    assert h.path.read_bytes() == b"partial"
    assert h.cursors[0].close_calls == 1 and h.progress_closed


@pytest.mark.parametrize("phase", ["wrap", "complete"])
@pytest.mark.parametrize("replacement", ["other", "missing"])
def test_postcommit_cleanup_preserves_replacement_or_missing(tmp_path, phase, replacement):
    h = Harness(tmp_path / "out.mp4", 30)
    original = tmp_path / "original.mp4"

    def fail(*args):
        # Rename original (keep inode alive) before installing a replacement.
        h.path.rename(original)
        if replacement == "other":
            h.path.write_bytes(b"not ours")
        raise h.primary

    setattr(h, phase, fail)
    with pytest.raises(Cancelled) as caught:
        h.run()
    assert caught.value is h.primary and h.writer.committed and not h.writer.abort_calls
    assert original.exists()
    if replacement == "other":
        assert h.path.read_bytes() == b"not ours"
    else:
        assert not h.path.exists()


def test_commit_replacement_without_callback_failure_is_rejected(tmp_path):
    h = Harness(tmp_path / "out.mp4", 30)
    original = tmp_path / "original.mp4"
    def wrap(path):
        h.path.rename(original)
        h.path.write_bytes(b"not ours")
        return ("NodeOutput", path)
    h.wrap = wrap
    with pytest.raises(RuntimeError, match="identity changed"):
        h.run()
    assert h.path.read_bytes() == b"not ours" and original.exists()
    assert h.writer.committed and h.writer.abort_calls == 0


@pytest.mark.parametrize("decoder,color", [("flashdecoder", "adain"), ("vae", "none"), ("vae", "wavelet")])
def test_generated_file_actual_eof_pipeline(tmp_path, make_video, decoder, color):
    video, expected = make_video(40, start=Fraction(3, 25), duration=Fraction(30, 25),
                                 metadata_count=1, unique_ids=True)
    h = Harness(tmp_path / "out.mp4", 30, decoder=decoder, color=color)
    h.track_prepared(prepare_file_input(video, h.cancel))
    h.vae_start = 3
    h.run()
    assert h.writer.ids == list(range(3, 33))
    assert h.refs == ([] if color == "none" else list(range(3, 33)))
    assert video.count_calls == 0 and h.stats.frames == 30
    assert len(h.cursors) == (2 if decoder == "vae" and color != "none" else 1)
    assert all(cursor.close_succeeded for cursor in h.cursors)



def test_flash_none_does_not_lookup_references_or_hash(tmp_path, monkeypatch):
    from recavsr.blocks import DecodedBlock
    monkeypatch.setattr(DecodedBlock, "references", lambda *args: pytest.fail("unnecessary reference lookup"))
    monkeypatch.setattr(pipeline, "RGB8Digest", lambda: pytest.fail("unnecessary digest"))
    h = Harness(tmp_path / "out.mp4", 30)
    h.run()
    assert h.writer.ids == list(range(30)) and len(h.cursors) == 1


@pytest.mark.parametrize("bad", ["submitted", "encoded", "not_committed"])
def test_writer_count_or_commit_mismatch_rejects_success(tmp_path, bad):
    h = Harness(tmp_path / "out.mp4", 30)
    original = h.make_writer

    def make_writer(*args):
        writer = original(*args)
        put, finish = writer.put, writer.finish
        def wrong_put(pixels):
            put(pixels)
            writer.submitted_count -= 1
        def wrong_finish():
            finish()
            if bad == "encoded":
                writer.encoded_count -= 1
            else:
                writer.committed = False
        if bad == "submitted":
            writer.put = wrong_put
        else:
            writer.finish = wrong_finish
        return writer

    h.make_writer = make_writer
    with pytest.raises(ValueError, match="accounting mismatch|did not commit"):
        h.run()
    assert not h.path.exists() and "wrap" not in h.events and "complete" not in h.events


def test_device_context_cannot_suppress_primary(tmp_path):
    h = Harness(tmp_path / "out.mp4", 30)
    exits = []
    class Context:
        def __enter__(self):
            h.in_device = True
        def __exit__(self, kind, error, tb):
            assert h.writer.abort_calls == 1
            h.in_device = False
            exits.append(error)
            return True
    h.device = Context
    h.fail["transform"] = h.primary
    with pytest.raises(Cancelled) as caught:
        h.run()
    assert caught.value is h.primary and exits == [h.primary]
    assert not h.path.exists()


def test_unverifiable_committed_identity_preserves_file(tmp_path):
    h = Harness(tmp_path / "out.mp4", 30)
    original = h.make_writer
    def make_writer(*args):
        writer = original(*args)
        writer.identity = None
        return writer
    h.make_writer = make_writer
    with pytest.raises(RuntimeError, match="identity unavailable"):
        h.run()
    assert h.path.exists() and "wrap" not in h.events and "complete" not in h.events


@pytest.mark.parametrize("bad", ["wrong_known_count", "reader_not_eof", "reader_count"])
def test_input_count_mismatch_prevents_commit(tmp_path, bad):
    h = Harness(tmp_path / "out.mp4", 30)
    if bad == "wrong_known_count":
        h.prepared = replace(h.prepared, known_frames=31)
    else:
        original = h.prepared.open_reader
        def open_reader():
            cursor = original()
            read = cursor.read
            def wrong_read(limit):
                result = read(limit)
                if cursor.eof:
                    if bad == "reader_count":
                        cursor.decoded_count += 1
                    else:
                        cursor.eof = False
                return result
            cursor.read = wrong_read
            return cursor
        h.prepared = replace(h.prepared, open_reader=open_reader)
    with pytest.raises(ValueError, match="input EOF/count mismatch"):
        h.run()
    assert not h.path.exists() and h.writer.abort_calls == 1
    assert "finish.before" not in h.events


def test_decoder_iterator_closed_if_postprocessing_fails(tmp_path):
    h = Harness(tmp_path / "out.mp4", 30)
    h.fail["postprocess"] = h.primary
    with pytest.raises(Cancelled) as caught:
        h.run()
    assert caught.value is h.primary
    assert h.events.count("decode.close") == 1 and h.drained == 0
    assert h.events.index("decode.close") < h.events.index("abort")



def test_body_cadence_rejected_despite_correct_aggregate(tmp_path):
    h = Harness(tmp_path / "out.mp4", 22, color="adain")
    h.bad = "body_cadence"
    with pytest.raises(ValueError, match="FlashDecoder chunk shape"):
        h.run()
    assert h.writer.ids == list(range(21))
    assert h.drained == 1 and h.writer.abort_calls == 1
    assert not h.path.exists() and "finish.before" not in h.events


@pytest.mark.parametrize("color", ["none", "adain"])
def test_vae_channel_count_rejected_before_postprocessing(tmp_path, color):
    h = Harness(tmp_path / "out.mp4", 22, decoder="vae", color=color)
    h.bad = "vae_channels"
    with pytest.raises(ValueError, match="VAE output shape"):
        h.run()
    assert not h.writer.ids and len(h.cursors) == 1
    assert "postprocess" not in h.events and "finish.before" not in h.events
    assert h.writer.abort_calls == 1 and not h.path.exists()


@pytest.mark.parametrize("count", [29, 30, 37])
def test_flash_per_block_temporaries_released_before_next_read(tmp_path, count):
    h = Harness(tmp_path / "out.mp4", count, color="wavelet")
    refs = {}
    checks = []

    def track(kind, value):
        refs[kind] = weakref.ref(value)
        return value

    original_prepare, original_transform = h.prepare, h.transform
    original_decode, original_finish = h.decode, h.finish_flash

    def prepare(*args):
        return track("lq", original_prepare(*args))

    def transform(*args):
        return track("latent", original_transform(*args))

    def decode(*args):
        # Track the actual generator returned to the pipeline and every raw
        # chunk. The wrapper holds the inner iterator only during decoding.
        def chunks():
            yield from (track("raw", raw) for raw in original_decode(*args))
        return track("generator", chunks())

    def finish(raw, take, references, color):
        track("reference", references)
        return track("rgb8", original_finish(raw, take, references, color))

    def open_reader():
        cursor = h.open()
        read = cursor.read
        def checked_read(limit):
            if refs:
                assert set(refs) == {"lq", "latent", "generator", "raw", "reference", "rgb8"}
                assert all(ref() is None for ref in refs.values()), [
                    kind for kind, ref in refs.items() if ref() is not None]
                checks.append(cursor.decoded_count)
                refs.clear()
            return read(limit)
        cursor.read = checked_read
        return cursor

    h.prepare, h.transform, h.decode, h.finish_flash = prepare, transform, decode, finish
    h.prepared = replace(h.prepared, open_reader=open_reader)
    h.run()
    assert h.writer.ids == list(range(count))
    assert checks == ([21, 29] if count in (29, 30) else [21, 29, 37])
    # Short final blocks do not require another native read; still release
    # their temporaries by successful return.
    assert all(ref() is None for ref in refs.values())


@pytest.mark.parametrize("real_link", [False, True], ids=["simulated", "native"])
def test_rollback_does_not_follow_link_to_committed_inode(tmp_path, monkeypatch, real_link):
    import os

    h = Harness(tmp_path / "out.mp4", 22)
    original = tmp_path / "original.mp4"
    calls = []
    real_stat = os.stat

    def wrap(path):
        h.path.rename(original)
        if real_link:
            h.path.symlink_to(original)
        else:
            h.path.write_bytes(b"simulated link")
        raise h.primary

    if real_link:
        # Permission probe before invoking the pipeline so a skip cannot
        # conceal a cleanup failure.
        probe = tmp_path / "link-probe"
        try:
            probe.symlink_to(original)
        except (OSError, NotImplementedError):
            pytest.skip("symlink creation not permitted")
        probe.unlink()

    def stat(path, *args, **kwargs):
        if os.fspath(path) == str(h.path) and original.exists():
            follow = kwargs.get("follow_symlinks", True)
            calls.append(follow)
            if not real_link:
                return real_stat(original if follow else h.path)
        return real_stat(path, *args, **kwargs)

    h.wrap = wrap
    with monkeypatch.context() as mp:
        mp.setattr(pipeline.os, "stat", stat)
        with pytest.raises(Cancelled) as caught:
            h.run()
    assert caught.value is h.primary
    assert calls == [False]
    assert original.exists() and h.path.exists()
    if real_link:
        assert h.path.is_symlink()
    else:
        assert h.path.read_bytes() == b"simulated link"
    assert not h.writer.abort_calls

"""Child-only Writer cases; no Torch or native GPU required.

The ordinary CPU suite invokes groups in disposable subprocesses. Use real
PyAV for success/file coverage and inject only at explicit failure boundaries.
"""
from fractions import Fraction
import gc
import os
import sys
import threading
from types import SimpleNamespace
import weakref

import av
import numpy as np
import pytest

from recavsr import video_io as vio


class Cancelled(BaseException):
    pass


class Transfer:
    """Controlled stand-in for the native transfer boundary, not a Writer."""
    def __init__(self, device, width, height, chunk):
        self.device_key = device if isinstance(device, int) else None
        self.shape = (chunk, height, width, 3)
        self.settles = 0
        self.copies = 0
        self.waits = 0

    def allocate(self):
        return np.empty(self.shape, dtype=np.uint8)

    def start(self):
        pass

    def validate(self, frames):
        if (not isinstance(frames, np.ndarray) or frames.dtype != np.uint8
                or frames.ndim != 4 or frames.shape[1:] != self.shape[1:]
                or not 1 <= len(frames) <= self.shape[0]):
            raise ValueError("invalid RGB8 batch")
        return len(frames)

    def copy(self, slot):
        self.copies += 1
        slot.possible = self.device_key is not None
        slot.buffer[:slot.count] = slot.source

    def wait(self, slot):
        self.waits += 1

    def array(self, slot):
        return slot.buffer[:slot.count]

    def settle(self):
        self.settles += 1


@pytest.fixture(autouse=True)
def transfer_adapter(monkeypatch):
    monkeypatch.setattr(vio, "TorchTransfers", Transfer)
    # Isolate deliberately unresolved fake resources between cases.
    monkeypatch.setattr(vio, "_ACTIVE", set())
    monkeypatch.setattr(vio, "_QUARANTINED", {})
    monkeypatch.setattr(vio, "_UNACKNOWLEDGED", [])


def batch(n=4, value=90):
    return np.full((n, 16, 16, 3), value, dtype=np.uint8)


def create(path, **kwargs):
    return vio.Writer(path, 16, 16, Fraction(25), "h264", kwargs.pop("device", "cpu"), **kwargs)


def wait(event):
    assert event.wait(5), "controlled thread rendezvous timed out"


def assert_aborted(writer, path, *, uncertain_container=False):
    assert writer.state == "ABORTED"
    assert writer.committed_output is None
    assert writer._ack.is_set()
    assert not writer.thread.is_alive()
    assert not path.exists()
    assert (writer.container is not None) == uncertain_container
    assert writer._handle is None
    assert (writer in vio._ACTIVE) == uncertain_container


def assert_same_error(writer, error):
    with pytest.raises(type(error)) as caught:
        writer.finish()
    assert caught.value is error
    writer.abort()


class FakeStream:
    def __init__(self, owner, name, layout=None):
        self.owner, self.name = owner, name
        self.layout = SimpleNamespace(name=layout)

    def encode(self, frame=None):
        self.owner.call(self.name + ("_flush" if frame is None else "_encode"))
        return []


class FakeContainer:
    def __init__(self, handle, fail_at=None, error=None):
        self.handle = handle
        self.fail_at, self.error = fail_at, error
        self.calls = []
        self.close_count = 0
        self.writer = None

    def call(self, name):
        self.calls.append((name, threading.current_thread()))
        if name == self.fail_at:
            raise self.error

    def add_stream(self, codec, **kwargs):
        name = "audio" if codec == "aac" else "video"
        self.call("add_" + name)
        return FakeStream(self, name, kwargs.get("layout"))

    def mux(self, packets):
        self.call("mux")

    def close(self):
        if self.writer is not None:
            assert self.writer._ack.is_set()
        self.close_count += 1
        self.call("close")


def fake_output(monkeypatch, *, fail_at=None, error=None):
    containers = []

    def open_fake(handle, mode, *, format):
        assert mode == "w" and format == "mp4"
        assert not handle.closed and handle.seekable()
        container = FakeContainer(handle, fail_at, error)
        containers.append(container)
        return container

    monkeypatch.setattr(vio.av, "open", open_fake)
    return containers


def test_success_real_disk_video_and_audio(tmp_path):
    path = tmp_path / "real.mp4"
    audio = (np.zeros((1, 24960), dtype=np.float32), 48000)
    writer = create(path, audio=audio)
    assert writer.committed_output is None
    identity = writer._identity
    for first in range(0, 13, 4):
        values = [32 + i * 12 for i in range(first, min(first + 4, 13))]
        writer.put(np.stack([batch(1, value)[0] for value in values]))
    writer.close()
    assert writer.state == "FINISHED"
    output = writer.committed_output
    assert output == vio.CommittedOutput(str(path), identity)
    assert output.identity == (path.stat().st_dev, path.stat().st_ino)
    from dataclasses import FrozenInstanceError
    with pytest.raises(FrozenInstanceError):
        output.path = "replacement"
    with pytest.raises(AttributeError):
        writer.committed_output = None
    assert writer.submitted_count == writer.encoded_count == 13
    assert writer._ack.is_set() and not writer.thread.is_alive()
    writer.finish()
    writer.abort()
    assert path.is_file()
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        frames = list(container.decode(stream))
        assert len(frames) == 13 and stream.average_rate == 25
        assert stream.width == stream.height == 16
        actual = [float(f.to_ndarray(format="rgb24").mean()) for f in frames]
        np.testing.assert_allclose(actual, [32 + i * 12 for i in range(13)], atol=5, rtol=0)
    with av.open(str(path)) as container:
        stream = container.streams.audio[0]
        assert stream.rate == 48000 and stream.layout.name == "mono"
        assert sum(f.samples for f in container.decode(stream)) >= 24960
    path.unlink()


def test_success_fifo_and_exact_encoder_input(monkeypatch, tmp_path):
    containers = fake_output(monkeypatch)
    path = tmp_path / "fifo.mp4"
    writer = create(path)
    container = containers[0]
    container.writer = writer
    seen = []
    # PyAV extension class is not patched. Capture at the transfer boundary
    # used by the actual worker before its unchanged from_ndarray call.
    transfer = writer._transfer
    array = transfer.array

    def capture(slot):
        pixels = array(slot)
        seen.extend(int(x[0, 0, 0]) for x in pixels)
        return pixels

    monkeypatch.setattr(transfer, "array", capture)
    for i in range(13):
        writer.put(batch(1, i))
    writer.finish()
    assert seen == list(range(13))
    assert writer.submitted_count == writer.encoded_count == 13
    calls = container.calls
    assert sum(name == "video_encode" for name, _ in calls) == 13
    assert all(thread is writer.thread for name, thread in calls if name == "video_encode")
    assert all(thread is threading.current_thread() for name, thread in calls
               if name in ("video_flush", "close"))
    assert container.close_count == 1 and container.handle.closed
    assert writer._ledger == []
    assert writer not in vio._ACTIVE
    writer.close()
    writer.abort()
    assert container.close_count == 1 and path.exists()
    with pytest.raises(RuntimeError, match="FINISHED"):
        writer.put(batch())


def test_success_explicit_abort_and_following_writer(monkeypatch, tmp_path):
    containers = fake_output(monkeypatch)
    path = tmp_path / "abort.mp4"
    writer = create(path)
    containers[0].writer = writer
    writer.put(batch())
    writer.abort()
    assert_aborted(writer, path)
    writer.abort()
    assert containers[0].close_count == 1
    assert "video_flush" not in [name for name, _ in containers[0].calls]
    with pytest.raises(RuntimeError, match="ABORTED"):
        writer.finish()
    next_path = tmp_path / "healthy.mp4"
    healthy = create(next_path)
    healthy.put(batch(1))
    healthy.finish()
    assert healthy.state == "FINISHED" and next_path.exists()


def test_acquire_existing_file_preserved(tmp_path):
    path = tmp_path / "exists.mp4"
    path.write_bytes(b"not ours")
    with pytest.raises(FileExistsError):
        create(path)
    assert path.read_bytes() == b"not ours"


@pytest.mark.parametrize("target_exists", [False, True], ids=["dangling", "existing"])
def test_acquire_link_preserved(tmp_path, target_exists):
    path = tmp_path / "link.mp4"
    target = tmp_path / "target.mp4"
    if target_exists:
        target.write_bytes(b"not ours")
    try:
        path.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation not permitted on runner")
    with pytest.raises(FileExistsError):
        writer = create(path)
        # If the exclusive-acquisition regression recurs, do not abandon
        # the unexpectedly created Writer and its worker.
        writer.abort()
    assert path.is_symlink()
    if target_exists:
        assert target.read_bytes() == b"not ours"
    else:
        assert not target.exists()


@pytest.mark.parametrize("stage", ["open", "add_video", "add_audio", "allocate", "start", "thread_before", "thread_after"])
def test_acquire_constructor_rollback(monkeypatch, tmp_path, stage):
    path = tmp_path / "constructor.mp4"
    error = Cancelled(stage)
    containers = fake_output(monkeypatch, fail_at=stage, error=error)
    threads = []

    def fail(*args, **kwargs):
        raise error

    if stage == "open":
        monkeypatch.setattr(vio.av, "open", fail)
    elif stage == "allocate":
        original = Transfer.allocate
        allocated = []

        def fail_second(self):
            if allocated:
                raise error
            buffer = original(self)
            allocated.append(weakref.ref(buffer))
            return buffer

        monkeypatch.setattr(Transfer, "allocate", fail_second)
    elif stage == "start":
        monkeypatch.setattr(Transfer, "start", fail)
    elif stage.startswith("thread_"):
        original = threading.Thread.start

        def fail_start(thread):
            threads.append(thread)
            if stage == "thread_after":
                original(thread)
            raise error

        monkeypatch.setattr(threading.Thread, "start", fail_start)
    audio = (np.zeros((1, 480), dtype=np.float32), 48000) if stage == "add_audio" else None
    with pytest.raises(Cancelled) as caught:
        create(path, audio=audio)
    assert caught.value is error and not path.exists()
    if containers:
        assert containers[0].close_count == 1
        assert containers[0].handle.closed
        assert not any(name.endswith("_encode") for name, _ in containers[0].calls)
    for thread in threads:
        assert not thread.is_alive()


def test_acquire_close_failure_preserves_constructor_error(monkeypatch, tmp_path):
    containers = fake_output(monkeypatch)
    primary = Cancelled("allocation")
    secondary = OSError("close")

    def fail_allocate(self):
        raise primary

    def fail_close(self):
        self.close_count += 1
        raise secondary

    def fail_log(*args, **kwargs):
        raise OSError("logging")

    monkeypatch.setattr(Transfer, "allocate", fail_allocate)
    monkeypatch.setattr(FakeContainer, "close", fail_close)
    monkeypatch.setattr(vio.log, "error", fail_log)
    path = tmp_path / "rollback.mp4"
    with pytest.raises(Cancelled) as caught:
        create(path)
    assert caught.value is primary
    assert containers[0].handle.closed and not path.exists()


def test_submit_invalid_before_slot_acquisition(monkeypatch, tmp_path):
    fake_output(monkeypatch)
    path = tmp_path / "invalid.mp4"
    writer = create(path)
    transfer = writer._transfer
    with pytest.raises(ValueError) as caught:
        writer.put(batch(5))
    assert transfer.copies == 0
    assert writer.free.qsize() == 3 and writer.submitted_count == 0
    assert_aborted(writer, path)
    assert_same_error(writer, caught.value)


@pytest.mark.parametrize("phase", ["before_copy", "after_copy", "before_enqueue", "after_enqueue"])
def test_submit_failure_preserves_ledger_until_settled(monkeypatch, tmp_path, phase):
    fake_output(monkeypatch)
    path = tmp_path / "handoff.mp4"
    writer = create(path, device=0)
    transfer = writer._transfer
    error = Cancelled(phase)
    frames = batch()
    ledger = writer._ledger
    old_copy, old_put = transfer.copy, writer.work.put_nowait
    settled = []

    def fail_copy(slot):
        if phase == "before_copy":
            raise error
        old_copy(slot)
        raise error

    def fail_put(item):
        if phase == "after_enqueue":
            old_put(item)
        raise error

    def settle():
        assert writer._ack.is_set()
        pending = [slot for slot in ledger if slot.possible]
        assert pending and pending[0].source is frames
        assert pending[0].buffer is not None
        settled.append(True)

    if phase.endswith("copy"):
        monkeypatch.setattr(transfer, "copy", fail_copy)
    else:
        monkeypatch.setattr(writer.work, "put_nowait", fail_put)
    monkeypatch.setattr(transfer, "settle", settle)
    if phase == "after_enqueue":
        # Prevent the consumer from completing the transfer before abort.
        monkeypatch.setattr(transfer, "wait", lambda slot: (_ for _ in ()).throw(error))
    with pytest.raises(Cancelled) as caught:
        writer.put(frames)
    assert caught.value is error
    assert_aborted(writer, path)
    assert len(settled) == (0 if phase == "before_copy" else 1)
    assert not ledger
    assert_same_error(writer, error)


def test_submit_wrong_thread_and_reentry_do_not_abort(monkeypatch, tmp_path):
    fake_output(monkeypatch)
    path = tmp_path / "owner.mp4"
    writer = create(path)
    failures = []

    def foreign():
        try:
            writer.abort()
        except BaseException as error:
            failures.append(error)

    thread = threading.Thread(target=foreign)
    thread.start()
    thread.join(5)
    assert not thread.is_alive()
    assert len(failures) == 1 and "producer thread" in str(failures[0])
    assert writer.state == "OPEN"

    def check():
        with pytest.raises(RuntimeError, match="reentrant"):
            writer.abort()

    writer._check_cancel = check
    writer.put(batch(1))
    writer.finish()
    assert writer.state == "FINISHED"


@pytest.mark.parametrize("where", ["wait", "array", "encode", "mux", "return"])
@pytest.mark.parametrize("kind", [RuntimeError, Cancelled])
def test_worker_first_error_and_no_false_success(monkeypatch, tmp_path, where, kind):
    error = kind(where)
    containers = fake_output(monkeypatch, fail_at={"encode": "video_encode", "mux": "mux"}.get(where), error=error)
    path = tmp_path / "worker.mp4"
    writer = create(path, device=0)
    containers[0].writer = writer
    transfer = writer._transfer

    def fail(*args, **kwargs):
        raise error

    if where in ("wait", "array"):
        monkeypatch.setattr(transfer, where, fail)
    elif where == "return":
        monkeypatch.setattr(writer.free, "put_nowait", fail)
    writer.put(batch())
    wait(writer._ack)
    assert writer.error is error
    with pytest.raises(kind) as caught:
        writer.close()
    assert caught.value is error
    assert_aborted(writer, path)
    assert transfer.settles == (1 if where == "wait" else 0)
    assert_same_error(writer, error)


def test_worker_abnormal_return_never_finalizes(monkeypatch, tmp_path):
    fake_output(monkeypatch)
    monkeypatch.setattr(vio.Writer, "_encode", lambda self: None)
    path = tmp_path / "unexpected.mp4"
    writer = create(path)
    wait(writer._ack)
    with pytest.raises(RuntimeError, match="terminated unexpectedly"):
        writer.put(batch())
    assert_aborted(writer, path)


@pytest.mark.parametrize("mode", ["worker_error", "cancellation"])
def test_worker_backpressure_stops_cooperatively(monkeypatch, tmp_path, mode):
    containers = fake_output(monkeypatch)
    path = tmp_path / "pressure.mp4"
    writer = create(path, device=0)
    containers[0].writer = writer
    entered, release, attempted_wait = threading.Event(), threading.Event(), threading.Event()
    error = Cancelled(mode)
    transfer = writer._transfer
    original_get = writer.free.get
    original_wait = transfer.wait

    def blocked_wait(slot):
        entered.set()
        wait(release)
        if mode == "worker_error":
            raise error
        original_wait(slot)

    monkeypatch.setattr(transfer, "wait", blocked_wait)
    writer.put(batch())
    wait(entered)
    writer.put(batch())
    writer.put(batch())
    assert writer.free.empty()

    def observed_get(*args, **kwargs):
        attempted_wait.set()
        return original_get(*args, **kwargs)

    monkeypatch.setattr(writer.free, "get", observed_get)

    def cancel():
        if attempted_wait.is_set() and mode == "cancellation":
            raise error

    writer._check_cancel = cancel

    def controller():
        wait(attempted_wait)
        if mode == "cancellation":
            # Wait for abort signal, not an arbitrary scheduling delay.
            wait(writer._stop)
        release.set()

    helper = threading.Thread(target=controller, daemon=True)
    helper.start()
    try:
        with pytest.raises(Cancelled) as caught:
            writer.put(batch())
        assert caught.value is error
        assert_aborted(writer, path)
        assert transfer.settles == 1
        assert writer.submitted_count == 12
    finally:
        release.set()
        helper.join(5)


def test_worker_interrupted_graceful_join_preserves_error(monkeypatch, tmp_path):
    containers = fake_output(monkeypatch)
    path = tmp_path / "join.mp4"
    writer = create(path)
    containers[0].writer = writer
    writer.put(batch())
    error = Cancelled("join")
    old_join = writer.thread.join
    attempts = []

    def interrupt_once(*args, **kwargs):
        assert writer._ack.is_set()
        attempts.append(True)
        if len(attempts) == 1:
            raise error
        return old_join(*args, **kwargs)

    monkeypatch.setattr(writer.thread, "join", interrupt_once)
    with pytest.raises(Cancelled) as caught:
        writer.finish()
    assert caught.value is error
    assert_aborted(writer, path)
    assert len(attempts) == 2


@pytest.mark.parametrize("phase", ["video_flush", "audio_encode", "audio_flush", "close"])
def test_finalize_failure_removes_output(monkeypatch, tmp_path, phase):
    error = OSError(phase)
    containers = fake_output(monkeypatch, fail_at=phase, error=error)
    path = tmp_path / "flush.mp4"
    audio = (np.zeros((1, 480), dtype=np.float32), 48000)
    writer = create(path, audio=audio)
    containers[0].writer = writer
    writer.put(batch())
    with pytest.raises(OSError) as caught:
        writer.finish()
    assert caught.value is error
    assert_aborted(writer, path, uncertain_container=phase == "close")
    assert containers[0].close_count == 1 and containers[0].handle.closed
    assert_same_error(writer, error)


def test_finalize_empty_output_rejected(monkeypatch, tmp_path):
    fake_output(monkeypatch)
    path = tmp_path / "empty.mp4"
    writer = create(path)
    with pytest.raises(ValueError, match="no submitted frames"):
        writer.finish()
    assert_aborted(writer, path)


def test_finalize_cancel_after_worker_ack(monkeypatch, tmp_path):
    containers = fake_output(monkeypatch)
    path = tmp_path / "cancel.mp4"
    writer = create(path)
    containers[0].writer = writer
    writer.put(batch())
    error = Cancelled("finalizing")

    def cancel():
        if writer.state == "FINISHING" and writer._ack.is_set():
            raise error

    writer._check_cancel = cancel
    with pytest.raises(Cancelled) as caught:
        writer.finish()
    assert caught.value is error
    assert_aborted(writer, path)
    assert "video_flush" not in [name for name, _ in containers[0].calls]


def test_finalize_preserve_replaced_path(monkeypatch, tmp_path):
    containers = fake_output(monkeypatch)
    path = tmp_path / "replacement.mp4"
    writer = create(path)
    container = containers[0]
    original_close = container.close

    def replace_after_close():
        original_close()
        container.handle.close()
        original = path.with_suffix(".old")
        os.replace(path, original)
        path.write_bytes(b"replacement")

    monkeypatch.setattr(container, "close", replace_after_close)
    with pytest.raises(RuntimeError, match="identity changed"):
        writer.abort()
    assert writer.state == "ABORTED"
    assert path.read_bytes() == b"replacement"


def test_finalize_secondary_close_unlink_logging_failures(monkeypatch, tmp_path):
    primary = Cancelled("worker")
    containers = fake_output(monkeypatch, fail_at="video_encode", error=primary)
    path = tmp_path / "cleanup.mp4"
    writer = create(path)
    container = containers[0]

    def close_fails():
        container.close_count += 1
        raise OSError("close")

    def unlink_fails(*args):
        raise OSError("unlink")

    def log_fails(*args, **kwargs):
        raise Cancelled("log")

    monkeypatch.setattr(container, "close", close_fails)
    monkeypatch.setattr(vio.os, "unlink", unlink_fails)
    monkeypatch.setattr(vio.log, "error", log_fails)
    writer.put(batch())
    wait(writer._ack)
    with pytest.raises(Cancelled) as caught:
        writer.finish()
    assert caught.value is primary
    assert container.close_count == 1 and container.handle.closed
    assert writer.state == "ABORTED" and path.exists()
    writer.abort()
    monkeypatch.undo()
    path.unlink()


def test_quarantine_indeterminate_transfer_retained_and_device_locked(monkeypatch, tmp_path):
    fake_output(monkeypatch)
    # Keep test quarantine isolated from other cases; no real GPU resources.
    monkeypatch.setattr(vio, "_QUARANTINED", {})
    path = tmp_path / "unsettled.mp4"
    writer = create(path, device=0)
    transfer = writer._transfer
    primary = Cancelled("after copy")
    source = batch()
    source_ref = weakref.ref(source)
    buffer_ref = weakref.ref(writer._ledger[0].buffer)
    old_copy = transfer.copy

    def fail_copy(slot):
        old_copy(slot)
        raise primary

    def fail_settle():
        raise OSError("cannot prove completion")

    monkeypatch.setattr(transfer, "copy", fail_copy)
    monkeypatch.setattr(transfer, "settle", fail_settle)
    with pytest.raises(Cancelled) as caught:
        writer.put(source)
    assert caught.value is primary
    assert_aborted(writer, path)
    assert 0 in vio._QUARANTINED
    saved_transfer, ledger = vio._QUARANTINED[0][0]
    assert saved_transfer is transfer and ledger[0].source is source
    assert ledger[0].possible and ledger[0].buffer is buffer_ref()
    assert any("restart the backend" in note for note in primary.__notes__)
    del writer, source, ledger
    assert source_ref() is not None and buffer_ref() is not None
    blocked = tmp_path / "blocked.mp4"
    with pytest.raises(RuntimeError, match="restart the backend"):
        create(blocked, device=0)
    assert not blocked.exists()
    for device in ("cpu", 1):
        other = create(tmp_path / f"other-{device}.mp4", device=device)
        other.put(batch(1))
        other.finish()
        assert other.state == "FINISHED"


def test_quarantine_event_failure_recoverable_after_stream_settle(monkeypatch, tmp_path):
    fake_output(monkeypatch)
    monkeypatch.setattr(vio, "_QUARANTINED", {})
    path = tmp_path / "recoverable.mp4"
    writer = create(path, device=0)
    transfer = writer._transfer
    error = OSError("event wait")
    monkeypatch.setattr(transfer, "wait", lambda slot: (_ for _ in ()).throw(error))
    writer.put(batch())
    wait(writer._ack)
    with pytest.raises(OSError) as caught:
        writer.finish()
    assert caught.value is error
    assert transfer.settles == 1
    assert_aborted(writer, path)
    assert not vio._QUARANTINED
    healthy = create(tmp_path / "healthy.mp4", device=0)
    healthy.put(batch(1))
    healthy.finish()
    assert healthy.state == "FINISHED"


@pytest.mark.parametrize("phase", ["ready_record", "wait_event", "copy", "done_create",
                                   "done_record", "context_exit", "record_stream", None, "lifetime"])
def test_submit_real_adapter_event_order_and_partial_transfer(monkeypatch, tmp_path, phase):
    # Execute the actual adapter methods with a small fake Torch/native boundary.
    # No CUDA or Torch import: this checks ordering and ownership, not native DMA.
    from recavsr.writer_transfer import TorchTransfers

    fake_output(monkeypatch)
    error = Cancelled(str(phase))
    calls = []
    waiting, complete = threading.Event(), threading.Event()
    encoding, encoded = threading.Event(), threading.Event()

    def operation(name):
        calls.append(name)
        if phase == name:
            raise error

    class Tensor:
        def __init__(self, data, device):
            self.data, self.device = data, device
            self.shape, self.dtype, self.ndim = data.shape, data.dtype, data.ndim

        def __len__(self):
            return len(self.data)

        def __getitem__(self, item):
            return Tensor(self.data[item], self.device)

        def copy_(self, source, non_blocking=False):
            assert non_blocking
            operation("copy")
            self.data[:] = source.data

        def record_stream(self, stream):
            assert stream is copy_stream
            operation("record_stream")

        def numpy(self):
            return self.data

    producer_stream = object()

    class Event:
        def __init__(self, name):
            self.name = name

        def record(self, stream):
            assert stream is (producer_stream if self.name == "ready" else copy_stream)
            operation(self.name + "_record")

        def synchronize(self):
            assert self.name == "done"
            operation("done_wait")
            if phase == "lifetime":
                waiting.set()
                wait(complete)

    class Stream:
        def wait_event(self, event):
            assert event.name == "ready"
            operation("wait_event")

        def synchronize(self):
            operation("settle")

    copy_stream = Stream()

    class Context:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            if args[0] is None:
                operation("context_exit")

    class Cuda:
        events = 0

        def current_stream(self, device):
            assert device == "cuda:0"
            return producer_stream

        def Event(self):
            self.events += 1
            name = "ready" if self.events == 1 else "done"
            operation(name + "_create")
            return Event(name)

        def stream(self, stream):
            assert stream is copy_stream
            return Context()

        def Stream(self, device):
            assert device == "cuda:0"
            return copy_stream

    def factory(device, width, height, chunk):
        adapter = TorchTransfers.__new__(TorchTransfers)
        adapter.torch = SimpleNamespace(cuda=Cuda(), uint8=np.dtype(np.uint8),
                                        is_tensor=lambda x: isinstance(x, Tensor),
                                        empty=lambda shape, **kw: Tensor(np.empty(shape, dtype=np.uint8), "cpu"))
        adapter.device = "cuda:0"
        adapter.cuda, adapter.device_key = True, 0
        adapter.shape = (chunk, height, width, 3)
        adapter.stream = None
        return adapter

    monkeypatch.setattr(vio, "TorchTransfers", factory)
    path = tmp_path / "adapter.mp4"
    writer = create(path)
    source = Tensor(batch(), "cuda:0")
    if phase == "lifetime":
        # Gate INSIDE the actual adapter's wait() call, not around a fake
        # adapter or at the Writer's call site. No caller-owned tensor
        # reference may survive while the fake CUDA event is blocked.
        source_ref = weakref.ref(source)
        buffer_ref = weakref.ref(writer._ledger[0].buffer)
        original_encode = writer._encode_slot

        def blocked_encode(slot):
            encoding.set()
            wait(encoded)
            original_encode(slot)

        monkeypatch.setattr(writer, "_encode_slot", blocked_encode)
        try:
            writer.put(source)
            del source
            wait(waiting)
            gc.collect()
            assert source_ref() is not None, "source released before actual adapter wait completed"
            assert buffer_ref() is not None
            assert writer._ledger[0].state == "worker"
            assert writer.free.qsize() == 2
            complete.set()
            wait(encoding)
            gc.collect()
            assert source_ref() is None
            assert buffer_ref() is not None
            assert writer.free.qsize() == 2
        finally:
            complete.set()
            encoded.set()
            writer.finish()
        assert writer.state == "FINISHED"
        assert writer not in vio._ACTIVE
        assert writer.encoded_count == 4
    elif phase is None:
        writer.put(source)
        writer.finish()
        assert calls == ["ready_create", "ready_record", "wait_event", "copy",
                         "done_create", "done_record", "context_exit", "record_stream", "done_wait"]
        assert writer.state == "FINISHED"
    else:
        with pytest.raises(Cancelled) as caught:
            writer.put(source)
        assert caught.value is error
        assert_aborted(writer, path)
        assert ("settle" in calls) == (phase != "ready_record")
        assert "done_wait" not in calls
        assert writer.submitted_count == 0


def test_worker_dequeue_failure_published(monkeypatch, tmp_path):
    fake_output(monkeypatch)
    entered, release = threading.Event(), threading.Event()
    error = Cancelled("dequeue")
    original = vio.Writer._encode

    def gated(self):
        entered.set()
        wait(release)
        return original(self)

    monkeypatch.setattr(vio.Writer, "_encode", gated)
    path = tmp_path / "dequeue.mp4"
    writer = create(path)
    wait(entered)

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(writer.work, "get", fail)
    release.set()
    wait(writer._ack)
    with pytest.raises(Cancelled) as caught:
        writer.finish()
    assert caught.value is error
    assert_aborted(writer, path)


def test_finalize_owned_handle_close_failure(monkeypatch, tmp_path):
    containers = fake_output(monkeypatch)
    path = tmp_path / "handle.mp4"
    writer = create(path)
    original_handle = writer._handle
    error = OSError("handle close")

    class FailingClose:
        @property
        def closed(self):
            return original_handle.closed

        def close(self):
            original_handle.close()
            raise error

    writer._handle = FailingClose()
    writer.put(batch(1))
    with pytest.raises(OSError) as caught:
        writer.finish()
    assert caught.value is error
    assert_aborted(writer, path)
    assert containers[0].close_count == 1 and original_handle.closed


@pytest.mark.parametrize("signal", ["stop_before", "stop_after", "gate_before", "gate_after", "stop_always"])
def test_submit_abort_signaling_failure_preserves_primary_and_settles(monkeypatch, tmp_path, signal):
    fake_output(monkeypatch)
    path = tmp_path / "signal.mp4"
    writer = create(path, device=0)
    assert writer in vio._ACTIVE
    transfer = writer._transfer
    primary = Cancelled("submit")
    secondary = KeyboardInterrupt("cleanup signal")
    original_copy = transfer.copy
    source = batch()
    target = writer._stop if signal.startswith("stop") else writer._gate
    # A gate that already signaled needs no repeat; simulate a failed signal
    # with the gate reset after the worker has entered its normal loop.
    if signal.startswith("gate"):
        writer.put(batch(1))
        # Confirm the worker has processed the first submission before reset.
        original_get = writer.free.get
        indices = [original_get(timeout=5) for _ in range(3)]
        for index in indices:
            writer.free.put_nowait(index)
        target.clear()
    original_set = target.set
    calls = []

    def fail_signal():
        calls.append(True)
        if signal.endswith("after"):
            original_set()
        if len(calls) == 1 or signal == "stop_always":
            raise secondary
        original_set()

    def fail_copy(slot):
        original_copy(slot)
        raise primary

    monkeypatch.setattr(target, "set", fail_signal)
    monkeypatch.setattr(transfer, "copy", fail_copy)
    with pytest.raises(Cancelled) as caught:
        writer.put(source)
    assert caught.value is primary and writer.error is primary
    assert calls
    assert transfer.settles == 1
    assert_aborted(writer, path)
    assert not vio._QUARANTINED


def test_quarantine_abort_interrupted_before_settlement_has_independent_owner(monkeypatch, tmp_path):
    # Captured LogRecords can retain exception tracebacks and their owners.
    monkeypatch.setattr(vio.log, "error", lambda *args, **kwargs: None)
    path = tmp_path / "interrupted.mp4"
    # Use class-level patches so monkeypatch's undo stack cannot own a Writer.
    original_copy = Transfer.copy

    def fail_copy(self, slot):
        original_copy(self, slot)
        raise Cancelled("primary")

    def interrupted(self):
        raise KeyboardInterrupt("before shutdown")

    monkeypatch.setattr(Transfer, "copy", fail_copy)
    monkeypatch.setattr(vio.Writer, "_wait_abort", interrupted)

    def abandon():
        writer = create(path, device=0)
        source = batch()
        refs = tuple(weakref.ref(x) for x in
                     (writer, writer._transfer, source, writer._ledger[0].buffer))
        with pytest.raises(Cancelled, match="primary") as caught:
            writer.put(source)
        assert writer.error is caught.value
        assert writer.state == "ABORTED"
        # The abort flag still stops the idle worker.
        wait(writer._ack)
        writer.thread.join(5)
        assert writer._transfer.settles == 0
        assert path.exists()
        return refs

    refs = abandon()
    gc.collect()
    assert all(ref() is not None for ref in refs)
    assert refs[0]() in vio._ACTIVE
    blocked = tmp_path / "blocked.mp4"
    with pytest.raises(RuntimeError, match="restart the backend"):
        create(blocked, device=0)
    assert not blocked.exists()
    # Test-only cleanup once the controlled fake transfer is known safe.
    retained = refs[0]()
    retained._transfer.settle()
    retained._ledger.clear()
    retained._close_outputs()
    retained._remove_partial()
    retained._release_owner()
    del retained
    gc.collect()
    assert all(ref() is None for ref in refs)


@pytest.mark.parametrize("phase", ["before_container", "before_handle"])
@pytest.mark.parametrize("operation", ["finish", "abort"])
def test_finalize_interrupted_between_resource_closes(monkeypatch, tmp_path, phase, operation):
    containers = fake_output(monkeypatch)
    path = tmp_path / "close-window.mp4"
    writer = create(path)
    container = containers[0]
    container.writer = writer
    error = KeyboardInterrupt(phase)
    original = writer._close_resource
    failures = []

    def interrupt(name):
        if name == ("container" if phase == "before_container" else "_handle") and not failures:
            failures.append(name)
            # Both still-owned resources must be reachable before their close.
            assert writer._handle is container.handle
            if name == "container":
                assert writer.container is container
            raise error
        return original(name)

    monkeypatch.setattr(writer, "_close_resource", interrupt)
    writer.put(batch(1))
    with pytest.raises(KeyboardInterrupt) as caught:
        getattr(writer, operation)()
    assert caught.value is error
    assert failures
    assert container.close_count == 1 and container.handle.closed
    assert_aborted(writer, path)


@pytest.mark.parametrize("persistent", [False, True])
def test_acquire_identity_lookup_failure(monkeypatch, tmp_path, caplog, persistent):
    path = tmp_path / "identity.mp4"
    primary = OSError("initial identity lookup")
    original = os.fstat
    calls = []

    def fail(fd):
        calls.append(fd)
        if len(calls) == 1 or persistent:
            raise primary
        return original(fd)

    with monkeypatch.context() as patch:
        patch.setattr(vio.os, "fstat", fail)
        with pytest.raises(OSError) as caught:
            create(path)
    assert caught.value is primary
    assert len(calls) == 2
    assert path.exists() == persistent
    assert not vio._ACTIVE
    if persistent:
        assert path.stat().st_size == 0
        assert "ownership could not be verified" in caplog.text
        assert "identity changed" not in caplog.text


def test_worker_source_lifetime_and_destination_lease(monkeypatch, tmp_path):
    fake_output(monkeypatch)
    path = tmp_path / "lifetime.mp4"
    writer = create(path, device=0)
    transfer = writer._transfer
    waiting, complete = threading.Event(), threading.Event()
    encoding, encoded = threading.Event(), threading.Event()
    original_wait, original_encode = transfer.wait, writer._encode_slot
    source = batch()
    source_ref = weakref.ref(source)
    destination_ref = weakref.ref(writer._ledger[0].buffer)

    def blocked_wait(slot):
        waiting.set()
        wait(complete)
        original_wait(slot)

    def blocked_encode(slot):
        encoding.set()
        wait(encoded)
        original_encode(slot)

    monkeypatch.setattr(transfer, "wait", blocked_wait)
    monkeypatch.setattr(writer, "_encode_slot", blocked_encode)
    try:
        writer.put(source)
        del source
        wait(waiting)
        gc.collect()
        assert source_ref() is not None
        assert destination_ref() is not None
        assert writer._ledger[0].state == "worker" and writer.free.qsize() == 2
        complete.set()
        wait(encoding)
        gc.collect()
        assert source_ref() is None
        assert destination_ref() is not None
        assert writer.free.qsize() == 2
    finally:
        complete.set()
        encoded.set()
        writer.finish()
    assert writer not in vio._ACTIVE
    assert writer._ledger == []


def test_quarantine_real_adapter_resolves_device_key(monkeypatch, tmp_path):
    from recavsr.writer_transfer import TorchTransfers

    class Device:
        def __init__(self, name, index=None):
            if isinstance(name, Device):
                self.type, self.index = name.type, name.index
            else:
                name, sep, number = name.partition(":")
                self.type = name
                self.index = int(number) if sep else index

    fake_torch = SimpleNamespace(device=Device, cuda=SimpleNamespace(current_device=lambda: 2))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    implicit = TorchTransfers("cuda", 16, 16, 4)
    explicit = TorchTransfers("cuda:2", 16, 16, 4)
    cpu = TorchTransfers("cpu", 16, 16, 4)
    assert implicit.device_key == explicit.device_key == 2
    assert implicit.device.index == explicit.device.index == 2
    assert cpu.device_key is None
    vio._QUARANTINED[2] = []
    monkeypatch.setattr(vio, "TorchTransfers", TorchTransfers)
    for device in ("cuda", "cuda:2"):
        path = tmp_path / (device.replace(":", "-") + ".mp4")
        with pytest.raises(RuntimeError, match="quarantined"):
            create(path, device=device)
        assert not path.exists()


def test_quarantine_missing_worker_ack_retains_container_and_blocks_device(monkeypatch, tmp_path):
    fake_output(monkeypatch)
    # Simulate abnormal termination outside the protected target.
    monkeypatch.setattr(vio.Writer, "_worker_entry", lambda self: None)
    path = tmp_path / "unacknowledged.mp4"
    writer = create(path, device=0)
    writer.thread.join(5)
    assert not writer.thread.is_alive() and not writer._ack.is_set()
    container, handle = writer.container, writer._handle
    with pytest.raises(RuntimeError, match="terminated unexpectedly"):
        writer.put(batch(1))
    assert writer.state == "ABORTED"
    assert writer in vio._ACTIVE and writer in vio._UNACKNOWLEDGED
    assert writer.container is container and container.close_count == 0
    assert writer._handle is handle and not handle.closed
    assert path.exists() and len(writer._ledger) == 3
    with pytest.raises(RuntimeError, match="quarantined"):
        create(tmp_path / "blocked.mp4", device=0)
    # No real worker access in this synthetic probe. Close test resources.
    writer._close_outputs()
    writer._remove_partial()
    writer._release_owner()


def test_quarantine_registry_alone_retains_transfer_after_writer_collection(monkeypatch, tmp_path):
    monkeypatch.setattr(vio.log, "error", lambda *args, **kwargs: None)
    fake_output(monkeypatch)
    original_copy = Transfer.copy

    def fail_copy(self, slot):
        original_copy(self, slot)
        raise Cancelled("copy")

    def fail_settle(self):
        raise OSError("unsettled")

    monkeypatch.setattr(Transfer, "copy", fail_copy)
    monkeypatch.setattr(Transfer, "settle", fail_settle)

    def run():
        path = tmp_path / "quarantine-owner.mp4"
        writer = create(path, device=0)
        source = batch()
        refs = tuple(weakref.ref(x) for x in
                     (writer, writer._transfer, source, writer._ledger[0].buffer))
        with pytest.raises(Cancelled, match="copy"):
            writer.put(source)
        assert_aborted(writer, path)
        return refs

    writer_ref, *resource_refs = run()
    gc.collect()
    assert writer_ref() is None
    assert all(ref() is not None for ref in resource_refs)
    assert 0 in vio._QUARANTINED and not vio._ACTIVE
    # Simulated resources only. Prove the registry is the independent owner.
    vio._QUARANTINED.clear()
    gc.collect()
    assert all(ref() is None for ref in resource_refs)


@pytest.mark.parametrize("winner", ["producer", "worker"])
def test_submit_distinct_first_errors_after_handoff(monkeypatch, tmp_path, winner):
    fake_output(monkeypatch)
    path = tmp_path / "first-error.mp4"
    writer = create(path, device=0)
    producer_error, worker_error = Cancelled("producer"), OSError("worker")
    entered, release = threading.Event(), threading.Event()
    original_put, original_remember = writer.work.put_nowait, writer._remember

    def fail_wait(slot):
        entered.set()
        wait(release)
        raise worker_error

    def fail_handoff(index):
        original_put(index)
        wait(entered)
        if winner == "worker":
            release.set()
        raise producer_error

    def remember(error):
        if error is producer_error and winner == "worker":
            wait(writer._ack)
        result = original_remember(error)
        if error is producer_error and winner == "producer":
            release.set()
        return result

    monkeypatch.setattr(writer._transfer, "wait", fail_wait)
    monkeypatch.setattr(writer.work, "put_nowait", fail_handoff)
    monkeypatch.setattr(writer, "_remember", remember)
    try:
        expected = producer_error if winner == "producer" else worker_error
        with pytest.raises(type(expected)) as caught:
            writer.put(batch())
        assert caught.value is expected and writer.error is expected
        assert_aborted(writer, path)
    finally:
        release.set()


def test_success_exact_encoder_configuration(monkeypatch, tmp_path):
    expected = {
        "hevc nvenc": ("hevc_nvenc", {"preset": "p5", "tune": "hq", "rc": "vbr", "cq": "19", "b": "0"}),
        "h264 nvenc": ("h264_nvenc", {"preset": "p5", "tune": "hq", "rc": "vbr", "cq": "17", "b": "0"}),
        "h264": ("libx264", {"crf": "14", "preset": "medium"}),
    }
    assert list(vio.ENCODERS.items()) == list(expected.items())
    containers = fake_output(monkeypatch)
    original = FakeContainer.add_stream
    calls = []

    def capture(self, codec, **kwargs):
        calls.append((codec, kwargs.copy()))
        return original(self, codec, **kwargs)

    monkeypatch.setattr(FakeContainer, "add_stream", capture)
    for name, (codec, options) in expected.items():
        writer = vio.Writer(tmp_path / (name + ".mp4"), 16, 16, Fraction(30000, 1001),
                            name, "cpu")
        assert len(writer._ledger) == 3
        assert all(slot.buffer.shape == (4, 16, 16, 3) for slot in writer._ledger)
        assert writer.stream.pix_fmt == "yuv420p"
        writer.put(batch(1))
        writer.close()
        assert calls[-1] == (codec, {"rate": Fraction(30000, 1001), "options": options})


@pytest.mark.parametrize("operation", ["put", "finish", "abort", "constructor"])
def test_quarantine_abort_invocation_interruption(monkeypatch, tmp_path, operation):
    # Inject at the call boundary, before any abort state transition.
    # Retained resources must not depend on reaching the function body.
    fake_output(monkeypatch)
    path = tmp_path / "abort-entry.mp4"
    primary = Cancelled("operation")
    cleanup_error = KeyboardInterrupt("abort entry")
    original_abort = vio.Writer._abort_internal
    original_copy = Transfer.copy
    interrupted = []

    def fail_copy(self, slot):
        original_copy(self, slot)
        raise primary

    def interrupt(self):
        if self.path == str(path) and not interrupted:
            interrupted.append(self)
            raise cleanup_error
        return original_abort(self)

    def cancel():
        raise primary

    monkeypatch.setattr(vio.Writer, "_abort_internal", interrupt)
    if operation == "constructor":
        def fail_allocate(self):
            raise primary

        monkeypatch.setattr(Transfer, "allocate", fail_allocate)
        with pytest.raises(Cancelled) as caught:
            create(path, device=0)
        writer = interrupted[0]
    else:
        writer = create(path, device=0)
        if operation == "put":
            monkeypatch.setattr(Transfer, "copy", fail_copy)
            with pytest.raises(Cancelled) as caught:
                writer.put(batch())
        elif operation == "finish":
            writer.put(batch(1))
            writer._check_cancel = cancel
            with pytest.raises(Cancelled) as caught:
                writer.finish()
        else:
            with pytest.raises(KeyboardInterrupt) as caught:
                writer.abort()
    assert caught.value is (cleanup_error if operation == "abort" else primary)
    assert writer.error is caught.value
    assert writer.state == "ABORTED"
    assert writer._abort_requested
    assert writer in vio._ACTIVE
    assert writer.container is not None and not writer._handle.closed
    assert path.exists()
    if operation == "put":
        assert writer._ledger[0].possible
        assert writer._ledger[0].source is not None
        assert writer._transfer.settles == 0
    if writer.thread is not None:
        wait(writer._ack)
        writer.thread.join(5)
        assert not writer.thread.is_alive()
    with pytest.raises(RuntimeError, match="quarantined"):
        create(tmp_path / "blocked.mp4", device=0)
    assert not (tmp_path / "blocked.mp4").exists()
    assert_same_error(writer, caught.value)
    # Test-only recovery: the fake transfer can be settled and the interrupted
    # method was never entered. Production deliberately does not retry abort.
    original_abort(writer)
    assert writer not in vio._ACTIVE and not path.exists()


def test_quarantine_interruption_between_abort_state_and_stop_flag(monkeypatch, tmp_path):
    fake_output(monkeypatch)
    path = tmp_path / "abort-transition.mp4"
    writer = create(path, device=0)
    primary = Cancelled("operation")
    secondary = KeyboardInterrupt("before abort flag")
    original_copy = Transfer.copy
    original_setattr = vio.Writer.__setattr__
    interrupted = []

    def fail_copy(self, slot):
        original_copy(self, slot)
        raise primary

    def setattr_once(self, name, value):
        if self is writer and name == "_abort_requested" and self.state == "ABORTING" and not interrupted:
            interrupted.append(True)
            raise secondary
        original_setattr(self, name, value)

    monkeypatch.setattr(Transfer, "copy", fail_copy)
    monkeypatch.setattr(vio.Writer, "__setattr__", setattr_once)
    with pytest.raises(Cancelled) as caught:
        writer.put(batch())
    assert caught.value is primary and writer.error is primary
    assert interrupted and writer.state == "ABORTED"
    assert writer in vio._ACTIVE and writer._ledger[0].possible
    assert writer._transfer.settles == 0
    assert writer._abort_requested
    wait(writer._ack)
    with pytest.raises(RuntimeError, match="quarantined"):
        create(tmp_path / "blocked.mp4", device=0)
    writer._abort_internal()
    assert writer not in vio._ACTIVE and not path.exists()


def test_quarantine_recorded_failure_blocks_admission_before_abort_transition(monkeypatch, tmp_path):
    fake_output(monkeypatch)
    path = tmp_path / "failed-open.mp4"
    writer = create(path, device=0)
    primary = Cancelled("copy")
    original_copy = Transfer.copy
    original_abort = writer._abort_internal
    checks = []

    def fail_copy(self, slot):
        original_copy(self, slot)
        raise primary

    def probe_before_abort():
        assert writer.state == "OPEN" and not writer._abort_requested
        assert writer.error is primary and writer._ledger[0].possible
        blocked_path = tmp_path / "blocked.mp4"
        # This is the precise admission window; testing only after the
        # fallback marks ABORTED would miss the defective predicate.
        admitted = None
        try:
            admitted = create(blocked_path, device=0)
        except RuntimeError as error:
            assert "quarantined" in str(error)
            checks.append(True)
        finally:
            if admitted is not None:
                admitted.abort()
        assert not blocked_path.exists()
        original_abort()

    monkeypatch.setattr(Transfer, "copy", fail_copy)
    monkeypatch.setattr(writer, "_abort_internal", probe_before_abort)
    with pytest.raises(Cancelled) as caught:
        writer.put(batch())
    assert caught.value is primary
    assert checks == [True]
    assert_aborted(writer, path)
    assert not vio._QUARANTINED
    healthy = create(tmp_path / "healthy.mp4", device=0)
    # Restore transfer boundary for the next healthy Writer.
    monkeypatch.setattr(Transfer, "copy", original_copy)
    healthy.put(batch(1))
    healthy.finish()


@pytest.mark.parametrize("phase", ["before", "after"])
def test_finalize_registry_removal_interrupted_before_commit(monkeypatch, tmp_path, phase):
    containers = fake_output(monkeypatch)
    path = tmp_path / "registry-removal.mp4"
    writer = create(path, device=0)
    writer.put(batch(1))
    error = KeyboardInterrupt("registry " + phase)
    original = writer._release_owner
    attempts = []

    def interrupted():
        attempts.append(writer.state)
        if len(attempts) == 1:
            assert writer.state == "FINISHING" and writer._owned_path
            assert writer.container is None and writer._handle is None
            assert writer._ack.is_set() and writer._device_safe
            if phase == "after":
                original()
            raise error
        original()

    monkeypatch.setattr(writer, "_release_owner", interrupted)
    with pytest.raises(KeyboardInterrupt) as caught:
        writer.finish()
    assert caught.value is error and writer.error is error
    assert_aborted(writer, path)
    assert attempts == ["FINISHING", "ABORTING"]
    assert containers[0].close_count == 1
    assert not vio._QUARANTINED


@pytest.mark.parametrize("phase", ["before", "after"])
def test_finalize_single_success_commit_boundary(monkeypatch, tmp_path, phase):
    containers = fake_output(monkeypatch)
    path = tmp_path / "commit-boundary.mp4"
    writer = create(path, device=0)
    writer.put(batch(1))
    error = KeyboardInterrupt("success " + phase)
    original_setattr = vio.Writer.__setattr__
    interrupted = []

    def setattr_once(self, name, value):
        if self is writer and name == "state" and value == "FINISHED" and not interrupted:
            interrupted.append(True)
            assert writer not in vio._ACTIVE and writer._device_safe
            assert writer.container is None and writer._handle is None
            assert writer._owned_path and path.exists()
            assert writer.committed_output is None
            if phase == "after":
                original_setattr(self, name, value)
                assert writer.committed_output == vio.CommittedOutput(str(path), writer._identity)
            raise error
        original_setattr(self, name, value)

    monkeypatch.setattr(vio.Writer, "__setattr__", setattr_once)
    with pytest.raises(KeyboardInterrupt) as caught:
        writer.finish()
    assert interrupted and caught.value is error
    assert containers[0].close_count == 1
    if phase == "before":
        assert_aborted(writer, path)
        assert writer.error is error
        assert_same_error(writer, error)
    else:
        assert writer.state == "FINISHED"
        assert writer.error is None and path.exists()
        assert writer.committed_output == vio.CommittedOutput(str(path), writer._identity)
        writer.abort()
        writer.close()
        writer.finish()
        # Even direct internal partial removal must respect the commit.
        writer._remove_partial()
        assert path.exists() and containers[0].close_count == 1
    assert writer not in vio._ACTIVE and not vio._QUARANTINED


@pytest.mark.parametrize("phase", ["before_ack", "after_ack"])
def test_quarantine_interruption_at_worker_ack_boundary(monkeypatch, tmp_path, phase):
    fake_output(monkeypatch)
    path = tmp_path / "ack-boundary.mp4"
    writer = create(path, device=0)
    primary = Cancelled("copy")
    interruption = KeyboardInterrupt(phase)
    original_copy = Transfer.copy
    original_wait = writer._wait_abort
    entered, release = threading.Event(), threading.Event()
    # Hold the worker inside a controlled Python gate until the test permits
    # relinquishment. Use the real worker entry and its acknowledgement.
    original_encode = writer._encode_slot
    def blocked_encode(slot):
        entered.set()
        wait(release)
        original_encode(slot)

    monkeypatch.setattr(writer, "_encode_slot", blocked_encode)
    writer.put(batch(1))
    wait(entered)

    def fail_copy(self, slot):
        original_copy(self, slot)
        raise primary

    def interrupted_wait():
        if phase == "after_ack":
            release.set()
            assert original_wait()
            assert writer._ack.is_set()
        else:
            assert not writer._ack.is_set()
        raise interruption

    monkeypatch.setattr(Transfer, "copy", fail_copy)
    monkeypatch.setattr(writer, "_wait_abort", interrupted_wait)
    try:
        with pytest.raises(Cancelled) as caught:
            writer.put(batch())
        assert caught.value is primary
        assert writer in vio._ACTIVE and writer.state == "ABORTED"
        assert writer.container is not None and not writer._handle.closed
        assert writer._transfer.settles == 0
        assert any(slot.possible for slot in writer._ledger)
        with pytest.raises(RuntimeError, match="quarantined"):
            create(tmp_path / "blocked.mp4", device=0)
    finally:
        release.set()
    wait(writer._ack)
    monkeypatch.setattr(writer, "_wait_abort", original_wait)
    writer._abort_internal()
    assert writer not in vio._ACTIVE and not path.exists()


@pytest.mark.parametrize("phase", ["before", "after"])
def test_quarantine_interrupted_publication_retains_active_ownership(monkeypatch, tmp_path, phase):
    fake_output(monkeypatch)
    path = tmp_path / "publication.mp4"
    writer = create(path, device=0)
    primary = Cancelled("copy")
    original_copy = Transfer.copy
    original_retain = writer._retain_unsettled

    def fail_copy(self, slot):
        original_copy(self, slot)
        raise primary

    def fail_settle(self):
        raise OSError("indeterminate completion")

    def interrupt_publication(**kwargs):
        assert writer._ack.is_set()
        assert writer in vio._ACTIVE
        assert writer._ledger[0].possible
        if phase == "after":
            original_retain(**kwargs)
        raise KeyboardInterrupt("quarantine publication " + phase)

    monkeypatch.setattr(Transfer, "copy", fail_copy)
    monkeypatch.setattr(Transfer, "settle", fail_settle)
    monkeypatch.setattr(writer, "_retain_unsettled", interrupt_publication)
    with pytest.raises(Cancelled) as caught:
        writer.put(batch())
    assert caught.value is primary
    assert writer.state == "ABORTED" and writer in vio._ACTIVE
    assert writer._transfer is not None and writer._ledger[0].source is not None
    assert (0 in vio._QUARANTINED) == (phase == "after")
    assert writer.container is not None and not writer._handle.closed
    with pytest.raises(RuntimeError, match="quarantined"):
        create(tmp_path / "blocked.mp4", device=0)
    # Only simulated transfers: explicitly dispose of test resources.
    writer._close_outputs()
    writer._remove_partial()
    writer._release_owner()
    vio._QUARANTINED.clear()



def _pipeline_real_writer(tmp_path, prepared, *, decoder="flashdecoder", color="adain",
                          fail_commit=None, monkeypatch=None):
    """Real pipeline/reader/Writer with only tensor operations and transfers faked."""
    from contextlib import nullcontext
    from recavsr.pipeline import Runtime, run_upscale

    path = tmp_path / "pipeline.mp4"
    writers = []
    captured = []
    complete = []
    close_calls = []
    error = Cancelled("actual Writer commit boundary")

    def make_runtime(geometry, source):
        h, w = geometry.padded
        oh, ow = geometry.size
        def make_writer(fps, audio, cancel):
            writer = vio.Writer(path, ow, oh, fps, "h264", "cpu", audio, check_cancel=cancel)
            writers.append(writer)
            original_array = writer._transfer.array

            def capture(slot):
                frames = original_array(slot)
                captured.extend(frame.copy() for frame in frames)
                return frames

            writer._transfer.array = capture
            return writer

        def prepare(frames, valid, length):
            # Preserve source RGB8 as a padded channel-first test tensor.
            data = np.concatenate((frames, np.repeat(frames[-1:], length - valid, axis=0)))
            return np.pad(data.transpose(3, 0, 1, 2)[None, ...],
                          ((0, 0), (0, 0), (0, 0), (0, h - oh), (0, w - ow)))

        class Stream:
            steps = 0
            def step(self, lq):
                self.steps += 1
                return np.zeros((1, 2, 6 if self.steps == 1 else 2, h // 16, w // 16),
                                dtype=np.float32)

        class Decoder:
            steps = 0
            def step(self, latent, lq):
                cadence = (1, 4, 4, 4, 4, 4) if self.steps == 0 else (4, 4)
                self.steps += 1
                offset = 0
                for n in cadence:
                    yield lq[:, :, offset:offset + n]
                    offset += n

        def finish_flash(raw, take, refs, color):
            pixels = raw[0, :, :take, :oh, :ow].transpose(1, 2, 3, 0).copy()
            np.testing.assert_array_equal(pixels, refs)
            return pixels

        def decode_vae(latents):
            n = 4 * sum(a.shape[2] for a in latents) - 3
            return np.zeros((1, n, h, w, 3), dtype=np.float32)

        def finish_vae(raw, start, take, refs, color):
            assert len(refs) == take
            return refs.copy()

        return Runtime(2, np.dtype("uint8"), nullcontext, make_writer,
                       lambda: (Stream(), Decoder() if decoder == "flashdecoder" else None),
                       prepare, lambda: None, lambda x: x.copy(), decode_vae,
                       finish_flash, finish_vae)

    if fail_commit is not None:
        original_setattr = vio.Writer.__setattr__

        def interrupt(self, name, value):
            if name == "state" and value == "FINISHED" and self in writers:
                assert self.committed_output is None
                if fail_commit == "after":
                    original_setattr(self, name, value)
                    assert self.committed_output is not None
                raise error
            original_setattr(self, name, value)

        monkeypatch.setattr(vio.Writer, "__setattr__", interrupt)

    def progress(known, total):
        return SimpleNamespace(block=lambda *args: None,
                               close=lambda: close_calls.append(True),
                               complete=lambda stats: complete.append(stats))

    def wrap(output):
        assert close_calls == [True]
        assert writers[0].committed_output is not None
        return output

    def run():
        return run_upscale(prepared, scale=1, decoder=decoder, color_fix=color,
                           make_runtime=make_runtime, make_progress=progress, wrap_output=wrap)
    return run, path, writers, captured, complete, error


@pytest.mark.parametrize("decoder", ["flashdecoder", "vae"])
def test_success_pipeline_real_writer_generated_file(tmp_path, make_video, decoder):
    from recavsr.input_source import prepare_file_input

    video, expected = make_video(40, start=Fraction(3, 25), duration=Fraction(30, 25),
                                 metadata_count=1, unique_ids=True)
    prepared = prepare_file_input(video)
    run, path, writers, captured, complete, _ = _pipeline_real_writer(
        tmp_path, prepared, decoder=decoder)
    assert run() == str(path)
    assert len(writers) == 1 and len(complete) == 1
    assert complete[0].frames == complete[0].encoded == 30
    assert writers[0].committed_output.identity == (path.stat().st_dev, path.stat().st_ino)
    assert video.count_calls == 0
    np.testing.assert_array_equal(np.stack(captured), expected[3:33])
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        frames = list(container.decode(stream))
        assert len(frames) == 30 and stream.average_rate == 25
        assert [f.pts * f.time_base for f in frames] == [Fraction(i, 25) for i in range(30)]
    assert writers[0] not in vio._ACTIVE


@pytest.mark.parametrize("phase", ["before", "after"])
def test_finalize_pipeline_real_writer_commit_boundary(tmp_path, monkeypatch, phase):
    from recavsr.input_source import prepare_array_input

    prepared = prepare_array_input(SimpleNamespace(frames=batch(1), fps=Fraction(25), audio=None))
    run, path, writers, _, complete, error = _pipeline_real_writer(
        tmp_path, prepared, fail_commit=phase, monkeypatch=monkeypatch)
    with pytest.raises(Cancelled) as caught:
        run()
    assert caught.value is error
    writer = writers[0]
    assert writer.state == ("FINISHED" if phase == "after" else "ABORTED")
    assert (writer.committed_output is not None) == (phase == "after")
    assert not path.exists() and not complete
    assert writer not in vio._ACTIVE and not vio._QUARANTINED
    assert not writer.thread.is_alive()

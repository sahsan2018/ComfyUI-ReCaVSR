"""Streaming video in and out: the input read one block at a time, the output encoded as each block is decoded, so a
clip's length costs disk, not RAM. Decoded blocks become uint8 on the GPU, are copied on a side stream into pinned
buffers and encoded on a thread while the next block computes."""
import logging
import os
import queue
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction

import av
import numpy as np

from .frame_reader import FileFrames, count_decoded_frames
from .writer_transfer import TorchTransfers

# name: (PyAV codec, options), in fallback order; the NVENC ones run on the GPU's video encoder, beside the CUDA cores
ENCODERS = {
    "hevc nvenc": ("hevc_nvenc", {"preset": "p5", "tune": "hq", "rc": "vbr", "cq": "19", "b": "0"}),
    "h264 nvenc": ("h264_nvenc", {"preset": "p5", "tune": "hq", "rc": "vbr", "cq": "17", "b": "0"}),
    "h264": ("libx264", {"crf": "14", "preset": "medium"}),
}


def pick_encoder(choice, width, height, fps):
    """The first encoder that opens at this size, from the choice down the fallback order (auto starts at the top):
    NVENC is missing without an NVIDIA GPU or in a PyAV build without it, and its H.264 stops at 4096 pixels a side."""
    names = list(ENCODERS)
    for name in names[0 if choice == "auto" else names.index(choice):]:
        codec, options = ENCODERS[name]
        try:
            context = av.CodecContext.create(codec, "w")
            context.width, context.height, context.pix_fmt = width, height, "yuv420p"
            context.framerate, context.time_base = fps, 1 / fps
            context.options = dict(options)
            context.open()  # released when dropped; PyAV has no close for a bare context
            del context
            return name
        except (av.FFmpegError, ValueError):
            continue
    raise RuntimeError(f"no video encoder opens at {width}x{height}")


class ArrayFrames:
    """IMAGE frames [T, H, W, 3] in [0, 1], as uint8."""

    def __init__(self, images, fps):
        import torch

        self.frames = images.clamp(0, 1).mul(255).round().to(torch.uint8).numpy()
        self.total, self.fps, self.audio = len(self.frames), Fraction(fps).limit_denominator(1001), None

    def get(self, start, stop):
        return self.frames[start:stop]



log = logging.getLogger(__name__)
_POLL = 0.05
_QUARANTINE_LOCK = threading.Lock()
# Keep unproven transfers alive independently of the failed Writer. No reset
# API: restart the backend. Keys are resolved CUDA device indices.
_QUARANTINED = {}
_UNACKNOWLEDGED = []
# Independent ownership begins before file acquisition or transfer work. A
# failed cleanup must not be the first place we attempt to secure ownership.
_ACTIVE = set()


@dataclass
class _Slot:
    buffer: object
    state: str = "free"
    source: object = None
    count: int = 0
    possible: bool = False
    ready: object = None
    done: object = None

    def release_transfer(self):
        self.possible = False
        self.source = self.ready = self.done = None


@dataclass(frozen=True)
class CommittedOutput:
    """Handle-derived identity of a successfully committed temporary output."""
    path: str
    identity: tuple[int, int]


class Writer:
    """Single-producer RGB8 MP4 writer with a fixed ownership ledger.

    Only the worker accesses PyAV between startup and its explicit acknowledgement.
    Abort is cooperative; native CUDA/FFmpeg calls that never return cannot be
    preempted safely. A fresh path in a trusted temporary directory is required.
    Call finish/close on success, abort on caller failure (Stage 1C).
    """

    def __init__(self, path, width, height, fps, encoder, device, audio=None,
                 chunk=4, slots=3, check_cancel=None):
        for name, value in (("width", width), ("height", height), ("chunk", chunk), ("slots", slots)):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"ReCaVSR: Writer {name} must be a positive integer.")
        if fps <= 0:
            raise ValueError("ReCaVSR: Writer fps must be positive.")
        if check_cancel is not None and not callable(check_cancel):
            raise TypeError("ReCaVSR: check_cancel must be callable.")
        codec, options = ENCODERS[encoder]
        self.path = os.path.abspath(os.fspath(path))
        self.audio = audio
        self._check_cancel = check_cancel
        self._owner = threading.current_thread()
        self._busy = False
        self.state = "INITIALIZING"
        self._lock = threading.Lock()
        self._error = None
        self._stop = threading.Event()
        self._ack = threading.Event()
        self._gate = threading.Event()
        self._allowed = False
        self._abort_requested = False
        self._device_key = None
        self._device_safe = True
        self._close_attempted = set()
        self._graceful = False
        self._ledger = []
        self.free, self.work = queue.Queue(), queue.Queue()
        self._transfer = None
        self._handle = self.container = self.thread = None
        self._identity = None
        # Acquisition/removal bookkeeping, not a second success flag.
        # FINISHED is the sole commit of output ownership to the caller.
        self._owned_path = False
        self.submitted_count = self.encoded_count = 0
        try:
            self._transfer = TorchTransfers(device, width, height, chunk)
            self._device_key = key = self._transfer.device_key
            # Registry -> error lock is the only nested lock order here.
            # Error publication never acquires the registry lock. In particular,
            # a recorded failure must block admission even before abort entry.
            with _QUARANTINE_LOCK:
                if key is not None and (key in _QUARANTINED or any(
                        other._device_key == key and not other._device_safe
                        and (other.error is not None or other._abort_requested
                             or other.state in ("ABORTING", "ABORTED")) for other in _ACTIVE)):
                    raise RuntimeError(f"ReCaVSR: CUDA Writer on device {key} is quarantined; restart the backend.")
                _ACTIVE.add(self)
                self._device_safe = key is None
            # Windows exclusive creation can follow a dangling symlink.
            # Reject any existing directory entry first (including links).
            # This assumes the trusted temp namespace is not concurrently
            # replaced; x+b still provides exclusive regular-file creation.
            try:
                os.lstat(self.path)
            except FileNotFoundError:
                pass
            else:
                raise FileExistsError(f"ReCaVSR: Writer output already exists: {self.path}")
            # Keep the same exclusive handle for PyAV, rather than reopening
            # a reserved filename.
            self._handle = open(self.path, "x+b")
            self._owned_path = True
            self._identity = self._file_identity(os.fstat(self._handle.fileno()))
            self.container = av.open(self._handle, "w", format="mp4")
            self.stream = self.container.add_stream(codec, rate=fps, options=dict(options))
            self.stream.width, self.stream.height, self.stream.pix_fmt = width, height, "yuv420p"
            if audio is not None:
                self.audio_stream = self.container.add_stream(
                    "aac", rate=audio[1], layout="stereo" if audio[0].shape[0] > 1 else "mono")
            for i in range(slots):
                self._ledger.append(_Slot(self._transfer.allocate()))
                self.free.put_nowait(i)
            self._transfer.start()
            self.thread = threading.Thread(target=self._worker_entry, daemon=True,
                                           name="ReCaVSR encoder")
            self.thread.start()
            self.state = "OPEN"
            self._allowed = True
            self._gate.set()
        except BaseException as error:
            primary = self._remember(error)
            try:
                self._abort_internal()
            except BaseException as cleanup_error:
                self._abort_interrupted(cleanup_error)
            raise primary

    @staticmethod
    def _file_identity(stat):
        return stat.st_dev, stat.st_ino

    @property
    def committed_output(self):
        """Expose the existing sole success commit, without changing ownership."""
        if self.state == "FINISHED":
            return CommittedOutput(self.path, self._identity)
        return None

    @property
    def error(self):
        with self._lock:
            return self._error

    def _remember(self, error):
        """First operational error wins, including BaseException."""
        with self._lock:
            if self._error is None:
                self._error = error
            return self._error

    def _secondary(self, error):
        if self._remember(error) is not error:
            try:
                log.error("ReCaVSR: secondary Writer cleanup error", exc_info=(
                    type(error), error, error.__traceback__))
            except BaseException:
                pass

    @contextmanager
    def _operation(self):
        # Invalid thread/reentrant calls must not abort an active operation.
        if threading.current_thread() is not self._owner:
            raise RuntimeError("ReCaVSR: Writer operations belong to its producer thread.")
        if self._busy:
            raise RuntimeError("ReCaVSR: reentrant Writer operation.")
        self._busy = True
        try:
            yield
        finally:
            self._busy = False

    def _release_owner(self):
        """Called only after resources are settled or independently retained."""
        with _QUARANTINE_LOCK:
            _ACTIVE.discard(self)

    def _signal(self, event):
        """Best effort, including an interruption after a signal took effect."""
        for _ in range(2):
            try:
                if not event.is_set():
                    event.set()
                if event.is_set():
                    return True
            except BaseException as error:
                self._secondary(error)
        return False

    def _stopping(self):
        return self._abort_requested or self._stop.is_set()

    def _raise_error(self):
        error = self.error
        if error is not None:
            raise error

    def _cancel(self):
        if self._check_cancel is not None:
            self._check_cancel()

    def _check_open_worker(self):
        self._raise_error()
        self._cancel()
        self._raise_error()
        if self._ack.is_set() or not self.thread.is_alive():
            self._raise_error()
            raise RuntimeError("ReCaVSR: encoder worker terminated unexpectedly.")

    def put(self, frames):
        with self._operation():
            if self.state != "OPEN":
                self._raise_error()
                raise RuntimeError(f"ReCaVSR: cannot submit frames to Writer in {self.state}.")
            try:
                self._check_open_worker()
                count = self._transfer.validate(frames)
                while True:
                    self._check_open_worker()
                    try:
                        index = self.free.get(timeout=_POLL)
                        break
                    except queue.Empty:
                        pass
                slot = self._ledger[index]
                if slot.state != "free":
                    raise RuntimeError("ReCaVSR: invalid free slot ownership.")
                slot.state = "producer"
                slot.source, slot.count = frames, count
                self._check_open_worker()
                self._transfer.copy(slot)
                self._check_open_worker()
                # Queue publication and first-error publication are ordered.
                # The ledger retains even a handoff that raises after enqueue.
                with self._lock:
                    if self._error is not None:
                        raise self._error
                    slot.state = "queued"
                    self.work.put_nowait(index)
                    self.submitted_count += count
            except BaseException as error:
                primary = self._remember(error)
                try:
                    self._abort_internal()
                except BaseException as cleanup_error:
                    self._abort_interrupted(cleanup_error)
                raise primary

    def _worker_entry(self):
        try:
            # A failed startup/stop signal must not strand a denied entrant.
            while not self._stopping() and not self._gate.wait(_POLL):
                pass
            if self._allowed and self._gate.is_set() and not self._stopping():
                self._encode()
        except BaseException as error:
            self._remember(error)
            self._abort_requested = True
            self._signal(self._stop)
        finally:
            # No PyAV or slot access after this acknowledgement.
            self._signal(self._ack)

    def _encode(self):
        while not self._stopping():
            try:
                index = self.work.get(timeout=_POLL)
            except queue.Empty:
                continue
            if self._stopping():
                return
            if index is None:
                self._graceful = True
                return
            slot = self._ledger[index]
            if slot.state != "queued":
                raise RuntimeError("ReCaVSR: invalid queued slot ownership.")
            slot.state = "worker"
            self._transfer.wait(slot)
            # Only a successful wait establishes safe host access.
            slot.release_transfer()
            self._encode_slot(slot)
            if self._stopping():
                return
            slot.state = "free"
            self.free.put_nowait(index)

    def _encode_slot(self, slot):
        # Keep the buffer worker-owned until all views in this call are gone.
        for frame in self._transfer.array(slot):
            if self._stopping():
                return
            self.container.mux(self.stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
            self.encoded_count += 1

    def _wait_graceful(self):
        while not self._ack.wait(_POLL):
            self._raise_error()
            self._cancel()
            if not self.thread.is_alive() and not self._ack.is_set():
                raise RuntimeError("ReCaVSR: encoder worker exited without acknowledgement.")
        self._raise_error()
        self._cancel()
        if not self._graceful:
            raise RuntimeError("ReCaVSR: encoder worker did not drain successfully.")
        self.thread.join()
        self._raise_error()

    def _wait_abort(self):
        """Wait for ownership, not merely apparent thread death after a join."""
        self._abort_requested = True
        self._signal(self._stop)
        self._signal(self._gate)
        if self.thread is None or (not self._allowed and self.thread.ident is None):
            # A denied late entrant cannot touch the container.
            return True
        interruptions = 0
        while True:
            try:
                if self._ack.is_set() or self._ack.wait(_POLL):
                    break
                if not self.thread.is_alive() and not self._ack.is_set():
                    if not self._allowed:
                        return True
                    self._secondary(RuntimeError("ReCaVSR: worker exited without relinquishing PyAV. Restart the backend."))
                    return False
                interruptions = 0
            except BaseException as error:
                self._secondary(error)
                interruptions += 1
                if interruptions >= 2:
                    return False
        try:
            self.thread.join()
        except BaseException as error:
            # The acknowledgement already establishes resource ownership.
            self._secondary(error)
        return True

    def _close_resource(self, name):
        """Retain an uncertain native close; never retry it blindly."""
        resource = getattr(self, name)
        if resource is None or name in self._close_attempted:
            return
        try:
            self._close_attempted.add(name)
            resource.close()
            setattr(self, name, None)
        except BaseException as error:
            self._secondary(error)
            # A Python file can positively report closure even if close raised.
            if name == "_handle" and getattr(resource, "closed", False):
                self._handle = None

    def _close_outputs(self):
        """Do not detach either resource before entering its protected close."""
        self._close_resource("container")
        self._close_resource("_handle")

    def _retry_identity(self):
        if self._owned_path and self._identity is None and self._handle is not None:
            try:
                self._identity = self._file_identity(os.fstat(self._handle.fileno()))
            except BaseException as error:
                self._secondary(error)

    def _check_path(self):
        if self._identity is None:
            raise RuntimeError("ReCaVSR: output ownership could not be verified; preserving path.")
        if self._file_identity(os.stat(self.path, follow_symlinks=False)) != self._identity:
            raise RuntimeError("ReCaVSR: output path identity changed; preserving replacement.")

    def _remove_partial(self):
        if self.state == "FINISHED" or not self._owned_path:
            return
        try:
            self._check_path()
            os.unlink(self.path)
        except FileNotFoundError:
            pass
        except BaseException as error:
            self._secondary(error)
        finally:
            self._owned_path = False

    def _retain_unsettled(self, *, worker=False):
        key = self._transfer.device_key if self._transfer is not None else None
        with _QUARANTINE_LOCK:
            if worker:
                _UNACKNOWLEDGED.append(self)
            if key is not None:
                _QUARANTINED.setdefault(key, []).append((self._transfer, self._ledger))
        reason = "worker ownership is unresolved" if worker else "CUDA transfer completion is unproven"
        message = f"ReCaVSR: Writer {reason}; restart the backend."
        try:
            self.error.add_note(message)
        except BaseException:
            pass
        try:
            log.error(message)
        except BaseException:
            pass

    def _abort_internal(self):
        # _ACTIVE already owns this Writer. Unexpected cleanup interruption
        # must leave it there, not depend on successful emergency allocation.
        try:
            self.state = "ABORTING"
            self._abort_requested = True
            if not self._wait_abort():
                # Never close PyAV or release memory without worker ownership.
                self._retain_unsettled(worker=True)
                return
            settled = True
            if any(slot.possible for slot in self._ledger):
                try:
                    self._transfer.settle()
                except BaseException as error:
                    settled = False
                    self._secondary(error)
                    self._retain_unsettled()
            if settled:
                self._device_safe = True
                self._ledger.clear()
            # If not settled, the quarantine now owns the intact ledger.
            self._transfer = None
            self._retry_identity()
            try:
                self._close_outputs()
            except BaseException as error:
                # An interruption between separate close attempts must not
                # strand the other resource. Attempt only unattempted closes.
                self._secondary(error)
                self._close_outputs()
            self._remove_partial()
            if self.container is None and self._handle is None:
                self._release_owner()
            else:
                # A failed native close is not proof of closure. Retain its
                # owner; no device lockout if worker and transfer are settled.
                self._report_retained()
        except BaseException as error:
            self._abort_interrupted(error)
        finally:
            self.state = "ABORTED"

    def _abort_interrupted(self, error):
        """Caller-side guard for a failure escaping even the abort entry.

        Independent registration predates cleanup. Do not retry possibly
        effective native operations here. Stop cooperatively, retain the owner,
        and leave the first error intact. Admission also checks recorded
        failure, so it does not depend on these lifecycle assignments.
        """
        self._secondary(error)
        self._abort_requested = True
        self.state = "ABORTED"
        self._report_retained()

    def _report_retained(self):
        message = "ReCaVSR: Writer cleanup incomplete; unresolved resources retained until backend restart."
        try:
            self.error.add_note(message)
        except BaseException:
            pass
        try:
            log.error(message)
        except BaseException:
            pass

    def abort(self):
        with self._operation():
            if self.state in ("ABORTED", "FINISHED"):
                return
            try:
                self._abort_internal()
            except BaseException as cleanup_error:
                self._abort_interrupted(cleanup_error)
            self._raise_error()

    def finish(self):
        with self._operation():
            if self.state == "FINISHED":
                return
            if self.state != "OPEN":
                self._raise_error()
                raise RuntimeError(f"ReCaVSR: cannot finish Writer in {self.state}.")
            try:
                self._check_open_worker()
                if self.submitted_count == 0:
                    raise ValueError("ReCaVSR: cannot finish video with no submitted frames.")
                self.state = "FINISHING"
                self.work.put_nowait(None)
                self._wait_graceful()
                if self.encoded_count != self.submitted_count:
                    raise RuntimeError("ReCaVSR: encoder consumed an unexpected number of frames.")
                self._cancel()
                self.container.mux(self.stream.encode())
                self._cancel()
                if self.audio is not None:
                    samples, rate = self.audio
                    out = self.audio_stream
                    frame = av.AudioFrame.from_ndarray(
                        np.ascontiguousarray(samples[:2], dtype=np.float32),
                        format="fltp", layout=out.layout.name)
                    frame.sample_rate = rate
                    self._cancel()
                    self.container.mux(out.encode(frame))
                    self._cancel()
                    self.container.mux(out.encode())
                self._cancel()
                self._close_outputs()
                self._raise_error()
                self._cancel()
                self._check_path()
                self._device_safe = True
                self._ledger.clear()
                self._transfer = None
                # Keep acquisition bookkeeping intact through registry
                # removal. All resources are settled, but the output is not
                # committed until the following single state assignment.
                self._release_owner()
                self.state = "FINISHED"
            except BaseException as error:
                if self.state == "FINISHED":
                    # Interruption after the commit is visible to the caller,
                    # but cannot roll back a successfully committed output.
                    raise
                primary = self._remember(error)
                try:
                    self._abort_internal()
                except BaseException as cleanup_error:
                    self._abort_interrupted(cleanup_error)
                raise primary

    def close(self):
        """Compatibility alias for successful finalization."""
        self.finish()

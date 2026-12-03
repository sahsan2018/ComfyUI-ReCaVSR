"""Test-only observation of the real live candidate, not a replacement node."""
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def registry(vio):
    with vio._QUARANTINE_LOCK:
        return dict(active=len(vio._ACTIVE), quarantined=len(vio._QUARANTINED),
                    unacknowledged=len(vio._UNACKNOWLEDGED))


def settled(writer, vio):
    return dict(state=writer.state, submitted=writer.submitted_count, encoded=writer.encoded_count,
                acknowledged=writer._ack.is_set(),
                worker_alive=writer.thread is not None and writer.thread.is_alive(),
                device_safe=writer._device_safe, ledger=len(writer._ledger),
                transfer=writer._transfer is not None, handle=writer._handle is not None,
                container=writer.container is not None, exists=Path(writer.path).exists(),
                registry=registry(vio))


def install(nodes, video_type, management, server, directory, stack: ExitStack):
    """Forward all native work. One armed gate after an actual encoded frame.

    The gate polls the real consuming ComfyUI interrupt check; it never raises
    InterruptProcessingException itself. A missed interrupt is an error, not a
    passing cancellation. No registry mutations or cleanup retries.
    """
    directory = Path(directory)
    path = directory/"observer.jsonl"
    vio = sys.modules[nodes.__package__+".recavsr.video_io"]
    require(registry(vio) == dict(active=0, quarantined=0, unacknowledged=0),
            "nonempty initial Writer registry")

    def emit(event, **data):
        row = dict(event=event, prompt_id=server.last_prompt_id, t=time.perf_counter(), **data)
        with path.open("a", encoding="utf-8") as out:
            out.write(json.dumps(row, allow_nan=False)+"\n")

    writer = nodes.Writer

    class ObservedWriter(writer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            emit("writer_open", path=self.path, encoder=self.stream.codec_context.name)
            self._live_gate_seen = False

        def put(self, frames):
            result = super().put(frames)
            if not self._live_gate_seen and (directory/"arm-interrupt").is_file():
                self._live_gate_seen = True
                deadline = time.perf_counter()+30
                while self.encoded_count == 0:
                    management.throw_exception_if_processing_interrupted()
                    require(self.error is None and self.thread.is_alive(), "encoder failed before live gate")
                    require(time.perf_counter() < deadline, "no encoded frame at interrupt gate")
                    time.sleep(.02)
                emit("interrupt_gate", path=self.path, submitted=self.submitted_count,
                     encoded=self.encoded_count)
                while True:
                    management.throw_exception_if_processing_interrupted()
                    require(time.perf_counter() < deadline, "actual server interrupt not received")
                    time.sleep(.02)
            return result

        def finish(self):
            try:
                return super().finish()
            finally:
                emit("writer_finish", path=self.path, **settled(self, vio))

        def abort(self):
            try:
                return super().abort()
            finally:
                emit("writer_abort", path=self.path, **settled(self, vio))

    progress = nodes._UpscaleProgress.complete

    def complete(self, stats):
        result = progress(self, stats)
        emit("progress_complete", frames=stats.frames)
        return result

    save, transcode = video_type.save_to, video_type._save_transcoded

    def save_to(self, path, *args, **kwargs):
        emit("save_enter", source=str(self.get_stream_source()), path=str(path),
             codec=str(kwargs.get("codec")), format=str(kwargs.get("format")))
        result = save(self, path, *args, **kwargs)
        emit("save_return", path=str(path))
        return result

    def save_transcoded(self, container, path, *args, **kwargs):
        emit("transcode", path=str(path))
        return transcode(self, container, path, *args, **kwargs)

    stack.enter_context(patch.object(nodes, "Writer", ObservedWriter))
    stack.enter_context(patch.object(nodes._UpscaleProgress, "complete", complete))
    stack.enter_context(patch.object(video_type, "save_to", save_to))
    stack.enter_context(patch.object(video_type, "_save_transcoded", save_transcoded))
    return lambda: registry(vio)

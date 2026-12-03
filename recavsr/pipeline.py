"""Stage 1C production orchestration, independent of Torch and ComfyUI.

The runtime callbacks adapt existing model/tensor operations, not scheduling,
reference selection, submission counts or resource ownership. One invocation
owns its cursors, sessions, progress and fresh Writer output until handoff.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import logging
import os
import sys
import time
from typing import Callable

from .blocks import iter_decoded_blocks
from .frame_reader import _checkpoint
from .replay import RGB8Digest, ReplayVerifier
from .scheduling import BODY_FRAMES, BODY_LATENTS, PREFIX_FRAMES, PREFIX_LATENTS, padded_size, scaled_size


log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Geometry:
    input_hw: tuple[int, int]
    size: tuple[int, int]
    padded: tuple[int, int]


@dataclass(frozen=True)
class Runtime:
    """Callbacks configured by make_runtime(geometry, prepared), before entry.

    device_context() -> context manager for the selected producer device.
    make_writer(fps, audio, check_cancel) -> fresh Writer at trusted temp path.
    make_sessions() -> (VideoStream-like, DecoderStream-like or None).
    prepare(frames, valid, model_length) -> existing padded LQ tensor.
    sync() -> existing device synchronization (no-op for CPU).
    to_cpu(latent) -> existing latent.cpu(), VAE only.
    decode_vae(cpu_latents) -> unmodified public VAE result [1,T,H,W,3].
    finish_flash(raw, take, references, color_fix) -> cropped RGB8 batch.
    finish_vae(raw, start, take, references, color_fix) -> cropped RGB8 batch.
    Tensor callbacks must not retain source arrays or per-block temporaries.
    latent_channels comes from the transformer; rgb8_dtype from the runtime.
    """
    latent_channels: int
    rgb8_dtype: object
    device_context: Callable
    make_writer: Callable
    make_sessions: Callable
    prepare: Callable
    sync: Callable
    to_cpu: Callable
    decode_vae: Callable
    finish_flash: Callable
    finish_vae: Callable


@dataclass(frozen=True)
class ResultStats:
    frames: int
    blocks: int
    latent_frames: int
    raw_frames: int
    submitted: int
    encoded: int
    transformer_seconds: float
    decoder_seconds: float
    finalization_seconds: float
    elapsed_seconds: float


def _secondary(primary, operation, error):
    # Cleanup/logging must not replace the first operational BaseException.
    if error is primary:
        return
    try:
        primary.add_note(f"ReCaVSR: secondary {operation} failure: {error!r}")
    except BaseException:
        pass
    try:
        log.error("ReCaVSR: secondary %s failure", operation, exc_info=(
            type(error), error, error.__traceback__))
    except BaseException:
        pass


def _attempt(primary, operation, action):
    try:
        action()
    except BaseException as error:
        _secondary(primary, operation, error)


class _CloseOnce:
    """Explicit early close plus encompassing scope, never retry failed close."""

    def __init__(self, resource, label):
        self.resource = resource
        self.label = label
        self.attempted = False

    def close(self):
        if not self.attempted:
            self.attempted = True
            self.resource.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if exc is None:
            self.close()
        else:
            _attempt(exc, self.label, self.close)
        return False


@contextmanager
def _device_scope(context):
    # A device context must not suppress an operational failure or mask it
    # with an exit failure. Do not retry __exit__ or exit a failed __enter__.
    context.__enter__()
    try:
        yield
    except BaseException as primary:
        info = sys.exc_info()
        _attempt(primary, "device context exit", lambda: context.__exit__(*info))
        raise
    else:
        context.__exit__(None, None, None)


def _require_shape(value, expected, name):
    if tuple(value.shape) != expected:
        raise ValueError(f"ReCaVSR: {name} shape {tuple(value.shape)} != {expected}.")


def _submit(writer, runtime, pixels, count, geometry, cancel):
    _require_shape(pixels, (count, *geometry.size, 3), "RGB8 output")
    if pixels.dtype != runtime.rgb8_dtype:
        raise ValueError("ReCaVSR: expected RGB8 output dtype.")
    _checkpoint(cancel)
    writer.put(pixels)
    _checkpoint(cancel)


def _flash_block(runtime, geometry, decoder, latent, lq, block, writer, color_fix, cancel):
    cadence = (1, 4, 4, 4, 4, 4) if block.start == 0 else (4, 4)
    raw_count = submitted = 0
    chunks = iter(decoder.step(latent, lq))
    with _CloseOnce(chunks, "decoder iterator"):
        for expected in cadence:
            _checkpoint(cancel)
            try:
                raw = next(chunks)
            except StopIteration:
                raise ValueError("ReCaVSR: short FlashDecoder output.") from None
            _checkpoint(cancel)
            _require_shape(raw, (1, 3, expected, *geometry.padded), "FlashDecoder chunk")
            raw_count += expected
            take = min(block.valid - submitted, expected)
            if take:
                references = (None if color_fix == "none" else
                              block.references(block.start + submitted, block.start + submitted + take))
                pixels = runtime.finish_flash(raw, take, references, color_fix)
                _submit(writer, runtime, pixels, take, geometry, cancel)
                submitted += take
                del pixels, references
            del raw
        # Drain even a padded tail; extra chunks are errors, not silent truncation.
        _checkpoint(cancel)
        try:
            next(chunks)
        except StopIteration:
            pass
        else:
            raise ValueError("ReCaVSR: excess FlashDecoder output.")
        _checkpoint(cancel)
    if raw_count != block.model_length or submitted != block.valid:
        raise ValueError("ReCaVSR: FlashDecoder block accounting mismatch.")
    return raw_count, submitted


def _process_block(runtime, geometry, stream, decoder, block, writer, color_fix, cancel, latents):
    """Keep per-block temporaries inside a call that returns only scalars."""
    _checkpoint(cancel)
    lq = runtime.prepare(block.frames, block.valid, block.model_length)
    _require_shape(lq, (1, 3, block.model_length, *geometry.padded), "LQ block")
    _checkpoint(cancel)
    t0 = time.perf_counter()
    latent = stream.step(lq)
    runtime.sync()
    _checkpoint(cancel)
    t1 = time.perf_counter()
    length = PREFIX_LATENTS if block.start == 0 else BODY_LATENTS
    h, w = geometry.padded
    shape = (1, runtime.latent_channels, length, h // 16, w // 16)
    _require_shape(latent, shape, "latent block")
    raw = submitted = 0
    if decoder is None:
        cpu = runtime.to_cpu(latent)
        _require_shape(cpu, shape, "CPU latent block")
        latents.append(cpu)
        _checkpoint(cancel)
    else:
        raw, submitted = _flash_block(runtime, geometry, decoder, latent, lq, block,
                                     writer, color_fix, cancel)
        runtime.sync()
        _checkpoint(cancel)
    return length, raw, submitted, t1 - t0, time.perf_counter() - t1


def _write_vae(runtime, geometry, rgb, count, writer, color_fix, cancel, replay=None):
    submitted = 0
    for start in range(0, count, 4):
        _checkpoint(cancel)
        take = min(4, count - start)
        references = replay.read_exact(take) if replay is not None else None
        _checkpoint(cancel)
        pixels = runtime.finish_vae(rgb, start, take, references, color_fix)
        _submit(writer, runtime, pixels, take, geometry, cancel)
        submitted += take
        del pixels, references
    if replay is not None:
        _checkpoint(cancel)
        replay.finish()
        _checkpoint(cancel)
    return submitted


def _full_vae(runtime, geometry, prepared, latents, latent_count, model_count,
              processed, writer, color_fix, digest, cancel):
    _checkpoint(cancel)
    rgb = runtime.decode_vae(latents)
    # Do not reshape/crop first: that could conceal a wrong public VAE shape.
    raw = 4 * latent_count - 3
    if raw != model_count:
        raise ValueError("ReCaVSR: VAE latent timeline mismatch.")
    _require_shape(rgb, (1, raw, *geometry.padded, 3), "VAE output")
    _checkpoint(cancel)
    latents.clear()
    if color_fix == "none":
        submitted = _write_vae(runtime, geometry, rgb, processed, writer, color_fix, cancel)
    else:
        fingerprint = digest.snapshot() if digest is not None else None
        _checkpoint(cancel)
        reader = prepared.open_reference_reader()
        with _CloseOnce(reader, "reference reader"):
            replay = ReplayVerifier(reader, processed, (*geometry.input_hw, 3), fingerprint)
            submitted = _write_vae(runtime, geometry, rgb, processed, writer, color_fix, cancel, replay)
    return raw, submitted


def _verify_output(output):
    if output.identity is None:
        raise RuntimeError("ReCaVSR: committed output identity unavailable; preserving path.")
    stat = os.stat(output.path, follow_symlinks=False)
    if (stat.st_dev, stat.st_ino) != output.identity:
        raise RuntimeError("ReCaVSR: committed output identity changed; preserving replacement.")


def _remove_committed(output):
    # Best effort in the trusted UUID directory; not an adversarial race lock.
    try:
        _verify_output(output)
        os.unlink(output.path)
    except FileNotFoundError:
        pass


def _rollback_output(writer):
    output = writer.committed_output
    if output is not None:
        _remove_committed(output)


def _abort_if_uncommitted(writer):
    if writer.committed_output is None:
        writer.abort()


def _next_block(blocks, cancel):
    _checkpoint(cancel)
    block = next(blocks, None)
    _checkpoint(cancel)
    return block


def run_upscale(prepared, *, scale, decoder, color_fix, make_runtime, make_progress,
                wrap_output, check_cancel=None):
    """Run the actual EOF-driven lifecycle and hand off only a committed VIDEO.

    make_progress(known_frames, ui_total) returns an object with
    block(number, valid, processed, transformer_seconds, decoder_seconds),
    close() (console/resource close only), and complete(stats) (final UI/log).
    ui_total is 1 for unknown files or known block count + one final unit.
    For unknown input block() must not advance UI completion.
    wrap_output(path) constructs the final NodeOutput (not just VideoFromFile).
    Factories own any resources acquired before they return successfully.
    """
    if decoder not in ("flashdecoder", "vae") or color_fix not in ("none", "adain", "wavelet"):
        raise ValueError("ReCaVSR: unsupported decoder or color mode.")
    cancel = check_cancel
    writer = None
    try:
        _checkpoint(cancel)
        reader = prepared.open_reader()
        with _CloseOnce(reader, "inference reader") as input_owner:
            blocks = iter_decoded_blocks(reader.read)
            with _CloseOnce(blocks, "block iterator") as block_owner:
                block = _next_block(blocks, cancel)
                # The block iterator raises on empty input before configuration.
                in_hw = tuple(block.frames.shape[1:3])
                size = scaled_size(*in_hw, scale)
                if min(size) <= 0:
                    raise ValueError("ReCaVSR: scaled output dimensions must be positive.")
                geometry = Geometry(in_hw, size, padded_size(*size))
                known = prepared.known_frames
                known_blocks = None if known is None else (
                    1 + (max(0, known - PREFIX_FRAMES) + BODY_FRAMES - 1) // BODY_FRAMES)
                _checkpoint(cancel)
                started = time.perf_counter()
                runtime = make_runtime(geometry, prepared)
                _checkpoint(cancel)
                progress = make_progress(known, 1 if known_blocks is None else known_blocks + 1)
                with _CloseOnce(progress, "progress"):
                    _checkpoint(cancel)
                    with _device_scope(runtime.device_context()):
                        try:
                            _checkpoint(cancel)
                            writer = runtime.make_writer(prepared.fps, prepared.audio, cancel)
                            _checkpoint(cancel)
                            stream, decode = runtime.make_sessions()
                            if (decode is None) != (decoder == "vae"):
                                raise ValueError("ReCaVSR: runtime decoder mismatch.")
                            runtime.sync()
                            _checkpoint(cancel)
                            digest = (RGB8Digest() if decoder == "vae" and color_fix != "none"
                                      and prepared.requires_replay_digest else None)
                            latents = []
                            processed = submitted = raw_count = latent_count = model_count = number = 0
                            transformer_time = decoder_time = 0.0
                            while block is not None:
                                if block.start != processed:
                                    raise ValueError("ReCaVSR: noncontiguous input block.")
                                if digest is not None:
                                    digest.update(block.frames)
                                length, raw, sent, t, d = _process_block(
                                    runtime, geometry, stream, decode, block, writer, color_fix, cancel, latents)
                                valid = block.valid
                                processed += valid
                                model_count += block.model_length
                                latent_count += length
                                raw_count += raw
                                submitted += sent
                                transformer_time += t
                                decoder_time += d
                                number += 1
                                del block
                                _checkpoint(cancel)
                                progress.block(number, valid, processed, t, d)
                                block = _next_block(blocks, cancel)
                            if (not reader.eof or reader.failed or reader.decoded_count != processed
                                    or (known is not None and processed != known)):
                                raise ValueError("ReCaVSR: input EOF/count mismatch.")
                            # No borrowed buffer overlap. Close inference before VAE/replay.
                            block_owner.close()
                            input_owner.close()
                            _checkpoint(cancel)
                            if decode is None:
                                t0 = time.perf_counter()
                                raw_count, submitted = _full_vae(
                                    runtime, geometry, prepared, latents, latent_count, model_count,
                                    processed, writer, color_fix, digest, cancel)
                                decoder_time = time.perf_counter() - t0
                            if raw_count != model_count or submitted != processed or writer.submitted_count != processed:
                                raise ValueError("ReCaVSR: output frame accounting mismatch.")
                            _checkpoint(cancel)
                            t0 = time.perf_counter()
                            writer.finish()
                            finalization_time = time.perf_counter() - t0
                            if writer.committed_output is None or writer.encoded_count != processed:
                                raise ValueError("ReCaVSR: Writer did not commit expected frame count.")
                            _checkpoint(cancel)
                        except BaseException as primary:
                            if writer is not None:
                                _attempt(primary, "Writer abort", lambda: _abort_if_uncommitted(writer))
                            raise
                # Device and progress resources have exited; input closed above.
        output = writer.committed_output
        _checkpoint(cancel)
        _verify_output(output)
        result = wrap_output(output.path)
        _checkpoint(cancel)
        _verify_output(output)
        stats = ResultStats(processed, number, latent_count, raw_count, submitted, writer.encoded_count,
                            transformer_time, decoder_time, finalization_time, time.perf_counter() - started)
        progress.complete(stats)
        _checkpoint(cancel)
        _verify_output(output)
        return result
    except BaseException as primary:
        # Discover commitment even when finish raised after publishing FINISHED.
        # Never unlink a partial/unacknowledged/quarantined Writer's path here.
        if writer is not None:
            _attempt(primary, "committed output rollback", lambda: _rollback_output(writer))
        raise

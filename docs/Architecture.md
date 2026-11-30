# Architecture: existing baseline

Status: source review of checkout `a9c5b9b`, parent `8317694` (2.0.0); this is not an implementation specification. `a9c5b9b` is the current validated recovery baseline and contains a temporary decoded-frame-count workaround. Findings describe that checkout, not future EOF-driven behavior.

## Processing flow

```mermaid
flowchart TD
 A[File-backed VIDEO] --> B[FileFrames]
 C[IMAGE or component VIDEO] --> D[ArrayFrames]
 B --> E[Upscale node orchestration]
 D --> E
 E --> F[Prepare temporal block]
 F --> G[VideoStream transformer]
 G --> H[DecoderStream / FlashDecoder]
 G --> I[Optional full VAE]
 H --> J[Finish: color correction and RGB8]
 I --> J
 J --> K[Writer: pinned buffers and encoder thread]
 K --> L[Temporary file-backed VIDEO]
 L --> M[ComfyUI Save Video]
```

## Responsibilities
- `nodes.py`: model loader and upscaler schemas; source selection, output geometry, activation budget and model residency, encoder selection, session orchestration, progress, output wrapping. Input projection chunking and KV offload can be enabled by the node's fit calculation. The block schedule is materialized as a list proportional to input frame count.
- `recavsr/video_io.py`: `count_decoded_frames` decodes the active trim window; `FileFrames` then reads forward with a small cache. Trim uses stream-time-base PTS boundaries, with special cases for missing PTS that need regression coverage. `ArrayFrames` converts and retains the complete in-memory image batch as RGB8. `Writer` uses three pinned slots of four frames, a CUDA copy stream and an encoder worker. File audio is decoded/resampled into a full sample array and encoded as AAC, not packet-passed. The MP4 writer uses yuv420p and probes HEVC NVENC CQ19, H.264 NVENC CQ17, then CPU libx264 CRF14.
- `recavsr/session.py`: output sizing and 32-pixel padding; temporal schedule (21-frame prefix, then 8-frame blocks); frame resizing/padding; transformer and decoder sessions; color matching. `VideoStream` retains recurrent latents, KV cache, projection history, rolling RoPE and seeded noise state. `DecoderStream` retains decoding state.
- Model internals (`dit.py`, `cache.py`, loader and decoder code) should remain unchanged during the I/O milestones unless a reviewed necessity emerges.

## Current limitations
The scheduler trusts `source.total` and materializes `block_schedule(total)`. Baseline `a9c5b9b` counts frames in a complete first video decode, then opens the source again for inference: two video decode passes, not EOF-driven scheduling. Historical failure reporting distinguished 602 frames reported by the run from 597 successfully processed before a final-block tensor mismatch. The 597 is not established as the actual decoded source count; discrepancy and mechanism remain unconfirmed.

The goal is bounded video-frame and inference-state memory for file-backed FlashDecoder processing, not universal constant memory. IMAGE/component VIDEO inputs retain all frames; full VAE retains all latent blocks on CPU, concatenates them and decodes the timeline into an output tensor; audio is held as a full sample array. The writer queue is bounded, but `blocks = list(...)` grows with duration.

FlashDecoder output is yielded in stateful chunks; do not assume exact one-to-one timing between inference blocks and immediately available decoder output. Both decoder paths call `source.get(...)` as an argument to `finish()` even when `color_fix = none`; Python evaluates the lookup before `finish`, which only uses the reference frames for AdaIN or wavelet correction. An EOF-driven reader must retain frames for as long as the output processing actually needs them, then release them. The VAE path decodes after transformer processing and requests source frames from the beginning even with color correction disabled; a strictly forward-only bounded reader is not demonstrated to support this. Investigate avoiding unnecessary lookups without changing output or cache behavior. Full-VAE streaming redesign is deferred; define compatibility or a limitation before Stage 1 ships.

Exceptional cleanup is incomplete: normal execution closes writer/source, but no encompassing cleanup handles initialization, inference, cancellation, worker errors, flush errors and temporary output removal. Backpressure uses finite slots; bounded failure propagation and cancellation need tests. No deadlock has been reproduced. Writer assigns nominal frame rate; VFR, SAR, timestamps, color metadata and A/V sync remain unvalidated.

File audio uses the first audio stream, decodes it fully before trimming samples and re-encodes AAC. The writer selects mono or stereo and passes at most the first two channels; other layouts and synchronization need validation. Encoder probing opens a separate codec context before actual MP4 stream creation, so a successful probe does not establish successful encoding or flushing. Existing explicit choices also fall back down the encoder list. The node schema defaults `encoder` to `auto`, whereas the Python `execute()` signature defaults it to `h264` (CPU libx264); preserve the distinction when reviewing compatibility in Stage 3. The reported transformer time covers `stream.step()` and its synchronization, excluding block preparation. In the FlashDecoder path the reported decoder time includes decoding, source lookups, color correction (when enabled), RGB8 conversion, writer submission (including possible buffer waits), and synchronization; it is not isolated decoder compute. In the full-VAE path the reported decoder time covers the full timeline decode and subsequent output processing/submission. The `encode wait` log measures finalization after frame submissions, including writer closure (worker join, video flush, audio encoding/flush if present, output container close) and file-source closure, plus small surrounding overhead. It does not measure total concurrent encoding or earlier producer-side blocking.

The loader relies on ComfyUI model management, patchers and quantization operations. `pyproject.toml` declares no project dependencies; `requirements.txt` lists Triton and OpenCV headless. The code also relies on the surrounding ComfyUI runtime, PyTorch, PyAV and NumPy. This metadata alone is not a complete standalone environment specification; supported Windows/Triton and codec combinations require verification.

## Source references
- https://github.com/PedroMarinhoDev/ComfyUI-ReCaVSR/blob/8317694/nodes.py
- https://github.com/PedroMarinhoDev/ComfyUI-ReCaVSR/blob/8317694/recavsr/video_io.py
- https://github.com/PedroMarinhoDev/ComfyUI-ReCaVSR/blob/8317694/recavsr/session.py
- https://github.com/PedroMarinhoDev/ComfyUI-ReCaVSR/blob/8317694/README.md

Review the actual local tree and inherited tests/CI before implementation. Do not infer current upstream behavior from these historical links.

## Stage 0C testability extraction
Stage 0C relocated the existing geometry and schedule helpers and shared temporal constants to `recavsr/scheduling.py`, and the decoded-frame count and `FileFrames` implementation to `recavsr/frame_reader.py`. Existing import names in `session.py`, `dit.py` and `video_io.py` are preserved through imports. The algorithm, two-pass behavior, cache semantics, tensor preparation, encoder and model execution are unchanged. The historical baseline description above continues to describe `a9c5b9b`. CPU tests target the extracted production functions, not a separate implementation. Windows/Linux CI and the user-approved GPU smoke comparison passed; see TestingGuide.md and BenchmarkResults.md.


## Stage 1A: sequential input primitives (not yet wired into the node)
The active node still calls legacy FileFrames and count_decoded_frames and materializes the old schedule. In parallel, frame_reader.py now provides ResolvedVideoInput (one trim/rate resolution, no frame count query) and SequentialFrameReader (one forward decode traversal, sticky terminal EOF, strict geometry, transfer of RGB8 arrays and exception-safe container ownership). blocks.py supplies DecodedBlock and iter_decoded_blocks(read), using the shared scheduling constants without changing scheduling.py's standard-library-only helpers. A block owns its actual reference window, rejects invalid slices, and the iterator releases its local prior array before the next read; the consumer must also release its own block/views. There is no independent retained-frame cache. A failed read is not EOF and cannot resume. The reader closes its container, not the borrowed VIDEO; serialize metadata/audio/inference/replay on borrowed buffers.
The later node integration will use block-local references for synchronous FlashDecoder output, count raw and valid frames independently, avoid lookups for none, and replay source only for corrected full VAE. The single-pass guarantee excludes upstream trim-resolution scans and audio. This substage does not change the active inference loop, Writer, audio, model math or progress behavior. The legacy defect remains in the active path until 1C. Stage 1A is complete: revised primitives at `f7e2103` passed 111 focused local tests and 260 tests with one strict legacy xfail in the full suite on local Windows and hosted Windows/Ubuntu. Independent follow-up review confirmed all five corrections, including rejection of eager iterator materialization. This validates the isolated reader/block contracts, not native ComfyUI or GPU integration; see TestingGuide.md.

## Stage 1B.1: Writer lifecycle (implementation, validation pending)
The existing node still calls Writer.put/close, with close now an alias for finish. The Writer exclusively owns a fresh seekable MP4 file handle and passes it to PyAV. A fixed slot ledger holds destination, source, events, count and possibly-issued-transfer state independently of queue handoff. Torch-specific transfer operations are in writer_transfer.py and imported lazily; video_io.py retains the actual lifecycle, encoding and worker. One producer owns public operations. A startup gate and explicit worker acknowledgement protect PyAV ownership; the worker catches BaseException across its target. Timed queue waits check first error, health and optional producer cancellation. Finish drains FIFO work and flushes existing video/audio paths; abort stops work and settles potentially outstanding private-stream transfers before releasing buffers. Unproven CUDA transfers are retained in process-local quarantine and subsequent Writers on that device are rejected until restart; missing worker acknowledgement prevents unsafe container closure. Cleanup is best-effort where native APIs fail; incomplete files are never eligible for success. Encoder parameters, packet flow, slot defaults, legacy reader and node call sites remain unchanged. No surrounding node cleanup/cancellation wiring until 1C. Native indefinite waits cannot be safely preempted.

### Stage 1B.1 review corrections
Active ownership is registered before acquiring the file or starting transfers. Successful finish or proven cleanup removes that owner. Abort sets an independent stop flag, retries failing Python signals at most twice, and waits for explicit acknowledgement; unexpected cleanup exceptions preserve the primary failure and leave the independent owner retained. Device lockout checks unresolved aborted/aborting active owners as well as transfer quarantine. Once worker ownership is settled, the private copy stream can settle outstanding transfers or the intact ledger can transfer to quarantine. A failed close retains the uncertain resource and its owner without automatically locking out a device whose transfers and worker ownership are already settled. Separate close-attempt tracking avoids clearing both output references before either operation; an interrupted or failed native close is not blindly retried. Retry initial file identity capture while the original handle is still available; otherwise preserve the path with an unverifiable-ownership diagnosis. This is conservative retention, not an automatic recovery mechanism. Arbitrarily repeated asynchronous exceptions and blocked native calls cannot be made universally safe; Stage 1C must still own encompassing node cleanup.

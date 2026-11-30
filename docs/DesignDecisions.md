# Design decisions

Initial decisions; amend with dated entries as implementation proceeds.

| Decision | Rationale | Status |
|---|---|---|
| Select ReCaVSR INT8 / FlashDecoder | Preferred temporal fidelity in several clips; faster measured throughput and stable video-frame memory | Accepted for current test suite |
| Retain RelayVSR 4x | Strong detail, native integration and useful comparison | Accepted |
| Deprioritize SeedVR2 and FlashVSR+ | Slower measured alternatives, no established compensating quality advantage on tested clips | Accepted, revisit on new evidence |
| Keep clean upstream main, pinned validated baseline and development branch | Reproducibility, rollback and independent features | Accepted |
| Separate development and installed checkouts | Avoid duplicate node imports and accidental disruption | Accepted |
| Count decoded frames as temporary workaround | Avoids reliance on metadata count for scheduling without model changes | User observed matching input/output counts on complete 898- and 1,993-frame Falls runs; original failing video not documented as successfully retested |
| Replace workaround with EOF-driven input | Avoid extra decoding and metadata dependence | Stage 1 design approved; implementation staged, not active in 1A |
| Preserve temporal state across blocks | Independent batches can introduce discontinuities | Accepted |
| Optional configurable encoder node | Preserve current workflow defaults and minimize widget clutter | Proposed |
| Prefer RGB8 FFV1 intermediate where supported | Avoid additional lossy compression/chroma reduction before interpolation | Proposed; bit-exact round trip must be tested |
| Keep hardware/package environment unchanged initially | Working Blackwell stack is valuable | Accepted |
| Treat source artifact amplification separately from model instability | Lanczos exposed similar couch defect; not proof of every artifact's cause | Accepted |

Open questions: original EOF reproduction and actual source count; full/tiled VAE runtime validation; borrowed-buffer behavior in EZi; audio and SAR/VFR behavior; final save remux behavior; long-duration visual drift review; sustained temperature limits and cooling. No objective quality scores or universal model ranking have been established.

## Encoder and test policy

The current encoder selection falls back down its existing order, including explicit choices. For future configurable encoding, the recommended policy is that explicit choices fail clearly when unavailable; automatic mode may use documented fallback. Any changed fallback policy requires schema and workflow compatibility review. RGB-compatible FFV1 must preserve submitted post-quantization RGB8 samples exactly on decode; lossless encoding of converted YUV samples is a different guarantee. Neither preserves the original floating-point output exactly.

Stage 0C design approved: pytest with a separate uv-managed Python 3.12 test environment, pinned test-only dependencies, generated PyAV fixtures and Windows/Ubuntu CPU CI. Extract scheduling and file-backed reader logic mechanically into lightweight modules, keeping existing imports and behavior. No dependency changes to EZi, model changes or production bug fixes are authorized. Stage 0C completed local and hosted CI and a user-approved GPU smoke comparison; see TestingGuide.md and BenchmarkResults.md.


## Stage 1 approved architecture (following Codex read-only review)
- Single pass means one sequential video decode for FlashDecoder inference after trim resolution, for all color modes. Preserve ComfyUI's public negative-trim resolution, which may scan metadata-poor media before inference, and upstream strict trim behavior. Never use get_frame_count for the file schedule or progress. Preserve existing raw stream PTS filter, integer boundary conversion, duration-zero convention and missing-PTS admission before terminal boundary. No new VFR, origin normalization, rotation or crop policy.
- Resolve trim and nominal rate once before opening an inference reader. Serialize audio, reader and optional replay for a shared borrowed BytesIO; no simultaneous containers on that buffer. Preserve audio semantics, source stability for the run, and verify borrowed-buffer reuse. Separate audio and trim/rate probes are not inference video traversals.
- A sequential reader transfers actual RGB8 arrays; a caller-owned DecodedBlock holds the trim-relative start, valid length derived from the array and shared model length (21 prefix, 8 body). Strict nonempty half-open reference slices; no duplicate reader cache or implicit eviction. Release the block and views before the next read. Preserve prepare_block tensor padding and one continuous transformer/FlashDecoder state. Drain each step, enforce raw model count and valid submitted count; no padded output or silent deficits.
- FlashDecoder yields all block output synchronously (first latent 1 RGB, later latents 4). No multi-block retention queue. Skip reference lookup for color none. Full VAE retains existing whole-timeline decode; for corrected file input replay the same resolved trim sequentially after closing inference, require matching count/geometry and stable source. No replay for none; array/component input uses its existing in-memory frames. Full/tiled VAE and audio remain duration-dependent.
- Initially use count-only console progress for unknown file totals and completion-only ComfyUI progress; known array counts may be determinate. Explicit cooperative interruption checks independent of progress events. Completion only after output finalization and cleanup.
- Before activating EOF processing, make Writer acquisition, success and abort exception-safe, including slot ownership, worker errors, backpressure, BaseException cancellation, joining before container closure and incomplete output cleanup. Native calls that never return cannot be safely preempted by this cooperative design. Preserve encoder/defaults, slot count and normal packet flow; broader lifecycle redesign Stage 2.
- Separate substage commits on feature/eof-streaming: 1A reader/blocks alongside active legacy code; 1B Writer safety; 1C actual node integration and production orchestration with narrow CPU-testable callables; 1D validation and docs. Keep existing strict cache xfail until the active path changes. CPU CI remains Torch-free; real tensor/Writer paths can use an isolated runtime test layer. Require matched-seed GPU comparison with baseline variability measured before choosing tolerance, and independently probe saved files (Save Video can transcode with some settings). No inference/math, model, encoder or environment changes without reviewed necessity.

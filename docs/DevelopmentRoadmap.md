# Development roadmap

Goal: reliable long-video restoration with continuous ReCaVSR inference, configurable streaming output and optional interpolation. INT8 ConvRot with FlashDecoder is the primary configuration; RelayVSR 4x remains a comparison/fallback. Listing a milestone does not authorize implementation. Each milestone requires design review, a branch from development, focused regressions, baseline comparison and approval before merge. Keep the validated baseline unchanged.

## Stage 0A: repository setup — completed
Fork and separate development checkout established, with upstream `main` and recovery point `local/validated-baseline`. Preserve attribution and licensing. Out of scope: inference changes.

## Stage 0B: project foundation documentation — completed (PR #1)
Review source, baseline diff, inherited tests and CI; document observations, limitations and decisions. Acceptance: consistent descriptions and provenance, no production changes, preserve historical records. Out of scope: feature implementation and enabling publishing.

## Stage 0C: testing infrastructure and CPU CI — completed (PR #2)
Design isolated CPU unit tests and generated-media PyAV integration tests in a development environment separate from EZi. Approved design: pytest, separate uv-managed Python 3.12 environment, PyAV and NumPy, Windows/Linux CI, and mechanical extraction of scheduling and file-reader code with original imports preserved. Tensor-level padding tests remain a separate GPU/Torch-enabled path. Completed local Windows and hosted Windows/Ubuntu validation (149 passed, 1 strict xfail on each), independent code review, and GPU smoke comparison of `a9c5b9b` against `2d7d49f`. User accepted comparable visual quality and expected saved frame counts with randomized seeds for this mechanical extraction; numerical parity was not tested. Future inference-facing changes require matched-seed comparison. See BenchmarkResults.md and TestingGuide.md. Acceptance: reproducible setup and CPU CI, no weights or GPU initialization for isolated tests, clear dependencies and documented commands. Regression: existing GPU parity remains available. Out of scope: package changes in active ComfyUI, publishing workflow changes, model changes.

## Stage 1: single-pass EOF-driven input — 1A complete; 1B.1 implementation
Replace the count-first workaround for file-backed input with decoded-frame-driven scheduling. Preserve 21-frame prefix, 8-frame subsequent blocks, last-frame padding, actual valid counts and continuous state; metadata is progress guidance only. Caller-owned decoded blocks retain source frames through synchronous FlashDecoder output; enforce raw and valid frame counts. Full VAE uses conditional reference replay for file-backed color correction, not for none; full-VAE streaming redesign is deferred. The one-pass guarantee applies after trim resolution, excluding audio and possible ComfyUI duration scans for end-relative trims. Acceptance: one sequential decode, exact output counts, bounded frame and inference-state memory, correct trim, color correction and array/component behavior; no empty inference block. Test missing timestamps, short reads, decode errors, empty inputs, cancellation and cleanup. Cleanup needed for safe Stage 1 is required here. Approved sequence: 1A reader and lazy blocks alongside legacy path; 1B Writer success/abort safety before node changes; 1C integration including progress, cancellation, VAE/array/audio compatibility and replacement of legacy tests; 1D matched-seed GPU and final validation. Stage 1A completed in draft PR #3 (`1139983`, corrected at `f7e2103`): 111 focused local passes, 260 passed and one strict legacy xfail on local Windows and both hosted platforms; all five independent review findings resolved, including the eager iterator mutation. The new primitives remain inactive in the node. Stage 1B design approved: 1B.1 Writer lifecycle and Torch-free regressions; 1B.2 standalone native runtime validation and closeout before 1C. See DesignDecisions.md and TestingGuide.md for scope and verification. Out of scope: model math and encoder defaults.

## Stage 2: streaming resource reliability and lifecycle
Systematically define ownership and cleanup of source, writer, buffers, thread and temporary output. Acceptance: bounded failure propagation, cancellation and backpressure; no leaked resources or successful partial output; subsequent workflow succeeds where practical. Regress normal processing, initialization, producer, worker and flush failures. Out of scope: new codec features and full-VAE streaming redesign.

## Stage 3: configurable streaming encoding
Design optional encoder configuration, retaining current auto defaults. Evaluate FFV1/MKV RGB8, YUV444 and configurable NVENC. Recommended policy for new explicit selections: fail clearly when unavailable; auto may use documented fallback. Further fallback requires explicit design approval, including compatibility with existing workflows. Acceptance: actual initialization and codec/container/pixel-format compatibility, odd dimensions, runtime and flush failures, exact RGB8 sample round trip and final Save Video verification without silent re-encoding. RGB8 losslessness preserves submitted samples after quantization; lossless converted YUV preserves YUV samples instead. Regress bounded buffers, backpressure, audio/no audio and cleanup. Out of scope: claims of floating-point losslessness or unverified hardware lossless modes.

## Stage 4: diagnostics and performance instrumentation
Measure input decode, preprocessing, transformer, decoder/postprocessing, transfer/queue wait, encoding, finalization and prompt time separately. Acceptance: meaningful counts, codec and failure context, documented measurement boundaries and opt-in synchronization where needed. Regress output and timing overhead. Out of scope: speculative optimization.

## Stage 5: audio and media fidelity
Investigate stream selection, layouts, trims, packet passthrough versus re-encoding, memory, SAR, color metadata, timestamps and A/V sync. Acceptance: documented supported timing and audio behavior with generated and representative media. Regress no-audio and trims. Out of scope: untested VFR preservation claims.

## Stage 6: scene-aware temporal processing
Design optional detection and reset of all relevant transformer and decoder state. Acceptance: default off, exact frame counts and no duplicated padding; test hard cuts, dissolves, flashes and false positives. Regress continuous default behavior. Out of scope: automatic writer restart without justification.

## Stage 7: source preprocessing
Evaluate optional mild denoise, deblock and antialiasing against source artifacts and reference pairs. Acceptance: default off, preserved timing and streaming with visual comparisons. Regress default output and frame count. Out of scope: mandatory filtering or erasure of genuine texture.

## Stage 8: frame interpolation integration
Re-evaluate RIFE TensorRT on Blackwell with a verified lossless file intermediate first. Acceptance: scene cuts, frame counts, timestamps, audio and final compression validated. Regress standalone restoration. Out of scope: direct streaming before standalone stages are robust.

## Stage 9: performance and thermal optimization
Profile measured bottlenecks and sustained temperatures; evaluate supported cooling, power and kernel/precision changes with matched quality. Acceptance: reproducible baseline comparisons and documented limits. Regress fidelity and memory. Out of scope: global package updates or speculative tuning.

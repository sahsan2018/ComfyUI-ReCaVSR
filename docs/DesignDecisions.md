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
| Replace workaround with one-pass EOF-driven input | Avoid extra decoding and metadata dependence | Planned, design review pending |
| Preserve temporal state across blocks | Independent batches can introduce discontinuities | Accepted |
| Optional configurable encoder node | Preserve current workflow defaults and minimize widget clutter | Proposed |
| Prefer RGB8 FFV1 intermediate where supported | Avoid additional lossy compression/chroma reduction before interpolation | Proposed; bit-exact round trip must be tested |
| Keep hardware/package environment unchanged initially | Working Blackwell stack is valuable | Accepted |
| Treat source artifact amplification separately from model instability | Lanczos exposed similar couch defect; not proof of every artifact's cause | Accepted |

Open questions: original EOF reproduction and actual source count; VAE behavior for forward-only input; CPU CI design; audio and SAR/VFR behavior; final save remux behavior; long-duration visual drift review; sustained temperature limits and cooling. No objective quality scores or universal model ranking have been established.

## Encoder and test policy

The current encoder selection falls back down its existing order, including explicit choices. For future configurable encoding, the recommended policy is that explicit choices fail clearly when unavailable; automatic mode may use documented fallback. Any changed fallback policy requires schema and workflow compatibility review. RGB-compatible FFV1 must preserve submitted post-quantization RGB8 samples exactly on decode; lossless encoding of converted YUV samples is a different guarantee. Neither preserves the original floating-point output exactly.

Stage 0C design approved: pytest with a separate uv-managed Python 3.12 test environment, pinned test-only dependencies, generated PyAV fixtures and Windows/Ubuntu CPU CI. Extract scheduling and file-backed reader logic mechanically into lightweight modules, keeping existing imports and behavior. No dependency changes to EZi, model changes or production bug fixes are authorized. The initial pins and test execution require CI validation; GPU smoke testing remains a merge requirement.

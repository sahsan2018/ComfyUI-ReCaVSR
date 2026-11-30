# Benchmark record

User-observed results from prior project logs and visual evaluations, November 2026; these were not independently reproduced during the source review and are not upstream published claims. FPS values are derived from frame counts and prompt times where applicable. Raw logs are intentionally not included. Exact per-run revisions and hashes were not recorded for every historical test. Current known baseline: upstream `8317694`, local fix `a9c5b9b`.

## Environment
Windows 11 Pro; Intel Core Ultra 7 265K; 64 GB RAM; RTX PRO 5000 Blackwell 48 GB (48935 MiB device telemetry); driver 621.14; EZi 3.30.3; ComfyUI 0.46.0-54-gef507153a; Python 3.12.10; PyTorch 2.11.0+cu130; cuDNN 91900; comfy-kitchen 0.2.42; comfy-aimdo 0.6.0. NORMAL_VRAM, cudaMallocAsync, DynamicVRAM enabled, CK attention. Shared model directory. No package changes required for the selected model.

## Baseline settings
ReCaVSR: transformer_int8_convrot.safetensors, flashdecoder.safetensors, prompt.safetensors, scale 4, kernels fast, color fix none, KV offload false, seed 42 for controlled comparisons, encoder auto (HEVC NVENC selected). File-backed VIDEO input. RelayVSR: native 4x INT8 template, RelayFlash, detail 1 unless otherwise noted, auto VAE precision; FFV1 yuv444p output for controlled performance runs. FlashVSR+: Turbo, TinyDecoder, resident policy for streaming. Different output encoders and historical cold/warm conditions limit direct comparability.

## ReCaVSR duration scaling
| Frames | Source | Prompt seconds | FPS | Peak GPU GiB | Peak working set GiB | Peak private GiB | Min free RAM GiB | Peak C |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 60 | 640x480 | 8.86 warm avg | 6.77 | 19.95 | 9.16 | 27.94 | 24.80 | 68.23 |
| 180 | 640x480 | 24.16 | 7.45 | 20.23 | 9.85 | 28.65 | 24.36 | 71.84 |
| 300 | 640x480 | 39.33 | 7.63 | 20.40 | 9.17 | 28.76 | 24.63 | 80.03 |
| 597 processed | 640x480 | 78.16 failed | — | 20.59 | 9.59 | 29.40 | 24.26 | 84.30 |
| 898 | Lower Falls 720x480 | 136.29 | 6.59 | 21.28 | 9.75 | 30.28 | 23.90 | 84.69 |
| 1993 | Upper Falls 720x480 | 307.21 | 6.49 | 21.72 | 9.76 | 30.52 | 23.88 | 86.34 |

GPU numbers are device-wide sampled usage, not allocator measurements. Private bytes are committed private memory, not necessarily resident RAM. Run boundaries inferred from timestamps. Falls outputs 2880x1920; the user independently confirmed matching input and output counts for both complete runs. Lower/Upper reported transformer 82.8/189.3s, reported decoder 24.2/55.1s, node time 134.3/302.7s. Source inspection shows that the transformer interval includes step synchronization but excludes input block preparation; the FlashDecoder interval also includes source lookups, output postprocessing/RGB8 conversion, writer submission and possible buffer waits, and synchronization. It is not pure decoder compute. The reported `encode wait` of 0.0s (rounded to one decimal place) measures finalization after frame submission, including writer closure and file-source closure, not total encoding or earlier producer-side blocking. No isolated encoder or decoder compute measurement was recorded. Peak power 299.89/303.41W. Upper run reached steady approximately 84–86C at 57–59% fan. 85C is a conservative project threshold, not a verified device limit. Clock limiting reasons not recorded. No observed substantial memory growth with duration in these runs; this is not proof of unlimited scaling, particularly with audio or full VAE.

Original failure: 602 frames reported by the run, 597 successfully processed before the final-block tensor mismatch 9600 vs 4800. The actual decoded source count, discrepancy and failure mechanism remain unconfirmed. Explicit 10s trim worked. The temporary count patch was subsequently used for full Falls runs according to project progression; the original failing video has not been documented as successfully retested. Full Wan VAE exhausted practical GPU headroom on a short clip; BF16 and exact kernels did not eliminate couch texture degradation.

## Alternatives
| Model / configuration | Frames | Prompt seconds | FPS | Notes |
|---|---:|---:|---:|---|
| RelayVSR 4x | 60 | 12.095 warm avg | 4.96 | FFV1; peak GPU 10.21 GiB |
| RelayVSR 4x | 300 | 53.965 warm avg | 5.56 | FFV1; detail varied in this test series |
| ReCaVSR | 60 | 21.24 cold / 8.86 warm | 2.82 / 6.77 | HEVC NVENC |
| FlashVSR+ Turbo Tiny standard | 60 | 60.415 warm avg | 0.99 | model offload; peak working set 28.93 GiB |
| FlashVSR+ Turbo Tiny resident standard | 60 | 54.29 warm | 1.11 | peak working set 24.99 GiB |
| FlashVSR+ Turbo resident streaming | 180 | 186.66 cold | 0.96 | peak working set 18.19 GiB |
| FlashVSR+ Turbo resident streaming | 300 | 277.44 warm | 1.08 | peak working set 18.40 GiB; temp disk estimate 7.20 GiB |
| SeedVR2 custom 7B FP16, tiled | 58 | 208.60 | 0.28 | worse visual results on this test; allocator reserved 40.03 GiB |

Native SeedVR2 7B 2x was visually competitive but 4x showed severe blockiness; native sharp checkpoint did not resolve it. RelayVSR 2x had grid/text artifacts not observed in its 4x variant. FlashVSR+ Base full VAE tested briefly but no compelling gain. These results are configuration-specific, not general rankings.

## Qualitative observations (user assessment)
| Clip | Finding |
|---|---|
| Couch, 640x480 60fps | Both Relay and ReCa amplify texture deterioration; Lanczos and careful source inspection revealed similar preexisting defect. Exact cause unconfirmed. |
| Grainy Perfume | ReCa better lettering, powder/grains and stability during changing sunlight. |
| Portrait | ReCa sharper and more stable; both struggle with source cross-hatch patterns on nose/lips. |
| Cyber Samurai | Near tie; ReCa slightly sharper; both struggle with fine moving geometry. |
| Lower/Upper Falls, 10s trims | ReCa more stable; Relay shows pulsing. Both show reconstructed-detail artifacts; origin not definitively established. |

No blinded scores or objective reference metrics. Pulsing mechanism not established. Full Upper Falls beginning/middle/end visual comparison remains unrecorded. Keep source files locally and record checksums and precise settings for future tests.

## Stage 0C GPU smoke comparison (2026-11-29)
User-run on the existing EZi installation, validated baseline `a9c5b9b` versus reviewed candidate `2d7d49f`. Both launch logs report ComfyUI 0.46.0-54-gef507153a, embedded Python 3.12.10, PyTorch 2.11.0+cu130, DynamicVRAM and CK attention. Same 60-frame couch input, 640x480 -> 2560x1920, 4x INT8 ConvRot, fast kernels, FlashDecoder, no color fix, auto selecting HEVC NVENC, six blocks. Seeds randomized to force execution rather than cached output; exact seeds and decoded hashes not recorded. One cold and two warm runs per revision.

| Metric | Baseline | Candidate |
|---|---:|---:|
| Cold prompt seconds | 11.50 | 11.37 |
| Warm prompt seconds (1 / 2) | 8.96 / 9.05 | 9.04 / 9.13 |
| Mean warm prompt seconds | 9.005 | 9.085 |
| Mean warm prompt FPS (60 / mean seconds) | 6.66 | 6.60 |
| Cold node seconds | 10.4 | 10.2 |
| Mean warm node seconds | 8.55 | 8.65 |
| Mean warm reported transformer seconds | 5.15 | 5.25 |
| Mean warm reported decoder seconds | 1.55 | 1.60 |
| Finalization seconds (all runs) | 0.1 | 0.1 |
| Peak sampled GPU MiB | 21342 | 21596 |
| Peak sampled working set GiB | 9.51 | 9.50 |
| Peak sampled private memory GiB | 28.09 | 28.15 |
| Minimum available RAM GiB | 21.76 | 21.82 |
| Peak sampled GPU temperature C | 69.70 | 71.74 |
| Peak sampled GPU power W | 303.01 | 304.20 |
| Peak fan % | 39 | 40 |
| Processed frames (each run) | 60 | 60 |

Baseline telemetry and console timing came from separate repetitions after a restart, per user clarification; do not correlate them as synchronized samples. Device-wide GPU telemetry and process/OS memory samples are not allocator measurements. Warm mean prompt difference +0.080 s (+0.89%); peak sampled GPU difference +254 MiB (+1.19%); no meaningful performance or memory regression apparent in this small smoke sample. Private memory returned to roughly 16.7 GiB after each run. This does not establish long-duration leak freedom or statistical equivalence. User confirmed comparable visual quality and expected saved frame counts, and restored the active installation to the baseline. Raw output probe results were not supplied, and matched-seed/pixel-level parity was not performed. The user approved the smoke evidence for Stage 0C completion; all runtime changes in this milestone were mechanical module extraction. Preserve this baseline and use controlled matched seed sequences (e.g. 42/43/44) for future inference-facing regression tests.

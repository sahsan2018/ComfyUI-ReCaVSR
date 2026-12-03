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

## Stage 1B.2 standalone native Writer validation (2026-11-30)
User-run five-group matrix, baseline `a9c5b9b` vs candidate `428a541` (production package identical to accepted `3d9b6e0`). Existing EZi embedded Python 3.12.10, Torch 2.11.0+cu130, PyAV 18.0.0, NumPy 2.3.2, RTX PRO 5000 Blackwell (one visible CUDA device, CC 12.0). User supplied summary JSON, not media; results and hashes rechecked, no raw private reports committed. Exact hashes here refer to the reports, not independently re-encoded media on this review machine.

### Correctness and recoverable failures
| Case | Jobs | Result |
|---|---:|---|
| CPU libx264 CRF14, video-only / mono / stereo / 3 input channels | 8 | All four baseline/candidate MP4 hashes identical; exact RGB8 input and decoded hashes; matching AAC sample counts/timestamps/PCM |
| CUDA libx264 CRF14, HEVC NVENC CQ19, H.264 NVENC CQ17, native and cudaMallocAsync | 12 | All six baseline/candidate MP4 hashes identical; exact input and decoded hashes; each codec also identical across allocators |
| Candidate recovery, copy-then-error and cancellation after actual copy submission | 2 | Four sequences preserved exception identity, settled private stream once, removed partial, no retained registries and successful same-process follow-up; four libx264 outputs identical to CPU/CUDA no-audio baseline |

61 frames at 320x240/60fps per successful correctness or recovery run, including noncontiguous views, non-default CUDA producer stream and final partial batch. 1,464 frames exact pre-encode verification in total. Audio input 48,800 samples/channel at 48kHz, decoded 50,176 samples/channel in all enabled cases; parity not sample-exact duration. Stereo and 3-channel input output files identical (first two channels preserved, not downmixed). CPU/CUDA video-only libx264 output 843,754 bytes, HEVC NVENC 394,349 bytes, H.264 NVENC 544,354 bytes. Recovery libx264 output SHA-256 `73326515d7f39b6cca877ec3d0668fb28eb6b9a2b009906e3923930d633dfd6c`. All CUDA correctness and recovery-success runs returned to initial live Torch allocation 921,600 bytes. Peak CUDA correctness allocations 7.91 MiB baseline; candidate libx264 9.67 MiB and NVENC 7.91 MiB; recovery-success peaks 9.67 MiB. Recovery native allocator reserved 28->52 and 80->104 MiB vs async 32->32 MiB in both success sequences; caching observation, not proof of leak or unlimited stability. No driver fault induced; real copy may have completed before injected Python error. Small single-run correctness timings not treated as controlled performance results.

### Production and sustained throughput (HEVC NVENC CQ19)
2560x1920/60fps, cudaMallocAsync, same-drive buffered output, one 61-frame warm-up plus three measured repetitions per revision per workload. Separate child per revision; baseline first for each separately invoked group. No pre-encode/decoded RGB8 hashes during benchmarks; independent full decode verifies geometry, count and every timestamp, output hashes checked after timed interval. No fsync or cache controls. Timed construction, generation/enqueue, submission/backpressure and finalization; excludes base pattern preparation and output decode/hash. Asynchronous phase times not isolated device compute.

| Metric | 300 baseline | 300 candidate | 1200 baseline | 1200 candidate |
|---|---:|---:|---:|---:|
| Warm-up FPS | 43.956 | 50.463 | 44.417 | 50.499 |
| Measured FPS 1 | 63.214 | 65.744 | 66.704 | 66.735 |
| Measured FPS 2 | 65.444 | 66.942 | 66.732 | 68.490 |
| Measured FPS 3 | 66.087 | 65.217 | 67.286 | 68.675 |
| Median FPS | 65.444 | 65.744 | 66.732 | 68.490 |
| Median seconds | 4.584107 | 4.563120 | 17.982338 | 17.520820 |
| Median init ms | 0.749 | 1.185 | 0.713 | 1.233 |
| Median generation/enqueue s | 0.075162 | 0.169012 | 0.279767 | 0.688249 |
| Median put s | 4.271560 | 4.172688 | 17.310059 | 16.593880 |
| Median finalization s | 0.179688 | 0.181122 | 0.194984 | 0.198377 |
| Peak allocated MiB | 506.25 | 675.00 | 506.25 | 675.00 |
| Initial/final allocated MiB (each run) | 56.25 | 56.25 | 56.25 | 56.25 |
| Maximum reserved MiB | 1056 | 960 | 1376 | 960 |
| Maximum process peak working set MiB | 1483.90 | 1484.68 | 1484.80 | 1483.63 |
| Output bytes (each run) | 22011204 | 22011204 | 81547154 | 81547154 |

Median throughput +0.4599% and +2.6341%; neither crosses 5% regression investigation gate. Small samples and fixed revision order do not establish statistically significant speedup. Candidate reserved MiB after warm-up/three repetitions: 800/960/960/960 at both lengths; baseline 1056/1056/1056/1056 (300) and 864/928/1376/1376 (1200). Raw allocator stats only, not device-wide peak VRAM, and process lifetime peak working set includes independent verification. Extra peak live allocation 168.75 MiB equals twelve RGB8 source frames at this geometry, consistent with (not proof of) strong source retention. No duration growth between tested lengths; no inference-wide or indefinite-duration guarantee. All six measured 300-frame outputs SHA-256 `257a2d484473510e6557f39aed5b79dafb9df5fbd13d87cf55fd98f2de51ba50`; all six 1200-frame outputs `68229d59fcd9806d581fb68b229de48c018768ce770f48958d9fc189b4af2eeb`; all four warm-ups `58a0905183ad85a2502c18b6fccdce89ccff2e9f6a01657e04a00e1f7ebeada0`. All frame counts and PTS correct. Total 26 jobs, 1,464 exact-checked frames + 9,000 measured benchmark frames + 244 warm-up frames = 10,708 successful frames. Standalone native acceptance approved; retain owned-handle output and source retention. Re-evaluate high-bandwidth lossless I/O in Stage 3. Stage 1C/1D still needed for actual node and matched-seed inference, saved output and long-video memory checks. No deployment or merge.


## Stage 1D.1 native synthetic smoke (accepted, not a benchmark)
Independent local validation of runner 8749c7d, recovery baseline a9c5b9b and production candidate 5648b5a. Existing RTX PRO 5000 Blackwell, Python 3.12.10, Torch 2.11.0+cu130, PyAV 18.0.0, NumPy 2.3.2, ComfyUI ef507153, cudaMallocAsync, CK attention and active ModelPatcherDynamic verified in both preflight children. Both actual INT8 ConvRot/FlashDecoder fast, seed 42, 4x, auto/HEVC NVENC synthetic FFV1 smokes completed one transformer step and independently decoded one 1280x960 frame at 30fps, PTS zero, silent. Loader call 0.12s baseline / 0.11s candidate; upscale call 24.83s / 22.85s. Single process-cold observations, not controlled benchmarks; dynamic loading defers weight preparation into inference. No numerical parity, long-video resource scaling, live-server or Save Video result yet. Raw reports and generated outputs retained locally. Hosted CPU run 46808797443: 549 passed per platform; local 548 passed/one permission skip.


## Stage 1D.2A native synthetic parity (accepted)
Independent local validation of 2db69f2 on the previously verified embedded runtime, fixed seed 42, INT8 ConvRot, FlashDecoder, fast, 4x, HEVC NVENC. Each revision/case: one uncaptured warm-up and two captured runs. For 1-frame and 30-frame cases, all baseline repeatability, candidate repeatability and matched comparisons exact. One-frame raw diagnostic all four captures 3,686,400 bytes, byte-identical with independently verified hashes, zero MAE/MSE/max error/changed channels/changed pixels, JSON null PSNR. All outputs independently decoded 1280x960 30fps, correct count/PTS, one or three completed steps respectively. No numerical tolerance, performance claim, private media or identifying data. Hosted CPU 583 each (46811139120), local 582 passed/one permission skip. 1D.2B, long-video scaling and live integration not yet verified.


## Stage 1D.2B native functional matrix (accepted)
Independent review of ca9d356: 22 cases passed, 21 exact matched ordered RGB8 comparisons, one candidate-only EOF completion. Independent decode 43 outputs/1665 frames, HEVC yuv420p, count, geometry, rational FPS and every PTS. Dense actual full-tensor Wan2.2 decode and tiled route nine spatial decode calls per revision, 16x16 maximum latent positions, overlap 4, full temporal extent; corrected file replay exact against candidate IMAGE. Native AAC synthetic fractional-rate evidence matches CPU 48048 source/49072 presented/49152 decoded; local media also preserved sample-index trim and priming (not perfect A/V synchronization). No raw byte captures in this matrix, no numerical tolerance, no timed benchmark. Local 612 passed/one permission skip; hosted 613 each. All private artifacts remain local.

## Stage 1D.3 planned measurements
Short matched process-cold and three warm repetitions; complete matched silent lower and upper workloads after same-geometry warm-up; optional same-source upper prefix if needed, separate captured lower comparison. Actual node call times, first step/return/submission, finalization, output FPS, external GPU/Win32 telemetry and sparse allocator counters. Source checks and output decoding outside timed interval. No new measured result claimed until independent local execution.


## Stage 1D.3 accepted controlled native benchmarks
Runner 36888e3, recovery a9c5b9b, production 5648b5a, installed pinned Windows runtime. Initial short comparison at 0229630 completed but temperature gate failed (-2.05% confounded). Corrective strict 50 C ceiling/2 C child-start match passed, max paired warm start delta 1.87 C. Short warm seconds baseline 8.708/8.483/8.417, candidate 8.049/8.116/8.115; median FPS 7.073/7.394 (+4.54%). Cold 35.717/33.968s (fresh process/patchers, not OS cache). Long matched 898 frames 121.165/121.469s (7.411/7.393 FPS, -0.25%); 1993 frames 269.414/269.067s (7.398/7.407 FPS, +0.13%; candidate first). Time to first transformer entry 1.679/0.937s and 2.569/0.918s respectively. Peak sampled device VRAM MiB 22851/21903 and 22810/22127; private commit GiB 30.22/29.24 and 30.23/29.47; working set 9.48/9.44 and 10.05/9.68 GiB. Candidate late-quarter VRAM median deltas +39/+38 MiB; late-half slopes +1.20/+0.16 MiB/s. Late-quarter working set changes within ~1 MiB; private commit -0.37 to +29.29 MiB across long runs. Different source content limits duration isolation; optional upper prefix not required for scoped acceptance. Actual NVENC, independently decoded geometry/count/FPS/PTS/audio inventory. Separate captured 898-frame exact ordered RGB8 comparison, no capture in timed calls. No stopped child or sampled throttle; upper baseline one 85.05 C warning sample, maximum complete-child sampling gap 0.621s. Long median GPU util 99%, power 264-267W, fan 53-56%. 20us median stop-file probe does not quantify differential total overhead; no meaningful long throughput regression requiring change. Small sample sizes do not establish significance or universal constant memory, no full VAE/audio/array scaling claim. All identifying artifacts local. Independent local 663 passed/one permission skip; hosted 664 each (47001206610). Live-server gate remains.


## Stage 1D.4 accepted live integration (functional, not a benchmark)
Independent native evidence at e48e7ff, pinned production 5648b5a: original imported-main allocator warning startup failed at 81ae6c0 (no prompts); corrected run verified actual isolated server registration and model identity. Success 30 frames 1280x960 30fps, audio, actual HEVC NVENC; auto/auto decoded media and normalized packets exact with no observed transcode, explicit H264 actual transcode and decoded media verified. Targeted 60-frame prompt interrupted after one submitted/encoded frame; worker acknowledged, partial removed, transfer/file resources released and ownership registries empty. Same-process one-frame recovery succeeded; idle shutdown report, exit 0, released port. Initial 45.32 C, sampled peak 53.3 C, largest gap 0.52s; no sampled thermal throttling. Startup and execution observations not throughput benchmarks. 27 live and 164 combined focused passed, local 690 passed/one permission skip, hosted 691 each (47013097976); four corrective mutations rejected, previous five live mutation gates passed. No private artifacts or deployment. Scope: tested synthetic workflows and pinned Windows runtime only; no natural OOM or arbitrary native-hang recovery claim. Stage 1 technical acceptance complete.

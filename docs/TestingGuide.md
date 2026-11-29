# Testing guide

## Baseline and isolation
Use `local/validated-baseline` (`a9c5b9b`) in the installed ComfyUI checkout as the reference. Develop outside `custom_nodes`; only one active copy. Record Git HEAD, status, runtime versions, model names/hashes when available, workflow settings, source file hash, resolution, fps, frame count, SAR, trim and encoder. Do not commit media or machine-specific settings.

## Existing infrastructure and planned layers

`tests/parity.py` is a specialized numerical GPU parity script, not a general unit suite. It expects a compatible ComfyUI checkout (`COMFYUI` can select it), CUDA, model weights and research capture files, including metadata, tensors and input/output arrays. It reports tensor differences and output PSNR; it does not assert a pass threshold or cover video I/O. Its documented invocation is `python tests/parity.py <capture dir> [models dir]`; compatibility and captures must be established for a particular run.

The sole GitHub Actions workflow is `.github/workflows/publish_action.yml`: manual dispatch or a `main` push affecting `pyproject.toml`, on Ubuntu, gated to the upstream owner and using a registry secret. It publishes; it runs no tests and does not validate Windows/Blackwell. Do not enable or change it as part of this foundation.

Stage 0C will design five layers: (1) isolated CPU unit tests with mocks and synthetic sources, (2) CPU media integration with small generated videos and PyAV, (3) Windows/Blackwell GPU integration in the existing ComfyUI installation, (4) numerical parity when compatible captures exist, and (5) performance and manual visual regression. Pytest is preferred subject to design review. Keep a lightweight development environment separate from EZi's embedded Python. No packages are installed by this document; dependency versions and CI setup remain to be designed.

## Stage 1 regression matrix
Test generated small inputs or mock frame sources, no model download required for unit-level tests. Prefix 21, subsequent blocks 8. Valid count drives padding and output; padding repeats last valid frame and never gets encoded.
| Actual frames | Expected valid block sizes |
|---:|---|
| 0 | Clear error; no inference or successful output |
| 1 | 1 |
| 20 | 20 |
| 21 | 21 |
| 22 | 21, 1 |
| 28 | 21, 7 |
| 29 | 21, 8 |
| 30 | 21, 8, 1 |
| 601 | 21, 72 x 8, 4 |

Test overestimated/underestimated/unknown counts; missing PTS; exact boundary EOF; nonzero start trim and end boundary; short reads; array/component input; frame ordering; color-fix modes; delayed decoder output and full VAE separately; decode failure vs normal EOF; cancellation; worker exception; no leaked threads/containers; incomplete output cleanup. Test source lookup/cache behavior for `color_fix = none` as well as `adain` and `wavelet`: both existing decoder paths evaluate `source.get(...)` before calling `finish()` even when the reference is unused. Cover the full VAE's backward lookups after all transformer blocks, and document the supported policy rather than assuming the forward-only reader can serve them. Retain source frames until corresponding output no longer needs them. If unnecessary lookups are removed, verify equivalent output and bounded cache behavior. Verify bounded failure propagation and a subsequent successful workflow where practical. Verify no duplicate/drop and bounded frame cache with a long mock source. Confirm one sequential video decode pass. For GPU regression compare pre-encode RGB8 where feasible with matched seed and input; identical encoding settings for file comparisons. Do not assume identical encoded bytes across encoders.

## Stage 2 lifecycle and Stage 3 encoding tests
Exercise initialization, producer, worker and flush failures, cancellation, buffer ownership, bounded backpressure, cleanup and subsequent execution. For RGB-compatible FFV1 generate known RGB8 arrays, encode and decode to RGB24, compare every submitted post-quantization sample exactly. This differs from lossless converted YUV samples and does not preserve floating-point model output. Verify final saved file too, including absence of silent re-encoding. Check actual encoder initialization and codec/container/pixel-format combinations in the embedded PyAV build, not only system FFmpeg. Test odd dimensions, 444/420 formats, explicit failure and auto fallback diagnostics, slow encoder, runtime failures, flush, audio/no audio, file lifetime and saved codec/container. Measure sustained host memory and disk throughput; lossless encode may block more than NVENC. Characterize existing schema default (`auto`) separately from the Python `execute()` default (`h264`) and test explicit selections, omitted/default inputs and existing saved workflows before changing either.

## GPU integration sequence
1. Original failing full clip (previously 602 reported/597 processed; actual decoded source count and cause unconfirmed).
2. Grainy Perfume full and 3s trim; portrait and samurai optional visual comparisons.
3. Full Lower Falls (898 frames) and Upper Falls (1993 frames) with fixed settings.
4. Check beginning/middle/end against original, frame counts, timing and aspect ratio. Later add genuine degraded footage, scene cuts and paired reference tests.

Use native Load Video, manually copy large files into the input directory rather than browser upload. Leave Trim Video bypassed for whole-file tests. Compare cold and warm runs separately. Preserve stock thermals baseline and stop/investigate unexpected sustained temperature increases, throttling, instability or paging; 85C was a conservative project target, not a manufacturer limit.

### Monitoring (PowerShell)
```powershell
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu,utilization.memory,temperature.gpu,power.draw,clocks.sm,clocks.mem,fan.speed --format=csv -l 1
```
```powershell
while ($true) {
    $p = Get-Process python -ErrorAction SilentlyContinue | Where-Object { $_.Path -like '*ComfyUI-Easy-Install*' }
    $os = Get-CimInstance Win32_OperatingSystem
    [PSCustomObject]@{
        Timestamp = Get-Date -Format 'HH:mm:ss'
        WorkingSet_GiB = [math]::Round(($p | Measure-Object WorkingSet64 -Sum).Sum / 1GB, 2)
        PrivateMemory_GiB = [math]::Round(($p | Measure-Object PrivateMemorySize64 -Sum).Sum / 1GB, 2)
        AvailableRAM_GiB = [math]::Round($os.FreePhysicalMemory / 1MB, 2)
    }
    Start-Sleep -Seconds 1
}
```
```powershell
ffprobe -v error -select_streams v:0 -count_frames -show_entries stream=codec_name,pix_fmt,width,height,nb_frames,nb_read_frames,avg_frame_rate,sample_aspect_ratio,display_aspect_ratio -of default=noprint_wrappers=1 'video.mkv'
```
Run on input and output (use appropriate filenames). Verify audio and timing separately. Report prompt wall time and node stage timings, actual frames, effective FPS, sampled GPU peaks, working set/private/free RAM, temperatures, codec and visible defects. For baseline comparisons label the reported decoder interval as inclusive of source lookups, postprocessing, writer submission/possible buffer waits and synchronization in the FlashDecoder path. Treat `encode wait` as finalization (including source closure), not total encoding or queue wait. Stage 4 should separately instrument these boundaries and verify timing semantics with controlled delays or equivalent tests. Record untested cases.

## Deployment / rollback
Close ComfyUI. In the installed checkout, verify `git status --short` and preserve any unrelated changes. Fetch origin; switch detached to the reviewed candidate commit (`git switch --detach <commit>`). Launch normally and test. Close ComfyUI and `git switch local/validated-baseline` to restore baseline. Do not allow manager auto-updates of the fork during tests. Do not reset or clean untracked files blindly. Confirm baseline HEAD and smoke test if needed.

## Stage 0C CPU test environment
Use a separate Python 3.12 environment in the development checkout. Direct test requirements are in `requirements-test.in`; `requirements-test.txt` contains initial manually selected pins for the direct and transitive dependencies (including Windows-only colorama). The pins still require installation validation on both CI platforms; they are not represented as resolver-generated. To update pins deliberately, use `uv pip compile --universal --python-version 3.12 requirements-test.in -o requirements-test.txt`, review the result and validate both platforms.

PowerShell (development checkout only):
```powershell
uv venv --python 3.12 .venv
uv pip sync requirements-test.txt --python .venv\Scripts\python.exe
& ".\.venv\Scripts\python.exe" -m pytest
```
Linux: use `.venv/bin/python` instead of `.venv\Scripts\python.exe`. CI uses setup-python and pip with the same pins, binary wheels only. Never sync requirements into EZi's Python. `pytest.ini` restricts discovery to unit/integration tests and uses importlib mode plus a conftest cutoff to avoid importing the root ComfyUI extension. The empty internal package initializer allows imports of the CPU modules directly. The GPU parity script is not collected. No model weights, external media, FFmpeg executable, Torch or ComfyUI are required for these tests.

Fixtures generate small FFV1/bgr0 Matroska files at 25 fps in pytest temporary directories. Unique RGB8 patterns verify exact frame identity and ordering. The mocked video adapter supplies the same minimal methods as file-backed VIDEO; this is not an integration test of ComfyUI's native trim API. Controlled PTS/decode tests mock only the container boundary. The two-open count-first test and short-read characterization describe existing behavior, not future requirements. A strict expected-failure test documents the known forward-cache backward-lookup limitation; Stage 1 must revisit it. Tensor-level padding, full VAE, encoder runtime, worker failures, real ComfyUI VIDEO timing and GPU output remain outside this CPU suite. The inherited parity script remains unchanged. A matched-seed GPU smoke test of the extracted modules against the validated baseline is required before merge.

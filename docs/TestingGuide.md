# Testing guide

## Baseline and isolation
Use `local/validated-baseline` (`a9c5b9b`) in the installed ComfyUI checkout as the reference. Develop outside `custom_nodes`; only one active copy. Record Git HEAD, status, runtime versions, model names/hashes when available, workflow settings, source file hash, resolution, fps, frame count, SAR, trim and encoder. Do not commit media or machine-specific settings.

## Existing infrastructure and planned layers

`tests/parity.py` is a specialized numerical GPU parity script, not a general unit suite. It expects a compatible ComfyUI checkout (`COMFYUI` can select it), CUDA, model weights and research capture files, including metadata, tensors and input/output arrays. It reports tensor differences and output PSNR; it does not assert a pass threshold or cover video I/O. Its documented invocation is `python tests/parity.py <capture dir> [models dir]`; compatibility and captures must be established for a particular run.

The inherited publishing-only GitHub Actions workflow is `.github/workflows/publish_action.yml`: manual dispatch or a `main` push affecting `pyproject.toml`, on Ubuntu, gated to the upstream owner and using a registry secret. It publishes; it runs no tests and does not validate Windows/Blackwell. Stage 0C adds a separate CPU test workflow, leaving publishing unchanged.

The project uses five planned testing layers: (1) isolated CPU unit tests with mocks and synthetic sources, (2) CPU media integration with small generated videos and PyAV, (3) Windows/Blackwell GPU integration in the existing ComfyUI installation, (4) numerical parity when compatible captures exist, and (5) performance and manual visual regression. Stage 0C implements the first two layers with pytest in a lightweight environment separate from EZi's embedded Python. See the setup and validation instructions below.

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
Use a separate Python 3.12 environment in the development checkout. Direct test requirements are in `requirements-test.in`; `requirements-test.txt` contains initial manually selected pins for the direct and transitive dependencies (including Windows-only colorama). The pins were originally selected manually; the user's local `uv pip compile --universal --python-version 3.12 --constraint requirements-test.txt requirements-test.in -o requirements-test.resolved.txt` resolved all eight packages with identical versions and equivalent platform markers. The existing file is retained with updated provenance rather than self-referential generated constraint annotations. Local Windows installation, installed-package compatibility and hosted Ubuntu installation have been verified. Hosted Windows installed the same pins but its shared Python environment contained unrelated pipx 1.19.1, which requires packaging >=26.3 and conflicts with the pinned packaging 25.0. The isolated CI environment was subsequently verified successfully on both hosted platforms at candidate commit `2d7d49f`. `pip check`/`uv pip check` check installed dependency metadata, not input-to-lock reproducibility. To resolve the direct requirements against the existing pins without overwriting them, generate a candidate using `uv pip compile --universal --python-version 3.12 --constraint requirements-test.txt requirements-test.in -o requirements-test.resolved.txt`. Review `git diff --no-index requirements-test.txt requirements-test.resolved.txt` (exit code 1 means differences), compare package versions and markers, and validate on both platforms. If the resolution is unchanged, retain the existing pins; otherwise update them in a reviewed commit. Do not commit the intermediate candidate as a second lock file.

PowerShell (development checkout only):
```powershell
uv venv --python 3.12 .venv
uv pip sync requirements-test.txt --python .venv\Scripts\python.exe
& ".\.venv\Scripts\python.exe" -m pytest
uv pip check --python .venv\Scripts\python.exe
```
Linux: use `.venv/bin/python` instead of `.venv\Scripts\python.exe`. CI uses setup-python to provide Python 3.12, creates a fresh `.venv` using the standard-library venv module, and prepends the platform-specific executable directory to GITHUB_PATH. A separate step verifies that `sys.prefix != sys.base_prefix` before installing binary wheels with pip, checking installed requirements, and running pytest. This avoids modifying unrelated runner packages. Hosted run 46223402480 verified isolation and dependency checks on Windows and Ubuntu. Never sync requirements into EZi's Python. `pytest.ini` restricts discovery to unit/integration tests and uses importlib mode plus a conftest cutoff to avoid importing the root ComfyUI extension. The empty internal package initializer allows imports of the CPU modules directly. The GPU parity script is not collected. No model weights, external media, FFmpeg executable, Torch or ComfyUI are required for these tests.

Stage 0C fixtures generate small FFV1/bgr0 Matroska files at 25 fps in pytest temporary directories. Their RGB8 patterns verify frame identity modulo 256 and ordering; Stage 1A adds an optional unique 24-bit pixel ID for longer fixtures. Separate real-media cases cover out-of-range trims (demuxer rejection or no frames) and a positive-duration in-range interval containing no frame timestamps (the explicit no-decodable-frames error). The mocked video adapter supplies the same minimal methods as file-backed VIDEO; this is not an integration test of ComfyUI's native trim API. Controlled PTS/decode tests mock the container boundary, and fake seek records the requested position without changing the supplied frames. These tests exercise filtering and error branches, not real seeking or missing-PTS media. Stage 0C real fixtures cover regular zero-origin CFR timestamps; Stage 1A additionally covers nonzero stream PTS origin and fractional boundaries, but VFR and real missing-PTS media remain untested. The two-open count-first test and short-read characterization describe existing behavior, not future requirements. The strict backward-lookup expected failure checks the actual cache contents and offset before testing returned pixels. Only the dedicated pixel-substitution assertion qualifies as XFAIL; an ordinary assertion or other error still fails, and an explicit ValueError rejection or correct pixels triggers XPASS(strict) for Stage 1 review. Use `python -m pytest tests/integration/test_frame_reader.py -k evicted_frames --runxfail -vv --tb=long` to expose the ordinary failure and frame IDs; failure is intentional until the defect is addressed. Tensor-level padding, full VAE, encoder runtime, worker failures, real ComfyUI VIDEO timing and GPU output remain outside this CPU suite. The inherited parity script remains unchanged. Stage 0C GPU smoke testing was completed with randomized seeds, comparable visual quality and expected saved frame counts confirmed by the user. This was accepted for mechanical extraction only; matched-seed numerical equivalence remains untested. Future inference-facing changes require matched seed comparisons.

### Sandbox temporary directories and validation status
Ordinary PowerShell should use the default pytest temporary directory. Restricted coding-agent sandboxes may deny access to profile temp/cache paths. If needed, choose a fresh dedicated test directory each run (pytest deletes the specified base temp directory at startup, so never use a directory containing valuable files):
```powershell
$TestTemp = ".\.pytest-tmp\run-$([guid]::NewGuid().ToString('N'))"
& ".\.venv\Scripts\python.exe" -m pytest -p no:cacheprovider --basetemp $TestTemp
```
The parent .pytest-tmp directory is ignored by Git. Avoid reusing a previous sandbox-owned path; clean only disposable test directories when permitted. If a sandbox cannot write to the parent directory, use a different writable test-only location or run outside the sandbox. A setup permission error is not a production assertion failure. Do not change system-wide ACLs or install pip solely to work around uv's unseeded environment.

At initial Stage 0C commit `78dd57b`, local Windows Python 3.12.11 collected 149 tests and completed with 148 passed, one strict xfail using the sandbox-specific temp path. A subsequent ordinary PowerShell run reproduced the xfail; `uv pip check --python .venv\\Scripts\\python.exe` checked eight packages and reported compatibility. Hosted CI initially failed to parse an unquoted YAML shell command, before any runner jobs. Commit `a81ad65` corrected the YAML and added an in-range empty-trim test. The user reproduced 149 passed, 1 xfailed in 0.61 seconds on local Windows. Running the strengthened test with `--runxfail -vv --tb=short` confirmed that requesting source frame IDs [0, 1] returned IDs [5, 6] after cache eviction (512 of 1536 channel samples differed). This is a confirmed reader defect, not proof of any specific historical visual artifact. Preserve the strict xfail until Stage 1 fixes or explicitly rejects invalid backward reads. Local `uv pip check` reported eight compatible packages; the constrained universal resolution matched all eight pins. Hosted run 46222866977 passed on Ubuntu (Python 3.12.16, 149 passed, 1 xfailed in 0.29 seconds); Windows installed the pins but failed pip check due to unrelated preinstalled pipx, so pytest was skipped. The subsequent CI isolation correction at `2d7d49f` retained the test suite and pin versions. Hosted run [46223402480](https://github.com/sahsan2018/ComfyUI-ReCaVSR/actions/runs/46223402480) completed successfully on both platforms: Windows Python 3.12.10, 149 passed and 1 xfailed in 0.62s; Ubuntu Python 3.12.16, 149 passed and 1 xfailed in 0.23s. Both reported the isolated `.venv` Python executable and no broken requirements. The GPU smoke comparison is documented in BenchmarkResults.md; the user approved the randomized-seed comparison with confirmed comparable visual quality and expected saved frame counts. Active EZi installation was restored to `a9c5b9b`. The final documentation-only follow-up does not alter source, tests, dependency pins or workflow.

## Stage 1A focused verification
The new reader and block iterator are tested without activating them in nodes.py. Existing Stage 0C tests (including the strict backward-cache xfail and two-pass characterization) remain active. Run these first in the development Python 3.12 environment:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest tests/unit/test_decoded_blocks.py tests/unit/test_sequential_reader.py tests/integration/test_sequential_reader.py -v
& ".\.venv\Scripts\python.exe" -m pytest -q
```

Tests cover actual lengths including 601 frames, exact-boundary and short-final EOF, sticky trim termination, invalid reference ranges, ordered pixel IDs, lazy block iteration and weak-reference release before next read, geometry mismatch, decode/conversion/constructor errors, cancellation-style BaseException context cleanup and primary-error preservation, metadata independence, real FFV1 trims including fractional and nonzero-origin PTS, one inference decode traversal, and serialized path/borrowed BytesIO replay with ordered RGB8 equality. The fake container tests do not reproduce actual missing-PTS media or real demuxer seeks. The one-pass counter isolates the reader's video decoder, not ComfyUI metadata/audio APIs. Long synthetic test measures logical ownership, not total process RAM. No Torch, model, Writer, native ComfyUI or GPU integration coverage is added in 1A. Reordered codec media, native trim resolution, actual audio serialization, installed PyAV borrowed-buffer compatibility, full-VAE/tiled geometry and final output tests remain later gates. Focused suite and both CI platforms require successful execution before advancing to 1B.

### Stage 1A initial results and review corrections
At `1139983`, the user ran 64 focused tests (64 passed in 0.55s), then the full suite (213 passed, 1 legacy xfail in 0.98s). Codex independently reproduced 64 focused passes, 213 passes and 1 xfail overall using isolated temp paths, reproduced the intentional legacy frame substitution and confirmed eight compatible installed packages. Both hosted jobs in run [46358610442](https://github.com/sahsan2018/ComfyUI-ReCaVSR/actions/runs/46358610442) succeeded. Independent review found five localized issues: a laziness test that accepted an eager list mutation, permissive block-length and slice-index types, EOF publication before successful final array construction, logging failures masking primary cleanup errors, and repeated fixture identities every 256 frames. The approved follow-up strengthens one-read-per-yield and lifetime assertions, uses Python integer (not bool or NumPy scalar) contracts for starts, lengths and reference bounds, commits EOF only after successful reads, protects secondary diagnostic logging and uses a 24-bit pixel ID in real traversal tests. Additional regressions cover suspended iterator closure, caller-held views, direct read cancellation, allocation failure after exhaustion or trim, original exception identity through constructor/body cleanup and reporting failures, reader array release and early-close borrowed-buffer replay. Preserve the legacy xfail until 1C. The follow-up was subsequently runtime-validated; see the Stage 1A closeout below. Neither 1A revision activates the new production path. Writer, native ComfyUI and GPU validation remain pending.

### Stage 1A closeout (2026-11-30)
The independent Codex follow-up review compared `f7e2103` with `1139983` and found all five prior findings resolved, with no remaining implementation blocker. User supplied the review and local validation results. Historical initial results above are retained.

| Environment / suite | Collected | Result | Time |
|---|---:|---|---:|
| Local Windows Python 3.12.11, focused | 111 | 111 passed | 0.52 s |
| Local Windows Python 3.12.11, full | 261 | 260 passed, 1 strict xfail | 1.01 s |
| [Hosted Windows Python 3.12.10](https://github.com/sahsan2018/ComfyUI-ReCaVSR/actions/runs/46359731626/job/141651945009), full | 261 | 260 passed, 1 strict xfail | 0.93 s |
| [Hosted Ubuntu Python 3.12.16](https://github.com/sahsan2018/ComfyUI-ReCaVSR/actions/runs/46359731626/job/141651945183), full | 261 | 260 passed, 1 strict xfail | 0.78 s |

Local focused/full commands used the existing development .venv (pytest 8.4.2, PyAV 16.0.1, NumPy 2.2.6), Python -B, pytest -q -p no:cacheprovider and distinct disposable --basetemp paths. Both hosted jobs reported compatible installed requirements. In-memory mutation `yield from list(original(read))` passed the original laziness test but failed the strengthened test at the first yield (1249 reads instead of one); the unmodified iterator passed. Supplemental probes rejected NumPy boolean and signed/unsigned integer scalar indices, verified primary exception identity even with cancellation-style BaseException in cleanup and logging, and confirmed failed final allocation does not publish EOF or increase delivered count. The FFV1 traversal checked IDs 0–600 distinctly with one reader open and decode call. Suspended-generator close, caller-held view lifetime, real reader array release and early-close borrowed-buffer replay passed. The deliberate mutation and legacy cache substitution are the only reported reproduced failures. Legacy reader bodies, active node, Writer, model code, dependency pins, workflow and strict xfail remained unchanged.

Stage 1A is accepted as complete on the feature branch, not merged or deployed. Native ComfyUI/installed EZi PyAV, reordered or VFR media, real missing-PTS media, Writer execution, process memory scaling, audio and final output, GPU inference and matched-seed parity remain outside this validation. The existing untracked resolver candidate was left untouched. Stage 1B Writer safety design review precedes activation of EOF-driven processing in 1C. Keep PR #3 draft until all Stage 1 gates pass.

## Stage 1B.1 Writer lifecycle validation
Run from the isolated development checkout:
```powershell
& ".\.venv\Scripts\python.exe" -m pytest tests/unit/test_writer_lifecycle.py -v -s
& ".\.venv\Scripts\python.exe" -m pytest -q
```
Six collected wrapper cases run groups of child-only tests in tests/writer_cases.py via the same interpreter (30-second subprocess deadline; faulthandler timeout 10s; controlled rendezvous 5s). Child pytest results are printed with -s; child cases are not collected twice in the main suite. Tests exercise the actual Writer lifecycle with controlled transfer seams, real PyAV disk-backed CPU encoding for a small FFV1-independent RGB8-to-H.264/AAC fixture, and injected PyAV boundaries for deterministic failures. The native adapter ordering cases execute its actual methods against fake Torch stream/event/tensor operations; these do not establish actual DMA or allocator behavior. Tests cover queue FIFO, multiple slot wraps, constructor rollback before/after thread start, exclusive path and replacement protection, invalid submissions, possible transfers without handoff, before/after enqueue failures, direct BaseException, worker errors/backpressure, interruption of graceful join, flush and close failures, primary error identity and device quarantine. Native thread non-return cannot be safely solved by a production timeout. Child deadlines detect regressions only. Actual Torch CPU/CUDA, PyAV 18 embedded runtime, file-object versus native-path throughput, both allocator modes, NVENC availability, real recoverable DMA faults, native audio timing and final output are later 1B.2/1D gates; no inference or deployment performed in 1B.1. Initial implementation tests require execution and independent review before advancing.

Initial CI at `13cf3bb` (run [46364425586](https://github.com/sahsan2018/ComfyUI-ReCaVSR/actions/runs/46364425586)) passed on Ubuntu (266 passed, one legacy xfail); Windows reported 265 passed, one failed wrapper, one legacy xfail because `x+b` followed an existing dangling symlink. Follow-up uses lstat to reject existing directory entries before exclusive creation and retains regressions for dangling and existing-target links. This is a trusted-directory policy, not protection against concurrent hostile path replacement. Follow-up validation pending.

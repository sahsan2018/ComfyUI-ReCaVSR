# Current development state

Updated: 2026-12-02 (US Eastern date)

## Repository and branch policy

- Repository: [sahsan2018/ComfyUI-ReCaVSR](https://github.com/sahsan2018/ComfyUI-ReCaVSR)
- Integration branch: `development`; milestone branches start there. `main` is the upstream reference, not the integration branch.
- Recovery reference: `local/validated-baseline` at `a9c5b9bfe3c1e46f4158b8d0ac210ac4a888b97f`; preserve it.
- Work in the separate development checkout; follow [AGENTS.md](../AGENTS.md).

Discover the live integration and working branch tips, open PRs and relevant GitHub Actions runs when resuming; do not use a default-branch commit search or an empty combined-status response as proof of current state. Verify local branch, HEAD and working tree where accessible. The revisions below are historical checkpoints, not moving HEAD values.

## Accepted work and evidence

Stage 0 foundation and Stage 1 single-pass EOF-driven input are technically accepted and integrated. [PR #3](https://github.com/sahsan2018/ComfyUI-ReCaVSR/pull/3) merged into development; deployment is separate.

| Checkpoint | Revision / evidence |
| --- | --- |
| Validated Stage 1 production-code candidate | `5648b5aee301124b112f21a6f34ea44ce57cd84e` |
| Final native validation and independent acceptance | `e48e7ffe471a8ea0cd2c426208974039a989c806`; [CPU CI](https://github.com/sahsan2018/ComfyUI-ReCaVSR/actions/runs/47013097976) |
| Documentation closeout | `27ad2af18c336d8330d5b8a1e39d7213636e4a0d`; [final pre-merge CI](https://github.com/sahsan2018/ComfyUI-ReCaVSR/actions/runs/47014570503) |
| Stage 1 integration merge | `5b69aca7d59cdf1e9eb8e043c20773828b39ad86`; [post-merge CI](https://github.com/sahsan2018/ComfyUI-ReCaVSR/actions/runs/47015170820) |

- Accepted implementation: 690 local CPU passes plus one existing symlink-permission skip; 691 passes on each hosted Windows and Ubuntu runner. Final pre-merge CI passed 691 on each platform; post-merge CPU CI passed both jobs.
- Stage 1D.2B: 22 native cases, 21 exact ordered RGB8 comparisons, one candidate-only EOF completion.
- Stage 1D.3: matched short/long measurements and separate exact long RGB8 parity; scoped performance and memory observations only.
- Stage 1D.4: actual isolated ComfyUI startup, audio-bearing prompt, Save Video packet/media checks and explicit H264 control, targeted cancellation and cleanup, same-process recovery and normal shutdown. The earlier failed startup remains failed.

See [TestingGuide.md](TestingGuide.md) and [BenchmarkResults.md](BenchmarkResults.md) for the accepted evidence, scope and limitations. Reuse it; do not reopen accepted validation without new evidence or a relevant change.

## Deployment and known limitations

Stage 1 production deployment is pending. Actual installed revision, local modifications and rollback readiness must be verified locally before proposing deployment. A validated candidate or merged PR is not an installed revision.

- Bounded FlashDecoder video-frame buffering is not a universal constant-memory guarantee; audio, full VAE and array inputs have separate limitations.
- Natural OOM and permanently blocked native-operation recovery are not established; uncertain native ownership is handled fail-closed.
- Perfect A/V, VFR, SAR and color-metadata fidelity are not established.
- Private media, raw native reports and identifying artifacts remain local. Preserve upstream attribution and existing environments.

## Current direction and next action

The approved development-workflow continuity pilot is documentation/instruction work only; it does not authorize feature changes. Review this record and its companion documentation diff, confirm relevant CI and integrate only with separate merge approval. After integration, synchronize the development checkout safely and validate fresh ChatGPT and Codex sessions against the repository state. Verify the actual PR/branch state to determine which of these steps remain; this record does not assert a later merge or session-test result.

After the tooling pilot, the user chooses the next ReCaVSR direction:

- Deployment readiness and rollback planning, if Stage 1 is to be used in the active installation; actual deployment requires separate approval.
- Stage 2 lifecycle gap assessment against already accepted ownership, cancellation and cleanup work. Propose only material remaining changes, or close/defer Stage 2 before Stage 3 encoder configuration.

No Stage 2/3 implementation, deployment, dependency or environment changes, or upstream publication are authorized by this record. Preserve unrelated local work. If local or remote evidence is unavailable, report the specific gap.

## Technical references

[AGENTS.md](../AGENTS.md) · [Architecture](Architecture.md) · [Development roadmap](DevelopmentRoadmap.md) · [Design decisions](DesignDecisions.md) · [Testing guide](TestingGuide.md) · [Benchmark results](BenchmarkResults.md)

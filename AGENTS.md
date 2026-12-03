# Coding assistant instructions

## Scope and workflow
- When resuming development, first read `docs/CurrentState.md` and verify the intended integration/working branch, live revision, local working-tree state where accessible, open PRs and relevant CI. Identify accepted work, active scope, blockers and the next authorized action. Use repository evidence before supplementary memory; historical evidence revisions are not live HEAD, and a recorded proposal does not grant approval.
- Read `docs/Architecture.md`, `docs/DevelopmentRoadmap.md`, `docs/DesignDecisions.md`, `docs/BenchmarkResults.md` and `docs/TestingGuide.md` before implementation.
- Work in the separate development checkout. Do not edit the active ComfyUI installation, change its Python packages, download weights, or modify system settings without explicit approval.
- Keep `main` as the upstream reference; `local/validated-baseline` is the known-good recovery point. Branch from `development` for each milestone. Do not push, merge, or open upstream PRs without authorization.
- Review existing code and tests first; confirm assumptions against the checked-out revision. Preserve license notices and upstream attribution.
- Separate source-verified behavior from proposed behavior, user-observed results, derived calculations, hypotheses, and independently reproduced tests. Explicitly disclose tests not performed, unsupported configurations, unresolved assumptions, and deviations from the approved plan.
- For documentation-only milestones, verify consistency and provenance without presenting planned tests or features as implemented; preserve historical evidence and identify remaining decisions.
- Keep changes focused on the authorized milestone. Preserve node IDs, existing input defaults, old workflow compatibility, output fidelity and continuous temporal context unless an approved design says otherwise.
- Maintain bounded video-frame buffers in the file-backed FlashDecoder path. Do not silently replace streaming with full-video image tensors or independent inference batches. Distinguish audio and full-VAE memory limitations from video-frame streaming.
- No new dependencies, model changes, quantization changes, global ComfyUI edits, or opportunistic refactors without approval. Never commit weights, generated media, raw private logs, backup files, credentials or local editor paths.

## Explanation depth
Default: detailed. Before changes, summarize the relevant code paths, proposed changes, risks and tests. After changes, provide a file-by-file walkthrough of each substantive addition, removal and behavioral modification, including why it exists, how it works, edge cases, and how to verify or revert it. Explain important functions and control flow with concrete examples. Group mechanical edits; do not hide consequential changes in a summary. If asked for a line-by-line explanation, provide it. The user may override depth for a task (brief, standard, detailed, line-by-line); never omit risks or test limitations.

## Verification
- Add or update focused regression tests when implementation work is authorized. Run the smallest relevant tests first, then broader tests where practical. Report exact commands, results, failures and untested paths; do not claim GPU integration was run if it was not.
- Keep CPU-only tests independent of model weights and ComfyUI GPU initialization where practical. Inspect inherited test/CI setup before selecting commands or adding packages.
- Compare any inference-facing change against the pinned validated baseline with fixed seed and matched inputs. See TestingGuide for frame counts, resource metrics and rollback.
- Update relevant documentation as part of each change. Distinguish measured results, user observations, upstream claims and hypotheses.

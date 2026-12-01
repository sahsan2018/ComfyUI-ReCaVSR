"""Temporary Stage 1C.3a verification driver; remove after mutation evidence."""
from pathlib import Path
import subprocess
import sys

import pytest


CASES = [
    (
        "body-cadence",
        '_require_shape(raw, (1, 3, expected, *geometry.padded), "FlashDecoder chunk")',
        '_require_shape(raw, (1, 3, expected if block.start == 0 else raw.shape[2], *geometry.padded), "FlashDecoder chunk")',
        "test_body_cadence_rejected_despite_correct_aggregate",
    ),
    (
        "vae-channels",
        '_require_shape(rgb, (1, raw, *geometry.padded, 3), "VAE output")',
        '_require_shape(rgb, (1, raw, *geometry.padded, rgb.shape[-1]), "VAE output")',
        "test_vae_channel_count_rejected_before_postprocessing[none]",
    ),
    (
        "retain-lq",
        "latent = stream.step(lq)\n    runtime.sync()",
        "latent = stream.step(lq)\n    stream._retained_lq = lq\n    runtime.sync()",
        "test_flash_per_block_temporaries_released_before_next_read[29]",
    ),
    (
        "follow-link",
        "os.stat(output.path, follow_symlinks=False)",
        "os.stat(output.path, follow_symlinks=True)",
        "test_rollback_does_not_follow_link_to_committed_inode[simulated]",
    ),
]


DRIVER = """
import inspect
import sys
import pytest
from recavsr import pipeline
before, after, selector, temp, mode = sys.argv[1:]
source = inspect.getsource(pipeline)
assert source.count(before) == 1
if mode == "mutated":
    exec(compile(source.replace(before, after), pipeline.__file__, "exec"), pipeline.__dict__)
raise SystemExit(pytest.main(["-q", "-p", "no:cacheprovider", "--basetemp", temp,
                            "tests/unit/test_pipeline.py::" + selector]))
"""


@pytest.mark.parametrize("case,before,after,selector", CASES, ids=[c[0] for c in CASES])
def test_mutation_probe(tmp_path, case, before, after, selector):
    root = Path(__file__).resolve().parents[2]
    for mode, expected, summary in [("control", 0, "1 passed"), ("mutated", 1, "1 failed")]:
        result = subprocess.run(
            [sys.executable, "-B", "-c", DRIVER, before, after, selector,
             str(tmp_path / mode), mode], cwd=root, capture_output=True, text=True, timeout=30)
        output = result.stdout + "\n" + result.stderr
        assert result.returncode == expected, output
        assert summary in output, output
        if mode == "mutated":
            assert "FAILED tests/unit/test_pipeline.py::" + selector in output, output
            expected_failure = {
                "body-cadence": "DID NOT RAISE",
                "vae-channels": "DID NOT RAISE",
                "retain-lq": "AssertionError: ['lq']",
                "follow-link": "assert [True] == [False]",
            }[case]
            assert expected_failure in output, output
        print(f"{case} {mode}: {summary}")

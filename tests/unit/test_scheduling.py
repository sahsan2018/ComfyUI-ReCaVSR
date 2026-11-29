import pytest

from recavsr.scheduling import (
    BODY_FRAMES, BODY_LATENTS, PREFIX_FRAMES, PREFIX_LATENTS, block_schedule,
)


@pytest.mark.parametrize(
    "total, expected",
    [
        (0, []),
        (1, [(0, 1, 21)]),
        (20, [(0, 20, 21)]),
        (21, [(0, 21, 21)]),
        (22, [(0, 21, 21), (21, 1, 8)]),
        (28, [(0, 21, 21), (21, 7, 8)]),
        (29, [(0, 21, 21), (21, 8, 8)]),
        (30, [(0, 21, 21), (21, 8, 8), (29, 1, 8)]),
        (37, [(0, 21, 21), (21, 8, 8), (29, 8, 8)]),
    ],
)
def test_block_boundaries(total, expected):
    assert list(block_schedule(total)) == expected


def test_model_temporal_geometry():
    assert (PREFIX_LATENTS, BODY_LATENTS) == (6, 2)
    assert (PREFIX_FRAMES, BODY_FRAMES) == (21, 8)
    assert PREFIX_FRAMES == 1 + 4 * (PREFIX_LATENTS - 1)
    assert BODY_FRAMES == 4 * BODY_LATENTS


@pytest.mark.parametrize("total", [*range(1, 100), 601, 898, 1993, 10001])
def test_schedule_invariants(total):
    blocks = list(block_schedule(total))
    assert sum(valid for _, valid, _ in blocks) == total
    cursor = 0
    for i, (start, valid, block) in enumerate(blocks):
        assert start == cursor
        assert block == (21 if i == 0 else 8)
        assert 0 < valid <= block
        if i < len(blocks) - 1:
            assert valid == block
        cursor += valid
    assert cursor == total

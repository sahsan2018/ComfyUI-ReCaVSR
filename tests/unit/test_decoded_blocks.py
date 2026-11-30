import weakref

import numpy as np
import pytest

from recavsr.blocks import DecodedBlock, iter_decoded_blocks


def pixels(start, count, height=2, width=3):
    ids = np.arange(start, start + count, dtype=np.uint32)
    frames = np.zeros((count, height, width, 3), dtype=np.uint8)
    frames[..., 0] = (ids % 256)[:, None, None]
    frames[..., 1] = ((ids // 256) % 256)[:, None, None]
    return frames


def ids(frames):
    return (frames[:, 0, 0, 0].astype(np.uint32)
            + 256 * frames[:, 0, 0, 1].astype(np.uint32)).tolist()


class Source:
    def __init__(self, count):
        self.count = count
        self.offset = 0
        self.requests = []

    def read(self, limit):
        self.requests.append(limit)
        valid = min(limit, self.count - self.offset)
        if not valid:
            return None
        result = pixels(self.offset, valid)
        self.offset += valid
        return result


@pytest.mark.parametrize("count, valid_lengths", [
    (1, [1]), (20, [20]), (21, [21]), (22, [21, 1]),
    (28, [21, 7]), (29, [21, 8]), (30, [21, 8, 1]),
    (37, [21, 8, 8]), (601, [21] + [8] * 72 + [4]),
])
def test_actual_length_drives_blocks(count, valid_lengths):
    source = Source(count)
    blocks = list(iter_decoded_blocks(source.read))
    assert [b.valid for b in blocks] == valid_lengths
    assert [b.model_length for b in blocks] == [21] + [8] * (len(blocks) - 1)
    offset = 0
    for b in blocks:
        assert b.start == offset
        assert ids(b.frames) == list(range(offset, offset + b.valid))
        assert b.stop == offset + b.valid
        offset = b.stop
    assert offset == count
    # A full final block needs one extra EOF read; a short block is terminal.
    expected_requests = [21] + [8] * (len(blocks) - 1)
    if blocks[-1].valid == blocks[-1].model_length:
        expected_requests.append(8)
    assert source.requests == expected_requests


def test_empty_input_rejected_before_yield():
    source = Source(0)
    with pytest.raises(ValueError, match="No decodable video frames"):
        next(iter_decoded_blocks(source.read))
    assert source.requests == [21]


def test_lazy_and_does_not_retain_prior_array_during_next_read():
    source = Source(10001)
    previous = None
    seen = 0
    high_water = 0

    def read(limit):
        if previous is not None:
            assert previous() is None
        return source.read(limit)

    blocks = iter_decoded_blocks(read)
    assert not source.requests
    while True:
        block = next(blocks, None)
        if block is None:
            break
        assert ids(block.frames) == list(range(seen, seen + block.valid))
        seen += block.valid
        high_water = max(high_water, block.valid)
        previous = weakref.ref(block.frames)
        del block
    assert previous() is None
    assert seen == 10001
    assert high_water == 21


def test_exact_reference_slice_is_view():
    block = DecodedBlock(21, pixels(21, 8), 8)
    refs = block.references(23, 27)
    assert ids(refs) == [23, 24, 25, 26]
    assert np.shares_memory(refs, block.frames)


@pytest.mark.parametrize("start, stop", [(0, 2), (20, 22), (28, 30), (29, 30), (25, 25), (27, 25)])
def test_invalid_reference_range_rejected(start, stop):
    block = DecodedBlock(21, pixels(21, 8), 8)
    with pytest.raises(ValueError, match=r"outside retained block \[21, 29\)"):
        block.references(start, stop)


@pytest.mark.parametrize("frames", [
    np.empty((0, 2, 3, 3), dtype=np.uint8),
    np.empty((22, 2, 3, 3), dtype=np.uint8),
    np.empty((1, 2, 3, 4), dtype=np.uint8),
    np.empty((1, 2, 3, 3), dtype=np.float32),
    np.empty((1, 0, 3, 3), dtype=np.uint8),
])
def test_invalid_block_rejected(frames):
    with pytest.raises(ValueError, match="block must contain"):
        DecodedBlock(0, frames, 21)


def test_wrong_model_length_rejected():
    with pytest.raises(ValueError, match="model block length 8"):
        DecodedBlock(21, pixels(21, 1), 21)


def test_geometry_change_between_blocks_rejected():
    frames = iter([pixels(0, 21), pixels(21, 1, height=4)])
    iterator = iter_decoded_blocks(lambda _: next(frames))
    assert next(iterator).valid == 21
    with pytest.raises(ValueError, match="geometry changed between blocks"):
        next(iterator)


def test_reader_error_is_not_eof():
    def read(_):
        raise RuntimeError("synthetic read failure")

    with pytest.raises(RuntimeError, match="synthetic read failure"):
        next(iter_decoded_blocks(read))

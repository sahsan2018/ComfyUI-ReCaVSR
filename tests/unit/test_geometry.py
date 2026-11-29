import pytest

from recavsr.scheduling import padded_size, scaled_size


@pytest.mark.parametrize(
    "height, width, scale, expected",
    [(480, 640, 4, (1920, 2560)), (480, 720, 4, (1920, 2880)),
     (3, 5, 0.5, (2, 3)), (5, 7, 1.5, (8, 11)), (10, 11, 1, (10, 11))],
)
def test_scaled_size(height, width, scale, expected):
    assert scaled_size(height, width, scale) == expected


@pytest.mark.parametrize(
    "height, width, expected",
    [(481, 641, (512, 672)), (480, 640, (480, 640)),
     (1, 31, (32, 32)), (33, 64, (64, 64))],
)
def test_padded_size(height, width, expected):
    assert padded_size(height, width) == expected
